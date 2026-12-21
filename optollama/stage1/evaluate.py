"""Shared fixed-budget optical evaluation, independent of training."""

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf

from optollama.model.depth_field_diffusion import DepthFieldModelConfig, build_depth_field_model
from optollama.stage1.data import Grid
from optollama.stage1.process import sample
from optollama.stage1.settings import ROOT, write_json
from optollama.stage1.train import provenance


def restore(state, grid):
    """Strictly load Stage 1 or legacy depth-field weights with matching vocabulary."""
    extra = state["extra"]
    if extra["depth_field"]["vocab"] != grid.vocab.to_dict() or extra["depth_field"]["dz_nm"] != grid.dz:
        raise ValueError("Incompatible depth-field vocabulary or pitch")
    config = DepthFieldModelConfig.from_dict(extra["model_config"])
    if config.depth_bins != grid.bins or config.spectrum_shape != (3, len(grid.wl)):
        raise ValueError("Incompatible physical grid")
    model = build_depth_field_model(config)
    model.load_state_dict(state["model_state"], strict=True)
    return model.eval()


def band(wl, limits):
    """Select an inclusive wavelength interval."""
    keep = (wl >= limits[0]) & (wl <= limits[1])
    if not keep.any():
        raise ValueError(f"Empty interval {limits}")
    return keep


def checks(runs, pred, wl, mae, worst, rules):
    """Score each requirement separately on one and the same design."""
    thickness = [r["thickness_nm"] for r in runs]
    tests = {"valid": bool(runs) and min(thickness) > 0 and bool(np.isfinite(pred).all())}
    maxima = {"max_mae": mae, "max_robust_mae": worst, "max_nm": sum(thickness), "max_layers": len(runs)}
    for key, value in rules.items():
        if key in maxima:
            tests[key] = bool(maxima[key] <= value)
        elif key == "allowed_materials":
            tests[key] = all(r["material"] in value for r in runs)
        elif key == "min_layer_nm":
            tests[key] = min(thickness, default=0) >= value
        elif key in ("min_R", "min_T"):
            tests[key] = bool(pred[0 if key == "min_R" else 2, band(wl, value)].mean() >= value[2])
        else:
            raise ValueError(f"Unsupported constraint {key}")
    return tests


def simulate(grid, designs, device, batch):
    """Bound the working set for fragmented depth fields."""
    return torch.cat([grid.simulate(designs[i : i + batch], device) for i in range(0, len(designs), batch)]).numpy()


def score(grid, target, fields, rules, settings, device, seed):
    """Simulate nominal and perturbed designs with paired standard-normal draws."""
    wl = grid.wl.numpy()
    roi = band(wl, settings["roi"])
    designs = [grid.decode(field) for field in fields]
    pred = simulate(grid, designs, device, settings["tmm_batch"])
    error = np.abs(pred - target)
    robustness = []
    draws = settings["draws"]
    if draws < 1:
        raise ValueError("Need at least one perturbation draw")
    for sigma in settings["sigma_nm"]:
        if sigma <= 0:
            raise ValueError("Use positive deviations")
        trials = []
        for j, runs in enumerate(designs):
            rng = np.random.default_rng([seed, j])
            for _ in range(draws):
                trials.append(
                    [dict(material=r["material"], thickness_nm=max(0.01, r["thickness_nm"] + sigma * rng.normal())) for r in runs]
                )
        noisy = simulate(grid, trials, device, settings["tmm_batch"]).reshape(len(fields), draws, *target.shape)
        robustness.append((sigma, np.abs(noisy - target).mean((1, 2, 3)), np.abs(noisy - pred[:, None]).mean((1, 2, 3))))
    rows = []
    for j, runs in enumerate(designs):
        mae = float(error[j].mean())
        curve = [dict(sigma_nm=s, mae=float(e[j]), sensitivity=float(d[j])) for s, e, d in robustness]
        worst = max([mae] + [v["mae"] for v in curve])
        tests = checks(runs, pred[j], wl, mae, worst, rules)
        usage = {}
        for r in runs:
            m = r["material"]
            usage[m] = usage.get(m, 0.0) + r["thickness_nm"]
        rows.append(
            dict(
                mae=mae,
                rmse=float(np.sqrt((error[j] ** 2).mean())),
                roi_mae=float(error[j][:, roi].mean()),
                wavelength_mae=error[j].mean(0).tolist(),
                peak_R_error=float(abs(pred[j, 0].max() - target[0].max())),
                peak_R_shift_nm=int(abs(wl[pred[j, 0].argmax()] - wl[target[0].argmax()])),
                runs=runs,
                layers=len(runs),
                nm=sum(usage.values()),
                usage_nm=usage,
                prediction=pred[j].tolist(),
                robustness=curve,
                checks=tests,
                success=all(tests.values()),
            )
        )
    return rows


def summarize(rows, n, steps):
    """Evaluate nested prefixes, with no second chance to replace invalid draws."""
    prefix = rows[:n]
    unique = {tuple((r["material"], r["thickness_nm"]) for r in c["runs"]) for c in prefix}
    best = min(range(n), key=lambda j: prefix[j]["mae"])
    spectra = np.asarray([c["prediction"] for c in prefix])
    distances = [np.abs(spectra[j] - spectra[k]).mean() for j in range(n) for k in range(j)]
    return dict(
        n=n,
        evaluations=n * steps,
        best_index=best,
        mae=prefix[best]["mae"],
        success=any(c["success"] for c in prefix),
        duplicate_rate=1 - len(unique) / n,
        diversity=float(np.mean(distances)) if distances else None,
        satisfaction={k: float(np.mean([c["checks"][k] for c in prefix])) for k in prefix[0]["checks"]},
    )


def targets(grid, settings):
    """Keep held-out evaluation disjoint from validation by row index."""
    n = settings["held_out"]
    if n:
        offset = grid.cfg["NUM_SAMPLES_TEST"]
        spectra, fields = grid.subset("TEST", n, offset)
        for j in range(n):
            yield f"test-{offset + j}", spectra[j].float(), fields[j], settings["constraints"]
    for name, spec in settings["targets"].items():
        path = Path(grid.cfg["DATA_PATH"]) / "targets" / spec["csv"]
        raw = np.loadtxt(path, delimiter=",", encoding="utf-8-sig")
        if raw.shape != (3, 281) or not np.isfinite(raw).all() or raw.min() < 0 or raw.max() > 1:
            raise ValueError(f"Expected 3 x 281 RAT in [0,1] at {path}")
        yield (
            name,
            torch.tensor(raw[:, (grid.wl.numpy() - 300) // 5], dtype=torch.float32),
            None,
            {**settings["constraints"], **spec.get("constraints", {})},
        )


@torch.inference_mode()
def evaluate(run, settings, device="cpu"):
    """Save candidate-level data and measured generation costs."""
    run = Path(run)
    device = torch.device(device)
    cfg = json.loads((run / "config.json").read_text())
    torch.set_num_threads(cfg["OPTIMIZATION"]["THREADS"])
    grid = Grid(cfg)
    state = torch.load(run / "last.pt", weights_only=True, map_location="cpu")
    if cfg != state["cfg"] or any(state["metadata"]["manifest"].get(k) != v for k, v in grid.manifest.items()):
        raise ValueError("Checkpoint, tokens or materials mismatch")
    model = restore(state, grid).to(device)
    method = cfg["EXPERIMENT"]["METHOD"]
    report = dict(
        method=method,
        seed=cfg["SEED"],
        step=state["step"],
        settings=settings,
        wl=grid.wl.tolist(),
        hardware=provenance(device),
        manifest=grid.manifest,
        targets=[],
    )
    del state
    budgets = settings["budgets"]
    if not budgets or budgets != sorted(set(budgets)) or budgets[0] != 1:
        raise ValueError("Use ascending, unique budgets starting at one")
    count = max(budgets)
    steps = settings["steps"]
    batch = settings["batch"]
    if batch < 1:
        raise ValueError("Invalid inference batch")
    out = run / f"eval-{settings['name']}-step{report['step']}.json"
    if out.exists():
        raise FileExistsError(out)
    for i, (name, x, y, rules) in enumerate(targets(grid, settings)):
        seed = cfg["SEED"] + 200000 + i
        generator = torch.Generator(device=device).manual_seed(seed)
        x = x.to(device)
        if i == 0:
            sample(model, method, x.expand(min(batch, count), -1, -1), steps, torch.Generator(device=device).manual_seed(0))
        if device.type == "cuda":
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
        tick = time.perf_counter()
        fields = torch.cat(
            [sample(model, method, x.expand(min(batch, count - j), -1, -1), steps, generator) for j in range(0, count, batch)]
        ).cpu()
        latency = time.perf_counter() - tick
        start = time.perf_counter()
        target = x.cpu().numpy()
        rows = score(grid, target, fields, rules, settings, device, seed)
        if y is not None:
            for field, row in zip(fields, rows):
                row.update(
                    bin_accuracy=float((field == y).float().mean()),
                    thickness_error_nm=abs(row["nm"] - int((y != grid.vocab.void_id).sum()) * grid.dz),
                    layer_error=abs(row["layers"] - len(grid.decode(y))),
                )
        report["targets"].append(
            dict(
                name=name,
                target=target.tolist(),
                rules=rules,
                seed=seed,
                generation_s=latency,
                simulation_scoring_s=time.perf_counter() - start,
                peak_bytes=torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None,
                forward_calls=steps * ((count + batch - 1) // batch),
                candidates=rows,
                budgets=[summarize(rows, n, steps) for n in budgets],
            )
        )
    if not report["targets"]:
        raise ValueError("No targets selected")
    report["nk_sha256"] = hashlib.sha256(grid.contexts[device].tmm.nk_table.cpu().numpy().tobytes()).hexdigest()
    write_json(out, report)
    print(out)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--config", default=ROOT / "evaluation.yaml")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--set", action="append", default=[])
    args = parser.parse_args()
    evaluate(
        args.run,
        OmegaConf.to_container(OmegaConf.merge(OmegaConf.load(args.config), OmegaConf.from_dotlist(args.set)), resolve=True),
        args.device,
    )
