"""Build TMM-verified stack edits, train the editor, and score held-out proposals."""

from __future__ import annotations

import argparse
import json
import math
import random
from collections.abc import Sequence
from pathlib import Path
from typing import Any, cast

import torch
import tqdm  # type: ignore[import-untyped]

from optollama.data import build_depth_field_vocab, init_tokens, load_material_catalog
from optollama.evaluation.simulation import TMMContext, simulate_material_runs
from optollama.evaluation.stack_editor import TMM, Score, StackScorer, teach
from optollama.model.stack_editor import Stack, StackEditor, compact_stack, decode_edits, editor_loss
from optollama.utils import load_config_file, save_checkpoint
from scripts.inference_open_vocab_depth_field import save_json_atomic

FORMAT = "optollama-stack-edits-v1"


def read(path: Path) -> dict:
    """Read a proposal export or teacher label file."""
    return json.loads(path.read_text(encoding="utf-8"))


def stack_from_runs(runs: list[dict], material_ids: dict[str, int], dz: float, cap: int) -> Stack:
    """Require native-grid proposals instead of silently resampling them."""
    result = []
    for run in runs:
        depth = float(run["thickness_nm"]) / dz
        bins = round(depth)
        if bins < 1 or not math.isclose(depth, bins, abs_tol=1e-4):
            raise ValueError(f"Thickness is not a positive multiple of {dz:g} nm: {run}")
        result.append((material_ids[run["material"]], bins))
    if sum(bins for _, bins in result) > cap:
        raise ValueError("Proposal exceeds the editor depth cap.")
    return compact_stack(tuple(result))


def protocol(doc: dict) -> dict:
    """Check that proposals contain the complete, scored MC set for each target."""
    if not (doc.get("record_all_fields") and doc.get("record_spectra") and doc.get("full_grid_metrics")):
        raise ValueError("Export requires --record-all-fields --record-spectra --full-grid-metrics.")
    if doc.get("split") not in {"train", "test"} or doc.get("thickness_mode") != "predicted":
        raise ValueError("Use split proposals with predicted thickness.")
    if doc.get("rat_channel_order") != ["R", "A", "T"]:
        raise ValueError("Expected RAT channel order.")
    if not doc["samples"] or len(doc["samples"]) != doc["dataset_size"]:
        raise ValueError("Expected all requested targets; proposal export is incomplete or contains invalid rows.")
    ids = {row["sample_index"] for row in doc["samples"]}
    if len(ids) != len(doc["samples"]):
        raise ValueError("Duplicate target in proposal export.")
    draws = doc["mc_samples"]
    if any(len(row["candidate_field_runs"]) != draws or len(row["full_grid"]["candidate_mae"]) != draws for row in doc["samples"]):
        raise ValueError("Incomplete MC set in proposal export.")
    keys = ("candidate_materials", "full_grid_wavelengths_nm", "angle_deg", "polarization")
    return {key: doc[key] for key in keys}


def optical_context(config: str, grid: dict, device: str) -> tuple[TMM, torch.Tensor, torch.Tensor]:
    """Reuse the generator's exact RAT solver and catalog interpolation."""
    cfg = load_config_file(config)
    names = grid["candidate_materials"]
    wavelengths = torch.as_tensor(grid["full_grid_wavelengths_nm"], dtype=torch.float32)
    angle, pol = grid["angle_deg"], grid["polarization"]
    cfg.update(
        WAVELENGTHS=wavelengths,
        INCIDENCE_ANGLE=angle,
        REALISTIC_TMM={
            "ENABLED": True,
            "ANGLES": [angle],
            "ANGLE_WEIGHTS": [1.0],
            "POLARIZATIONS": [pol],
            "JITTER_REALIZATIONS": 1,
            "THICKNESS_JITTER_NM": 0.0,
        },
    )
    tokens, to_id, from_id, _, _, _, eos, pad, msk = init_tokens(cfg["TOKENS_PATH"])
    vocab = build_depth_field_vocab(tokens, to_id)
    mapping = {name: vocab.token_options[name][0].token_id for name in names}
    context: TMMContext = TMMContext.make(cfg, from_id, device)
    curves = load_material_catalog(cfg["MATERIALS_PATH"], names).interpolate(wavelengths, coverage_tolerance_nm=100.0)
    theta = math.radians(angle)
    condition = torch.tensor([math.sin(theta), math.cos(theta), float(pol == "p")])

    def simulate(stacks: Sequence[Stack]) -> torch.Tensor:
        runs = [[{"material": names[mat], "thickness_nm": bins * grid["dz_nm"]} for mat, bins in stack] for stack in stacks]
        return torch.cat(
            [
                simulate_material_runs(runs[i : i + 8], context, material_to_token_id=mapping, eos=eos, pad=pad, msk=msk).cpu()
                for i in range(0, len(runs), 8)
            ]
        )

    return simulate, curves, condition


def original_scores(scorer: StackScorer, stacks: list[Stack], row: dict) -> list[Score]:
    """Verify recomputed labels against every saved candidate score."""
    scores = scorer(stacks)
    torch.testing.assert_close(
        torch.tensor([score.mae for score in scores]),
        torch.tensor(row["full_grid"]["candidate_mae"]),
        atol=2e-5,
        rtol=2e-4,
    )
    return scores


def report_metrics(groups: list[dict], variants: tuple[str, ...]) -> dict:
    """Compare best-of-MC and paired per-candidate results without an expanded pool."""
    baseline = torch.tensor([r["original_mae"] for r in groups])
    summary = {}
    for variant in variants:
        errors = torch.tensor([r[f"{variant}_mae"] for r in groups])
        best, index = errors.min(dim=1)
        counts = torch.tensor([r[f"{variant}_layers"] for r in groups]).gather(1, index[:, None])
        summary[variant] = {
            "mean_best": float(best.mean()),
            "p90_best": float(torch.quantile(best, 0.9)),
            "median_winner_runs": float(torch.quantile(counts.float(), 0.5)),
            "candidate_regression_rate": float((errors > baseline + 1e-6).float().mean()),
            "candidate_mean": float(errors.mean()),
        }
    return summary


def label(args: argparse.Namespace) -> None:
    """Search offline on a proposal export, preserving aligned labels and no-ops."""
    doc = read(args.proposals)
    grid = {**protocol(doc), "dz_nm": 5.0, "cap_bins": 2000}
    names = {name: i for i, name in enumerate(grid["candidate_materials"])}
    simulate, _, _ = optical_context(args.config, grid, args.tmm_device)
    groups = []
    for row in tqdm.tqdm(doc["samples"], desc="Teacher targets"):
        spectrum = row["full_grid"]["target_spectra"]
        tracks = [stack_from_runs(runs, names, grid["dz_nm"], grid["cap_bins"]) for runs in row["candidate_field_runs"]]
        scorer = StackScorer(simulate, torch.tensor(spectrum), grid["full_grid_wavelengths_nm"], args.guard_band)
        original = original_scores(scorer, tracks, row)
        edits: list[dict[str, Any]] = []
        for i, (stack, score) in enumerate(zip(tracks, original, strict=True)):
            # Cross-proposal caching must not affect which trials each arm can try.
            scorer.cache = {stack: score}
            _, edited, metrics = teach(
                stack,
                scorer,
                cap=grid["cap_bins"],
                materials=len(names),
                seed=args.seed + 65537 * row["sample_index"] + i,
                shared_rounds=args.shared_rounds,
                extra_rounds=args.extra_rounds,
                trials=args.trials,
                step_bins=args.step_bins,
                simplify_tolerance=args.simplify_tolerance,
                guard_tolerance=args.guard_tolerance,
            )
            edits.append({"proposal": stack, "edited": edited, **metrics})
        group = {"sample_index": row["sample_index"], "target": spectrum, "pairs": edits}
        for variant in ("original", "boundary", "joint", "teacher"):
            group[f"{variant}_mae"] = [p[f"{variant}_mae"] for p in edits]
        group["original_layers"] = [len(p["proposal"]) for p in edits]
        group["boundary_layers"] = [p["boundary_layers"] for p in edits]
        group["joint_layers"] = [p["joint_layers"] for p in edits]
        group["teacher_layers"] = [len(compact_stack(p["edited"])) for p in edits]
        groups.append(group)
    summary = report_metrics(groups, ("original", "boundary", "joint", "teacher"))
    summary["unchanged_labels"] = sum(p["proposal"] == p["edited"] for r in groups for p in r["pairs"])
    result = {
        "format": FORMAT,
        "grid": grid,
        "split": doc["split"],
        "groups": groups,
        "summary": summary,
        "source": {
            k: doc.get(k) for k in ("checkpoint", "checkpoint_step", "weights", "temperature", "sampling_steps", "mc_samples")
        },
        "teacher_settings": {
            k: getattr(args, k)
            for k in (
                "seed",
                "shared_rounds",
                "extra_rounds",
                "trials",
                "step_bins",
                "simplify_tolerance",
                "guard_tolerance",
                "guard_band",
            )
        },
    }
    save_json_atomic(args.output, result)
    print(json.dumps(summary, indent=2))


def collate(examples: list[tuple]) -> tuple[torch.Tensor, ...]:
    """Pad aligned runs without truncation. Buckets are not needed for this pilot."""
    length = max(1, max(len(proposal) for _, proposal, _ in examples))
    shape = (len(examples), length)
    material = torch.zeros(shape, dtype=torch.long)
    bins = torch.zeros(shape)
    edited_material = torch.zeros_like(material)
    edited_bins = torch.zeros_like(bins)
    targets = []
    for row, (spectrum, proposal, edited) in enumerate(examples):
        targets.append(spectrum)
        if len(proposal) != len(edited):
            raise ValueError("Teacher edits must align to the original proposal slots.")
        if proposal:
            p, e = torch.tensor(proposal), torch.tensor(edited)
            material[row, : len(p)], bins[row, : len(p)] = p[:, 0], p[:, 1]
            edited_material[row, : len(e)], edited_bins[row, : len(e)] = e[:, 0], e[:, 1]
    return material, bins, bins > 0, torch.tensor(targets, dtype=torch.float32).transpose(1, 2), edited_material, edited_bins


def inputs(batch: tuple[torch.Tensor, ...], wavelength: torch.Tensor, curves: torch.Tensor, condition: torch.Tensor) -> tuple:
    """Move the batch to the model device and broadcast its fixed optical context."""
    material, bins, mask, spectrum = (x.to(curves.device) for x in batch[:4])
    n = len(material)
    return material, bins, mask, spectrum, wavelength.expand(n, -1), curves.expand(n, -1, -1, -1), condition.expand(n, -1)


def train(args: argparse.Namespace) -> None:
    """Train a fresh regression/classification editor on verified training pairs."""
    groups: dict[int, dict] = {}
    grid: dict = {}
    source: dict = {}
    for path in args.labels:
        doc = read(path)
        if doc.get("format") != FORMAT or doc.get("split") != "train":
            raise ValueError("Only teacher files from the training split may be used for training.")
        if groups and (grid != doc["grid"] or source != doc["source"]):
            raise ValueError("Training label shards must share a generator and optical grid.")
        grid, source = doc["grid"], doc["source"]
        for row in doc["groups"]:
            if row["sample_index"] in groups:
                raise ValueError("Overlapping training label shards.")
            groups[row["sample_index"]] = row
    ids = sorted(groups)
    if len(ids) < 2:
        raise ValueError("Need at least two distinct training targets for a grouped holdout.")
    random.Random(args.seed).shuffle(ids)
    holdout = max(1, min(len(ids) - 1, round(args.val_fraction * len(ids))))
    val_ids, train_ids = ids[:holdout], ids[holdout:]
    device = torch.device(args.device)
    torch.manual_seed(args.seed)
    _, curves, condition = optical_context(args.config, grid, "cpu")
    wavelength = torch.tensor(grid["full_grid_wavelengths_nm"], device=device)
    curves, condition = curves.to(device), condition.to(device)
    settings = dict(width=args.width, blocks=args.blocks, heads=args.heads, cap=grid["cap_bins"], delta_scale=args.delta_scale)
    model = StackEditor(**settings).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    extra = {"editor": settings, "grid": grid, "source": source, "validation_target_ids": val_ids}

    def loader(selected: list[int], shuffle: bool) -> torch.utils.data.DataLoader:
        data = [(groups[i]["target"], pair["proposal"], pair["edited"]) for i in selected for pair in groups[i]["pairs"]]
        return torch.utils.data.DataLoader(
            cast(torch.utils.data.Dataset, data),
            batch_size=args.batch_size,
            shuffle=shuffle,
            collate_fn=collate,
        )

    train_loader, val_loader = loader(train_ids, True), loader(val_ids, False)
    if args.output.exists() and any(args.output.iterdir()):
        raise ValueError("Use an empty output directory for a fresh editor run.")
    history = []
    best = math.inf
    for epoch in range(1, args.epochs + 1):
        metrics = {}
        for phase, batches in (("train", train_loader), ("val", val_loader)):
            training = phase == "train"
            model.train(training)
            totals = torch.zeros(4)
            count = 0
            for batch in tqdm.tqdm(batches, desc=f"Epoch {epoch} {phase}"):
                with torch.set_grad_enabled(training):
                    model_inputs = inputs(batch, wavelength, curves, condition)
                    material, bins, mask = model_inputs[:3]
                    losses = editor_loss(
                        model(*model_inputs),
                        material,
                        bins,
                        mask,
                        batch[4].to(device),
                        batch[5].to(device),
                        delta_scale=model.delta_scale,
                        thickness_weight=args.thickness_weight,
                    )
                    objective = losses[0]
                    if not torch.isfinite(objective):
                        raise FloatingPointError(f"Nonfinite editor {phase} loss.")
                    if training:
                        optimizer.zero_grad(set_to_none=True)
                        objective.backward()
                        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
                        optimizer.step()
                totals += torch.stack(losses).detach().cpu() * len(bins)
                count += len(bins)
            metrics[phase] = dict(zip(("loss", "action", "relabel", "thickness"), (totals / count).tolist(), strict=True))
        history.append({"epoch": epoch, **metrics})
        print(json.dumps(history[-1]), flush=True)
        save_checkpoint(str(args.output / "editor-last.pt"), model, optimizer=optimizer, epoch=epoch, extra=extra)
        if metrics["val"]["loss"] < best:
            best = metrics["val"]["loss"]
            save_checkpoint(str(args.output / "editor-best.pt"), model, epoch=epoch, extra=extra)
        save_json_atomic(args.output / "history.json", {"epochs": history, "train_targets": len(train_ids), "val_targets": holdout})


@torch.inference_mode()
def evaluate(args: argparse.Namespace) -> None:
    """Edit each held-out proposal once and score both fixed-size MC pools."""
    doc = read(args.proposals)
    grid = {**protocol(doc), "dz_nm": 5.0, "cap_bins": 2000}
    if doc["split"] != "test":
        raise ValueError("Editor benchmark requires a held-out test proposal export.")
    blob = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if any(blob["extra"]["grid"][key] != grid[key] for key in ("dz_nm", "cap_bins")):
        raise ValueError("Editor and proposals must share the same depth discretization and cap.")
    model = StackEditor(**blob["extra"]["editor"]).to(args.device).eval()
    model.load_state_dict(blob["model_state"])
    simulate, curves, condition = optical_context(args.config, grid, args.tmm_device)
    wavelength = torch.tensor(grid["full_grid_wavelengths_nm"], device=args.device)
    curves, condition = curves.to(args.device), condition.to(args.device)
    names = {name: i for i, name in enumerate(grid["candidate_materials"])}
    groups = []
    for row in tqdm.tqdm(doc["samples"], desc="Editor test"):
        spectrum = row["full_grid"]["target_spectra"]
        stacks = [stack_from_runs(s, names, grid["dz_nm"], model.cap) for s in row["candidate_field_runs"]]
        scorer = StackScorer(simulate, torch.tensor(spectrum), grid["full_grid_wavelengths_nm"], ())
        original = [score.mae for score in original_scores(scorer, stacks, row)]
        batch = collate([(spectrum, stack, stack) for stack in stacks])
        actions, labels, deltas = model(*inputs(batch, wavelength, curves, condition))
        if not all(torch.isfinite(x).all() for x in (actions, labels, deltas)):
            raise FloatingPointError("Editor returned nonfinite predictions.")
        edited = [
            decode_edits(
                stack,
                actions[i, : len(stack)].argmax(-1).tolist(),
                labels[i, : len(stack)].argmax(-1).tolist(),
                (deltas[i, : len(stack)] * model.delta_scale).tolist(),
                model.cap,
            )
            for i, stack in enumerate(stacks)
        ]
        groups.append(
            {
                "sample_index": row["sample_index"],
                "original_mae": original,
                "edited_mae": [s.mae for s in scorer(edited)],
                "original_layers": [len(s) for s in stacks],
                "edited_layers": [len(s) for s in edited],
                "edited_stacks": edited,
            }
        )
    summary = report_metrics(groups, ("original", "edited"))
    save_json_atomic(
        args.output,
        {
            "grid": grid,
            "summary": summary,
            "groups": groups,
            "editor_checkpoint": str(args.checkpoint),
            "generator_checkpoint_step": doc.get("checkpoint_step"),
            "temperature": doc["temperature"],
            "mc_samples": doc["mc_samples"],
        },
    )
    print(json.dumps(summary, indent=2))


def main() -> None:
    """Dispatch offline label generation, training, or held-out evaluation."""
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("label", "train", "evaluate"):
        command = commands.add_parser(name)
        command.add_argument("--config", required=True, help="Generator config for material curves and exact TMM.")
        command.add_argument("--output", type=Path, required=True)
        if name != "train":
            command.add_argument("--proposals", type=Path, required=True)
            command.add_argument("--tmm-device", default="cpu")
        if name != "label":
            command.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    label_parser = commands.choices["label"]
    label_parser.add_argument("--shared-rounds", type=int, default=3)
    label_parser.add_argument("--extra-rounds", type=int, default=4)
    label_parser.add_argument("--trials", type=int, default=12)
    label_parser.add_argument("--step-bins", type=int, default=4)
    label_parser.add_argument("--simplify-tolerance", type=float, default=0.001)
    label_parser.add_argument("--guard-tolerance", type=float, default=0.003)
    label_parser.add_argument("--guard-band", type=float, nargs=2, action="append", default=[])
    label_parser.add_argument("--seed", type=int, default=4)
    train_parser = commands.choices["train"]
    train_parser.add_argument("--labels", type=Path, nargs="+", required=True)
    train_parser.add_argument("--epochs", type=int, default=12)
    train_parser.add_argument("--batch-size", type=int, default=16)
    train_parser.add_argument("--width", type=int, default=128)
    train_parser.add_argument("--blocks", type=int, default=3)
    train_parser.add_argument("--heads", type=int, default=4)
    train_parser.add_argument("--lr", type=float, default=3e-4)
    train_parser.add_argument("--val-fraction", type=float, default=0.1)
    train_parser.add_argument("--delta-scale", type=float, default=10.0)
    train_parser.add_argument("--thickness-weight", type=float, default=1.0)
    train_parser.add_argument("--seed", type=int, default=4)
    commands.choices["evaluate"].add_argument("--checkpoint", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "label" and (
        min(args.shared_rounds, args.extra_rounds) < 0
        or min(args.trials, args.step_bins) <= 0
        or any(not math.isfinite(x) or x < 0 for x in (args.simplify_tolerance, args.guard_tolerance))
    ):
        parser.error("Search rounds and tolerances must be nonnegative; trials and step must be positive.")
    if args.command == "train" and (
        min(args.epochs, args.batch_size, args.width, args.blocks, args.heads) <= 0
        or args.width % args.heads
        or not 0 < args.val_fraction < 1
        or any(not math.isfinite(x) or x <= 0 for x in (args.lr, args.delta_scale, args.thickness_weight))
    ):
        parser.error("Training sizes and scales must be positive, width divisible by heads, and val-fraction in (0, 1).")
    {"label": label, "train": train, "evaluate": evaluate}[args.command](args)


if __name__ == "__main__":
    main()
