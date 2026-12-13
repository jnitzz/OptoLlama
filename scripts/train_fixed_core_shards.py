#!/usr/bin/env python
"""Stream precomputed fixed-core labels and checkpoint exact single-device progress."""

from __future__ import annotations

import argparse
import math
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open

from optollama.data.solar_coating_shards import BINS, DZ, FORMAT, PAD, batch_conditions, plan_arrays, read_json, write_json_atomic
from optollama.model.open_vocab_depth_field import OpenVocabularyDepthFieldConfig
from optollama.model.solar_coating_dfm import SolarCoatingDFM
from scripts.solar_coating import FORMAT as MODEL_FORMAT


PROGRESS_FORMAT = "fixed-core-training-progress-v1"
BATCH_KEYS = ("core_material", "core_nm", "fields", "rat")


def load_dataset(path):
    plan, manifest = (read_json(path / name) for name in ("plan.json", "manifest.json"))
    if plan["format"] != FORMAT or manifest["format"] != FORMAT or plan["id"] != manifest["plan_id"]:
        raise ValueError("The finalized manifest does not match the fixed-core plan.")
    return plan, manifest


def selected_rows(parts, count, seed):
    """Deterministic subset covering the complete shard list without loading it into RAM."""
    rng = np.random.default_rng(seed)
    order = [parts[i] for i in rng.permutation(len(parts))]
    remaining = min(count, sum(p["rows"] for p in parts))
    available = sum(p["rows"] for p in order)
    for entry in order:
        if remaining <= 0:
            break
        rows = entry["rows"]
        take = min(rows, remaining, max(1, round(remaining * rows / available)))
        yield entry, np.sort(rng.choice(rows, take, replace=False))
        remaining -= take
        available -= rows


def shard_tensors(handle, keys=BATCH_KEYS):
    return {key: handle.get_tensor(key) for key in keys}


def batch_rows(data, indices):
    return {key: value[indices] for key, value in data.items()}


def save_atomic(path, payload):
    tmp = path.with_suffix(".tmp")
    torch.save(payload, tmp)
    tmp.replace(path)


def validate(model, args, manifest, wl, nk):
    model.eval()
    rng = torch.Generator(device=args.device).manual_seed(args.seed + 8)
    sums, seen = Counter(), 0
    with torch.no_grad():
        for part, ids in selected_rows(manifest["parts"]["val"], args.val_samples, args.seed + 7):
            with safe_open(args.data / part["path"], framework="pt", device="cpu") as src:
                data = shard_tensors(src)
                for start in range(0, len(ids), args.batch_size):
                    idx = ids[start:start + args.batch_size]
                    batch = batch_conditions(batch_rows(data, idx), wl, nk, points=args.points,
                                             candidates=args.candidates, device=args.device)
                    terms = model.loss(batch, length_weight=args.length_weight, generator=rng)
                    sums.update({k: float(v) * len(idx) for k, v in terms.items()})
                    seen += len(idx)
    model.train()
    metrics = {k: v / seen for k, v in sums.items()}
    if not all(map(math.isfinite, metrics.values())):
        raise FloatingPointError("Nonfinite validation metrics.")
    return metrics, seen


def make_model(args):
    config = OpenVocabularyDepthFieldConfig(
        spectrum_shape=(6, args.points), depth_bins=BINS, depth_patch_size=4, max_candidates=args.candidates,
        d_model=args.width, n_blocks=args.blocks, n_heads=args.heads, spectrum_encoder_heads=args.heads,
        spectrum_encoder_blocks=1, spectrum_patch_size=4, spectrum_patch_stride=4,
        query_spectrum=True, candidate_cross_attention=True, fp32_attention=True,
    )
    return SolarCoatingDFM(config, args.slack).to(args.device), config


def train(args):
    plan, manifest = load_dataset(args.data)
    wl, nk = plan_arrays(plan)
    if args.candidates < len(nk):
        raise ValueError("Model candidate capacity is smaller than the dataset material bank.")
    torch.manual_seed(args.seed)
    model, config = make_model(args)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    params = sum(p.numel() for p in model.parameters())
    signature = {"dataset": manifest["id"], "config": config.to_dict(), "slack": args.slack, "seed": args.seed,
                 "batch_size": args.batch_size, "lr": args.lr, "length_weight": args.length_weight,
                 "val_samples": args.val_samples, "validate_every_samples": args.validate_every_samples}
    args.out.mkdir(parents=True, exist_ok=True)
    progress = args.out / "progress.pt"
    state = {"epoch": 1, "shard": 0, "offset": 0, "steps": 0, "samples": 0,
             "last_val_step": -1, "last_val_samples": 0, "best": float("inf"),
             "history": [], "epoch_samples": 0, "epoch_totals": {}}
    if args.resume:
        ckpt = torch.load(args.resume, map_location="cpu", weights_only=True)
        if ckpt["format"] != PROGRESS_FORMAT or ckpt["signature"] != signature:
            raise ValueError("Resume requires the same dataset and training/validation settings.")
        model.load_state_dict(ckpt["weights"])
        optimizer.load_state_dict(ckpt["optimizer"])
        state = ckpt["state"]
        torch.set_rng_state(ckpt["cpu_rng"])
        if args.device.startswith("cuda") and ckpt["cuda_rng"] is not None:
            torch.cuda.set_rng_state(ckpt["cuda_rng"], args.device)
        print(f"Resuming epoch {state['epoch']} shard {state['shard']} row {state['offset']} step {state['steps']}", flush=True)
    elif progress.exists() or (args.out / "best.pt").exists():
        raise FileExistsError(f"Existing run at {args.out}; pass --resume explicitly.")

    print(f"Fixed-core streaming: {params:,} parameters, {manifest['rows']} saved rows", flush=True)

    def save_progress():
        save_atomic(progress, {"format": PROGRESS_FORMAT, "signature": signature, "state": state,
                               "weights": model.state_dict(), "optimizer": optimizer.state_dict(),
                               "cpu_rng": torch.get_rng_state(),
                               "cuda_rng": torch.cuda.get_rng_state(args.device) if args.device.startswith("cuda") else None})
        write_json_atomic(args.out / "training.json", {"parameters": params, "dataset_id": manifest["id"], **state,
                                                     "best": state["best"] if math.isfinite(state["best"]) else None})

    def run_validation(epoch):
        if state["last_val_step"] == state["steps"]:
            return
        metrics, n = validate(model, args, manifest, wl, nk)
        report = {"epoch": epoch, "step": state["steps"], "samples_seen": state["samples"], "val_examples": n,
                  "train": {k: v / state["epoch_samples"] for k, v in state["epoch_totals"].items()}, "val": metrics}
        state["last_val_step"] = state["steps"]
        state["last_val_samples"] = state["samples"]
        state["history"].append(report)
        print(f"Epoch {epoch} step {state['steps']:,} samples={state['samples']:,}: "
              f"train={report['train']['loss']:.5f} val={metrics['loss']:.5f}", flush=True)
        if metrics["loss"] < state["best"]:
            state["best"] = metrics["loss"]
            save_atomic(args.out / "best.pt", {"format": MODEL_FORMAT, "epoch": epoch, "samples_seen": state["samples"],
                        "config": config.to_dict(), "slack_bins": model.slack_bins, "weights": model.state_dict(),
                        "dz": DZ, "train_families": [], "train_core_ids": [],
                        "shard_family_library": plan["materials"], "dataset_id": manifest["id"]})

    model.train()
    parts = manifest["parts"]["train"]
    while state["epoch"] <= args.epochs and (not args.max_steps or state["steps"] < args.max_steps):
        epoch = state["epoch"]
        order = np.random.default_rng([args.seed, epoch]).permutation(len(parts))
        for position in range(state["shard"], len(parts)):
            index = int(order[position])
            part = parts[index]
            ids = np.random.default_rng([args.seed, epoch, index]).permutation(part["rows"])
            with safe_open(args.data / part["path"], framework="pt", device="cpu") as src:
                data = shard_tensors(src)
                for start in range(state["offset"], len(ids), args.batch_size):
                    selected = ids[start:start + args.batch_size]
                    step = state["steps"]
                    rng = np.random.default_rng([args.seed, step, 1])
                    generator = torch.Generator(device=args.device).manual_seed(args.seed + 1 + step)
                    batch = batch_conditions(batch_rows(data, selected), wl, nk, points=args.points, candidates=args.candidates,
                                             device=args.device, rng=rng)
                    optimizer.zero_grad(set_to_none=True)
                    terms = model.loss(batch, length_weight=args.length_weight, generator=generator)
                    if not torch.isfinite(terms["loss"]):
                        raise FloatingPointError(f"Nonfinite training loss at step {step + 1}.")
                    terms["loss"].backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
                    optimizer.step()
                    state.update(shard=position, offset=start + len(selected), steps=step + 1)
                    state["samples"] += len(selected)
                    state["epoch_samples"] += len(selected)
                    for key, value in terms.items():
                        state["epoch_totals"][key] = state["epoch_totals"].get(key, 0) + float(value.detach()) * len(selected)
                    if state["samples"] - state["last_val_samples"] >= args.validate_every_samples:
                        run_validation(epoch)
                        save_progress()
                    elif state["steps"] % args.checkpoint_every_steps == 0:
                        save_progress()
                        print(f"Saved progress at step {state['steps']:,}, {state['samples']:,} samples", flush=True)
                    if args.max_steps and state["steps"] >= args.max_steps:
                        save_progress()
                        return
            state.update(shard=position + 1, offset=0)
        run_validation(epoch)
        state.update(epoch=epoch + 1, shard=0, offset=0, epoch_samples=0, epoch_totals={})
        save_progress()


def benchmark(args):
    from optollama.data.solar_coating import CoatingCase, decode_coating
    from optollama.evaluation.solar_coating import FixedCell, FixedCoreTMM, Layer, Limits, View
    from scripts.solar_coating import compare_search, load_model, proposals_from_model

    plan, manifest = load_dataset(args.data)
    wl, nk = plan_arrays(plan)
    model, checkpoint = load_model(args)
    if checkpoint.get("dataset_id") != manifest["id"]:
        raise ValueError("Checkpoint did not train on this dataset manifest.")
    names = tuple(plan["materials"])
    catalog = {**dict(zip(names, nk, strict=True)), "air": np.ones_like(wl, dtype=complex)}
    limits = Limits(names, max_layers=3, max_added_nm=BINS * DZ)
    views = (View("front"), View("rear"))
    totals, results = Counter(), []
    for part, ids in selected_rows(manifest["parts"]["test"], args.samples, args.seed):
        with safe_open(args.data / part["path"], framework="pt", device="cpu") as src:
            data = shard_tensors(src, (*BATCH_KEYS, "source_file", "source_row"))
            for idx in ids.tolist():
                row = {k: t[idx].numpy() for k, t in data.items()}
                core = FixedCell(tuple(Layer(names[k], float(d)) for k, d in zip(row["core_material"], row["core_nm"],
                                                                                strict=True) if k != PAD))
                coating = decode_coating(np.where(row["fields"] == PAD, len(names), row["fields"]), names, len(names), DZ)
                solver = FixedCoreTMM(core, wl, catalog, views)
                key = f"{int(row['source_file'])}:{int(row['source_row'])}"
                rat = row["rat"].astype(np.float32)
                case = CoatingCase(key, key, "test", solver, limits, (coating,), rat, np.ones_like(rat))
                objective = case.objective()
                generated = proposals_from_model(args, case, objective, model, checkpoint, args.seed + len(results))
                for candidate in generated[0]:
                    films = candidate.front + candidate.rear
                    if not films:
                        totals["empty"] += 1
                    elif limits.allows(candidate):
                        totals["valid_nonempty"] += 1
                    else:
                        totals["invalid_nonempty"] += 1
                        totals["over_layer_count"] += max(len(candidate.front), len(candidate.rear)) > limits.max_layers
                        totals["out_of_layer_thickness"] += any(not limits.min_nm <= x.thickness_nm <= limits.max_nm for x in films)
                        totals["over_total_thickness"] += int(candidate.thicknesses().sum() > limits.max_added_nm)
                scores = compare_search(case, objective, generated, args.seed + len(results), args.budget)
                results.append({"source": key, **scores})
    args.out.parent.mkdir(parents=True, exist_ok=True)
    summary = {k: {"mean_rat_mae": float(np.mean([r[k]["score"] for r in results])),
                   "mean_tmm_calls": float(np.mean([r[k]["tmm_calls"] for r in results])),
                   "mean_seconds": float(np.mean([r[k]["seconds"] for r in results]))}
               for k in ("plain", "model_seeded")}
    write_json_atomic(args.out, {"examples": len(results), "mc": args.mc, "steps": args.steps,
                                 "optical_budget": args.budget, "proposal_counts": dict(totals),
                                 "search": summary, "rows": results})
    print(f"Optical benchmark: {summary}; proposals: {dict(totals)}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    training, test = sub.add_parser("train"), sub.add_parser("benchmark")
    for p in (training, test):
        p.add_argument("--data", type=Path, required=True)
        p.add_argument("--out", type=Path, required=True)
        p.add_argument("--device", default="cuda")
        p.add_argument("--threads", type=int, default=2)
        p.add_argument("--seed", type=int, default=4)
        p.add_argument("--batch-size", type=int, default=32)
    training.add_argument("--resume", type=Path)
    for name, value in (("epochs", 20), ("width", 128), ("blocks", 4), ("heads", 4), ("points", 64), ("slack", 16),
                        ("candidates", 24), ("val-samples", 1024), ("validate-every-samples", 100_000),
                        ("checkpoint-every-steps", 500), ("max-steps", 0)):
        training.add_argument("--" + name, type=int, default=value)
    training.add_argument("--lr", type=float, default=0.0005)
    training.add_argument("--length-weight", type=float, default=0.1)
    test.add_argument("--checkpoint", type=Path, required=True)
    for name, value in (("mc", 16), ("steps", 16), ("samples", 32), ("budget", 24)):
        test.add_argument("--" + name, type=int, default=value)
    test.add_argument("--temperature", type=float, default=0.5)
    args = parser.parse_args()
    for name in ("batch_size", "threads", "epochs", "points", "val_samples", "validate_every_samples",
                 "checkpoint_every_steps", "mc", "steps", "samples", "budget"):
        if getattr(args, name, 1) < 1:
            parser.error(f"--{name.replace('_', '-')} must be positive")
    if getattr(args, "max_steps", 0) < 0:
        parser.error("--max-steps must be nonnegative")
    torch.set_num_threads(args.threads)
    (train if args.action == "train" else benchmark)(args)


if __name__ == "__main__":
    main()
