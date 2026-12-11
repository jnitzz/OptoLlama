#!/usr/bin/env python
"""Search, train and evaluate fixed-core coatings without changing legacy model paths."""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
from dataclasses import asdict, replace
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from omegaconf import OmegaConf

from optollama.data.solar_coating import (
    batch_conditions, decode_coating, load_cases, read_coating, validate_split,
)
from optollama.evaluation.solar_coating import Coating, Layer, Objective, optimize_coatings, plain_seeds
from optollama.model.open_vocab_depth_field import OpenVocabularyDepthFieldConfig
from optollama.model.solar_coating_dfm import SolarCoatingDFM

DZ = 5.0
FORMAT = "solar-coating-dfm-v1"


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def scored(coating, error, feasible, result, objective):
    active = objective.active_metric(result)
    ratio = (np.divide(active, objective.bare_active, out=np.ones_like(active),
                       where=objective.bare_active > 0) if active is not None else None)
    return {
        **asdict(coating), "score": error, "feasible": feasible, "added_nm": float(coating.thicknesses().sum()),
        "added_layers": len(coating.front) + len(coating.rear),
        "rat": result.rat.tolist(), "active_absorption": None if result.active_absorption is None else result.active_absorption.tolist(),
        "active_integral_ratio": None if ratio is None else ratio.tolist(),
        "layer_absorption": result.layer_absorption.tolist(),
    }


def output_header(case, objective):
    measured = None
    if case.bare_measurement is not None:
        target, weights = case.bare_measurement
        if weights.any():
            measured = float(np.sum(np.abs(target - objective.baseline.rat) * weights) / weights.sum())
    return {
        "cell": case.name, "core_identity": case.optical_identity(), "fixed_cell": asdict(case.solver.cell),
        "layer_output_order": "front coating reversed | fixed core | rear coating",
        "coating_order": "both sides core outward",
        "wavelength_nm": case.solver.wavelengths.tolist(), "views": [asdict(v) for v in case.solver.views],
        "channels": ["R", "A", "T"], "bare_measured_mae": measured,
        "target": objective.target.tolist(), "target_weights": objective.weights.tolist(),
        "bare": scored(Coating(), *objective.score(objective.baseline), objective.baseline, objective),
        "active_floor": case.active_floor,
    }


def proposal_seeds(paths, mode, orientation):
    """Translate legacy standalone field_runs to seeds; disregard standalone scores."""
    for path in paths:
        payload = json.loads(path.read_text(encoding="utf-8"))
        for row in payload.get("samples", payload.get("coatings", [])):
            if "front" in row or "rear" in row:
                yield read_coating(row)
            elif "field_runs" in row:
                runs = tuple(Layer(r["material"], float(r["thickness_nm"])) for r in row["field_runs"])
                front = runs[::-1] if orientation == "incident-first" else runs
                if mode == "both":
                    yield Coating(front, runs)
                elif mode == "front":
                    yield Coating(front, ())
                else:
                    yield Coating((), runs)


def frontier(ranked):
    points = [(c, (e, len(c.front) + len(c.rear), float(c.thicknesses().sum()))) for c, e, valid, _ in ranked if valid]
    return [
        {"coating": asdict(c), "score": metrics[0], "added_layers": metrics[1], "added_nm": metrics[2]}
        for c, metrics in points
        if not any(all(a <= b for a, b in zip(other, metrics)) and other != metrics for _, other in points)
    ]


def tolerance(objective, coating, seed, trials=12, jitter_nm=1.0):
    rng = np.random.default_rng(seed)
    if not (coating.front or coating.rear):
        return None
    scores = []
    for _ in range(trials):
        ds = coating.thicknesses() + rng.uniform(-jitter_nm, jitter_nm, len(coating.thicknesses()))
        scores.append(objective.score(objective.solver.evaluate(coating.with_thicknesses(np.maximum(ds, 1e-6)))))
    return {"jitter_nm": jitter_nm, "trials": trials, "score_p90": float(np.quantile([s[0] for s in scores], 0.9)),
            "feasible_fraction": float(np.mean([s[1] for s in scores]))}


def search(args, case):
    objective = case.objective()
    report = output_header(case, objective)
    report["arms"] = {}
    modes = ("front", "rear", "both") if args.mode == "all" else (args.mode,)
    for mode in modes:
        proposals = [p for p in proposal_seeds(args.proposals, mode, args.proposal_order)
                     if (p.front or p.rear) and case.limits.allows(p, mode=mode)]
        for tag in ("plain", "proposals") if args.proposals else ("plain",):
            if tag == "proposals" and not proposals:
                report["arms"][f"{mode}/{tag}"] = {"status": "no proposals within coating limits"}
                continue
            seeds = plain_seeds(case.limits, mode, args.seed)
            if tag == "proposals":
                # Interleave proposal starts with the same plain coverage, replacing half the starts.
                plain = seeds
                seeds = (value for pair in itertools.zip_longest(proposals, plain) for value in pair if value is not None)
            generation = args.proposal_seconds if tag == "proposals" else 0
            time_budget = None if args.seconds is None else max(0, args.seconds - (generation or 0))
            ranked, calls, elapsed = optimize_coatings(
                objective, case.limits, seeds, mode=mode, budget=args.budget, max_seconds=time_budget
            )
            top = ranked[0]
            report["arms"][f"{mode}/{tag}"] = {
                "tmm_budget": args.budget, "tmm_calls": calls, "search_seconds": elapsed,
                "proposal_generation_seconds": generation,
                "total_seconds": None if generation is None else generation + elapsed,
                "best": scored(*top, objective), "pareto": frontier(ranked),
                "tolerance_excluded_from_search_budget": tolerance(objective, top[0], args.seed),
            }
    return report


def lattice_coating(case, coating):
    return coating.with_thicknesses(np.rint(coating.thicknesses() / DZ) * DZ) if coating.front or coating.rear else coating


def examples(case, count, rng):
    """Use known outer layers and reproducible manufacturing-bounded augmentation."""
    limits = case.limits
    yield Coating()
    for coating in case.examples:
        quantized = lattice_coating(case, coating)
        if not limits.allows(coating) or not limits.allows(quantized):
            raise ValueError(f"{case.name}: a reference coating violates limits before or after 5 nm rasterization.")
        yield quantized
    lo, hi = int(np.ceil(limits.min_nm / DZ)), int(np.floor(limits.max_nm / DZ))
    if lo > hi:
        raise ValueError("No thicknesses in coating bounds on the 5 nm grid.")
    for i in range(count):
        availability = (i % 3 != 1, i % 3 != 0)
        sides = []
        for allowed, enabled in zip(availability, limits.enabled, strict=True):
            num = int(rng.integers(1, limits.max_layers + 1)) if allowed and enabled else 0
            if len(limits.materials) == 1:
                num = min(1, num)
            side = []
            for _ in range(num):
                bank = [name for name in limits.materials if not side or name != side[-1].material]
                side.append(Layer(str(rng.choice(bank)), int(rng.integers(lo, hi + 1)) * DZ))
            sides.append(tuple(side))
        pair = Coating(*sides)
        if limits.allows(pair):
            yield pair


def labeled_cases(cases, split, count, seed):
    rng = np.random.default_rng(seed)
    return [
        (case, result.rat, np.ones_like(result.rat), coat)
        for case in cases.values() if case.split == split
        for coat in examples(case, count, rng)
        for result in (case.solver.evaluate(coat),)
    ]


def train(args, cases):
    validate_split(cases.values())
    config = OpenVocabularyDepthFieldConfig(
        spectrum_shape=(6, args.points), depth_bins=args.bins, depth_patch_size=4, max_candidates=args.candidates,
        d_model=args.width, n_blocks=args.blocks, n_heads=args.heads, spectrum_encoder_heads=args.heads,
        spectrum_encoder_blocks=1, spectrum_patch_size=4, spectrum_patch_stride=4,
        query_spectrum=True, candidate_cross_attention=True, fp32_attention=True,
    )
    train_cases = labeled_cases(cases, "train", args.examples, args.seed)
    val_cases = labeled_cases(cases, "val", max(4, args.examples // 2), args.seed + 1)
    if not train_cases or not val_cases:
        raise ValueError("Training requires at least one train family and a distinct validation family.")
    model = SolarCoatingDFM(config, min(args.slack, args.bins)).to(args.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    params = sum(p.numel() for p in model.parameters())
    history = []
    rng = np.random.default_rng(args.seed)
    best = float("inf")
    args.checkpoint.parent.mkdir(parents=True, exist_ok=True)
    for epoch in range(1, args.epochs + 1):
        metrics = {}
        for split, dataset in (("train", train_cases), ("val", val_cases)):
            training = split == "train"
            model.train(training)
            indices = rng.permutation(len(dataset)) if training else np.arange(len(dataset))
            totals = {}
            generator = torch.Generator(device=args.device).manual_seed(args.seed + epoch if training else args.seed)
            for block in range(0, len(indices), args.batch_size):
                items = [dataset[i] for i in indices[block:block + args.batch_size]]
                batch, _ = batch_conditions(items, points=args.points, candidates=args.candidates, bins=args.bins,
                                            dz=DZ, device=args.device, rng=rng if training else None)
                with torch.set_grad_enabled(training):
                    terms = model.loss(batch, length_weight=args.length_weight, generator=generator)
                    if not torch.isfinite(terms["loss"]):
                        raise FloatingPointError(f"Nonfinite {split} loss.")
                    if training:
                        optimizer.zero_grad(set_to_none=True)
                        terms["loss"].backward()
                        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
                        optimizer.step()
                for key, value in terms.items():
                    totals[key] = totals.get(key, 0) + float(value.detach()) * len(items)
            metrics[split] = {key: value / len(dataset) for key, value in totals.items()}
        history.append({"epoch": epoch, **metrics})
        print(f"Epoch {epoch}: train={metrics['train']['loss']:.4f}, validation={metrics['val']['loss']:.4f}", flush=True)
        if (value := metrics["val"]["loss"]) < best:
            best = value
            temp = args.checkpoint.with_suffix(".tmp")
            torch.save({"format": FORMAT, "epoch": epoch, "config": config.to_dict(), "slack_bins": model.slack_bins,
                        "weights": model.state_dict(), "dz": DZ, "train_families": sorted({
                            c.family for c in cases.values() if c.split != "test"
                        }), "train_core_ids": sorted({
                            c.optical_identity() for c in cases.values() if c.split != "test"
                        })}, temp)
            temp.replace(args.checkpoint)
    return {"parameters": params, "train_examples": len(train_cases), "val_examples": len(val_cases), "history": history}


def load_model(args):
    checkpoint = torch.load(args.checkpoint, weights_only=True, map_location=args.device)
    if checkpoint.get("format") != FORMAT:
        raise ValueError("Expected a solar coating checkpoint, not a legacy depth-field model.")
    config = OpenVocabularyDepthFieldConfig.from_dict(checkpoint["config"])
    model = SolarCoatingDFM(config, checkpoint["slack_bins"]).to(args.device).eval()
    model.load_state_dict(checkpoint["weights"])
    return model, checkpoint


def proposals_from_model(args, case, objective, model, checkpoint, seed):
    config = model.open_vocab_config
    generator = torch.Generator(device=args.device).manual_seed(seed)
    coatings = []
    started = perf_counter()
    for offset in range(0, args.mc, args.batch_size):
        count = min(args.mc - offset, args.batch_size)
        batch, banks = batch_conditions([(case, objective.target, objective.weights, None)] * count,
                                        points=config.spectrum_shape[1], candidates=config.max_candidates,
                                        bins=config.depth_bins, dz=checkpoint["dz"], device=args.device)
        fields = model.generate(batch, steps=args.steps, temperature=args.temperature, generator=generator).cpu()
        coatings.extend(decode_coating(row, bank, model.void_id, checkpoint["dz"]) for row, bank in zip(fields, banks, strict=True))
    return coatings, perf_counter() - started


def predict_case(args, case, objective, model, checkpoint, seed):
    coatings, elapsed = proposals_from_model(args, case, objective, model, checkpoint, seed)
    ranked = [(c, *objective.score(result), result) for c in dict.fromkeys(coatings) if case.limits.allows(c)
              for result in (objective.solver.evaluate(c),)]
    ranked.sort(key=lambda item: (not item[2], item[1]))
    return {
        "attempts": len(coatings), "valid": sum(case.limits.allows(c) for c in coatings),
        "valid_nonempty": sum(case.limits.allows(c) and bool(c.front or c.rear) for c in coatings),
        "unique_scored": len(ranked), "sampling_seconds": elapsed,
        "best": scored(*ranked[0], objective) if ranked else None,
        "coatings": [scored(*row, objective) for row in ranked],
    }


def evaluate(args, cases, model, checkpoint):
    data = labeled_cases(cases, "test", args.examples, args.seed + 2)
    if not data:
        raise ValueError("No held-out test recipes.")
    summaries = []
    for i, (case, rat, weights, coating) in enumerate(data):
        if case.family in checkpoint["train_families"] or case.optical_identity() in checkpoint["train_core_ids"]:
            raise ValueError(f"Test cell overlaps training or validation: {case.name}")
        objective = Objective(case.solver, rat, weights, active_floor=case.active_floor, photon_flux=case.photon_flux)
        result = predict_case(args, case, objective, model, checkpoint, args.seed + i)
        result.pop("coatings")
        bare = objective.score(objective.baseline)[0]
        best = result["best"]
        row = dict(cell=case.name, reference_coating=asdict(coating), bare_score=bare, **result)
        row["best_feasible_or_bare"] = min(bare, best["score"]) if best and best["feasible"] else bare
        summaries.append(row)
    return {"examples": len(summaries), "cells": sorted({r["cell"] for r in summaries}),
            "mean_bare": float(np.mean([r["bare_score"] for r in summaries])),
            "mean_best_feasible_or_bare": float(np.mean([r["best_feasible_or_bare"] for r in summaries])),
            "rows": summaries}


def import_shards(args):
    """Sample native layer tokens, lock a contiguous core, and emit a resimulation manifest."""
    from safetensors import safe_open
    from optollama.data import init_tokens
    from optollama.data.dataset import collect_safetensor_paths
    from optollama.data.open_layer import parse_layer_stack

    _, _, ids, _, _, _, eos, pad, mask = init_tokens(str(args.tokens))
    names = tuple(path.stem for path in sorted(args.materials_dir.glob("*.csv")))
    indices = {name: i for i, name in enumerate(names)}
    cells = []
    rng = np.random.default_rng(args.seed)
    families = {}
    paths = collect_safetensor_paths(args.shards)
    if args.examples < 3:
        raise ValueError("Request at least three examples to populate train/val/test.")
    for path in paths:
        with safe_open(path, framework="pt", device="cpu") as file:
            stacks = file.get_slice("thin_films")
            choices = rng.choice(stacks.get_shape()[0], min(args.examples * 8, stacks.get_shape()[0]), replace=False)
            for row in choices:
                mats, thickness = parse_layer_stack(stacks[int(row):int(row) + 1], ids, indices,
                                                     eos_idx=eos, pad_idx=pad, msk_idx=mask, merge_adjacent=False)
                if len(mats) < 2:
                    continue
                material_order = tuple(names[i] for i in mats)
                starts = [(a, b) for a, b in ((1, len(mats)), (0, len(mats) - 1), (1, len(mats) - 1))
                          if a < b and all(20 <= d <= 180 for d in thickness[:a] + thickness[b:])
                          and sum(thickness[:a] + thickness[b:]) <= 360]
                if not starts:
                    continue
                a, b = starts[int(rng.integers(len(starts)))]
                signature = material_order[a:b]
                signature = min(signature, signature[::-1])
                family = hashlib.sha256(json.dumps(signature).encode()).hexdigest()[:16]
                split = families.setdefault(family, ("train", "val", "test")[len(families) % 3])
                cells.append({"id": f"import-{len(cells):05}", "family": family, "split": split, "core_slice": [a, b],
                              "full_stack": [{"material": name, "thickness_nm": d}
                                             for name, d in zip(material_order, thickness, strict=True)]})
                if len(cells) >= args.examples:
                    break
        if len(cells) >= args.examples:
            break
    if set(c["split"] for c in cells) != {"train", "val", "test"}:
        raise ValueError("Not enough distinct core families to populate all splits.")
    used = sorted({row["material"] for cell in cells for row in cell["full_stack"]})
    manifest = {"grid_nm": args.grid, "coating": {"materials": used}, "nk": {
        name: str((args.materials_dir / f"{name}.csv").resolve()) for name in used}, "cells": cells}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    OmegaConf.save(OmegaConf.create(manifest), args.output)
    print(f"Imported {len(cells)} recipes; stored spectra will be recomputed at training time.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recipe", type=Path, default=Path("configs/solar_coating_demo.yaml"))
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--seed", type=int, default=4)
    sub = parser.add_subparsers(dest="action", required=True)
    search_parser = sub.add_parser("search")
    train_parser = sub.add_parser("train")
    sample_parser = sub.add_parser("sample")
    eval_parser = sub.add_parser("evaluate")
    import_parser = sub.add_parser("import-shards")
    for p in (search_parser, sample_parser):
        p.add_argument("--cell", default="demo-cell")
    for p in (search_parser, train_parser, sample_parser, eval_parser, import_parser):
        p.add_argument("--output", type=Path, required=True)
    for p in (train_parser, sample_parser, eval_parser):
        p.add_argument("--checkpoint", type=Path, required=True)
        p.add_argument("--batch-size", type=int, default=8)
    for p in (sample_parser, eval_parser):
        p.add_argument("--mc", type=int, default=32)
        p.add_argument("--steps", type=int, default=16)
        p.add_argument("--temperature", type=float, default=0.5)
    for p in (train_parser, eval_parser, import_parser):
        p.add_argument("--examples", type=int, default=32, help="Random coating pairs per recipe, or recipe count when importing.")
    search_parser.add_argument("--mode", choices=("all", "front", "rear", "both"), default="all")
    search_parser.add_argument("--budget", type=int, default=80)
    search_parser.add_argument("--seconds", type=float)
    search_parser.add_argument("--proposals", type=Path, action="append", default=[])
    search_parser.add_argument("--proposal-order", choices=("incident-first", "core-outward"), default="incident-first")
    search_parser.add_argument("--proposal-seconds", type=float, default=None)
    sample_parser.add_argument("--mode", choices=("front", "rear", "both"), default="both")
    for name, default in (("epochs", 20), ("bins", 80), ("slack", 16), ("width", 64),
                          ("blocks", 2), ("heads", 4), ("points", 32), ("candidates", 24)):
        train_parser.add_argument("--" + name, type=int, default=default)
    train_parser.add_argument("--lr", type=float, default=0.001)
    train_parser.add_argument("--length-weight", type=float, default=0.1)
    import_parser.add_argument("--shards", nargs="+", required=True)
    import_parser.add_argument("--tokens", type=Path, required=True)
    import_parser.add_argument("--materials-dir", type=Path, required=True)
    import_parser.add_argument("--grid", nargs=3, type=float, default=[420, 850, 65])
    args = parser.parse_args()
    if args.action == "import-shards":
        import_shards(args)
        return
    for key in ("threads", "epochs", "batch_size", "mc", "steps", "points", "bins"):
        if getattr(args, key, 1) < 1:
            parser.error(f"--{key.replace('_', '-')} must be positive")
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    cases = load_cases(args.recipe)
    if args.action == "search":
        if args.seconds is not None and (not np.isfinite(args.seconds) or args.seconds <= 0):
            parser.error("--seconds must be positive and finite")
        if args.proposal_seconds is not None and (not np.isfinite(args.proposal_seconds) or args.proposal_seconds < 0):
            parser.error("--proposal-seconds must be nonnegative and finite")
        if args.seconds is not None and args.proposals and args.proposal_seconds is None:
            parser.error("Supply --proposal-seconds for an end-to-end time-budget comparison.")
        result = search(args, cases[args.cell])
    elif args.action == "train":
        result = train(args, cases)
    else:
        model, checkpoint = load_model(args)
        if args.action == "sample":
            case = cases[args.cell]
            if args.mode != "both":
                flags = tuple(enabled and args.mode == side for enabled, side in zip(case.limits.enabled, ("front", "rear")))
                case = replace(case, limits=replace(case.limits, enabled=flags))
            objective = case.objective()
            result = {**output_header(case, objective), **predict_case(args, case, objective, model, checkpoint, args.seed)}
        else:
            result = evaluate(args, cases, model, checkpoint)
        result.update(checkpoint=str(args.checkpoint), steps=args.steps, temperature=args.temperature)
    write_json(args.output, result)
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
