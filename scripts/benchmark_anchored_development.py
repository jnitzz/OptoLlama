#!/usr/bin/env python
"""Freeze an anchored development suite and compare starts without retraining."""

from __future__ import annotations

import argparse
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from pathlib import Path
from statistics import mean, median
from time import perf_counter

import torch

from optollama.data.anchored_design import batch_conditions
from optollama.data.solar_coating_shards import fingerprint, read_json, write_json_atomic
from optollama.evaluation.anchored_development import (
    ARMS, FAMILIES, FORMAT, NONZERO, from_field, make_suite, physics_starts, refine_starts, unpack_recipe,
)
from scripts.anchored_design import build, checkpoint_identity as state_identity

DEFAULT_CHECKPOINT = Path("data/output_ANCHORED_DEPTH_FIELD_FULL_01/progress.pt")


def prepare(output):
    output.mkdir(parents=True, exist_ok=True)
    dest = output / "suite.json"
    if dest.exists():
        raise FileExistsError(f"Suite already frozen: {dest}")
    suite = make_suite(Path.cwd())
    write_json_atomic(dest, dict(suite, id=fingerprint(suite)))
    print(f"Froze {len(suite['briefs'])} briefs in {dest}", flush=True)


def sample_source(recipe, brief, model, args, batch, *, depth_hints=None, fixed_capacity=None, capacity_policy=None,
                  depth_temperature=None, material_temperature=None, void_temperature=None):
    rng = torch.Generator(device=args.device).manual_seed(brief["seed"])
    start = perf_counter()
    result = model.sample(batch, steps=args.steps, temperature=args.temperature, generator=rng,
                          depth_temperature=depth_temperature, material_temperature=material_temperature,
                          void_temperature=void_temperature,
                          material_temperature_schedule=getattr(args, "material_temperature_schedule", None),
                          void_temperature_schedule=getattr(args, "void_temperature_schedule", None),
                          duration_mode=getattr(args, "duration_mode", "control"),
                          min_layer_bins=getattr(args, "min_layer_bins", 4),
                          max_layers=brief["max_layers"] if getattr(args, "cap_layers", False) else None,
                          depth_hints=depth_hints, fixed_capacity=fixed_capacity, capacity_policy=capacity_policy)
    arrays = {k: v.cpu() for k, v in result.items() if k != "anchor_nm"}
    outputs = [from_field(recipe, f.tolist()) for f in arrays["fields"]]
    elapsed = perf_counter() - start
    ref = torch.as_tensor(brief["oracle_depth_bins"], dtype=torch.long)
    return dict(designs=outputs, seconds=elapsed, hint_bins=arrays["hints"].tolist(),
                capacity_bins=arrays["capacity"].tolist(),
                undersized_draws=int((arrays["capacity"] < ref).any(1).sum()),
                hint_above_capacity_draws=int((arrays["hints"] > arrays["capacity"]).any(1).sum()),
                final_occupied_bins=(arrays["fields"] >= 0).sum(-1).tolist())


def generate(suite, brief, model, args):
    r = unpack_recipe(suite, brief)
    batch = batch_conditions([r] * args.draws, model.max_candidates, args.device)
    ref = torch.as_tensor(brief["oracle_depth_bins"], device=args.device, dtype=torch.long)
    sources = {}
    for arm in ("anchored", "oracle_depth"):
        hints = ref[None].expand(args.draws, -1) if arm == "oracle_depth" else None
        sources[arm] = sample_source(r, brief, model, args, batch, depth_hints=hints)
        if arm == "oracle_depth" and sources[arm]["undersized_draws"]:
            raise RuntimeError("An oracle allocation did not cover the reference depth.")
    start = perf_counter()
    sources["physics"] = dict(designs=physics_starts(r, brief, args.draws), seconds=perf_counter() - start)
    return sources


def evaluate_arm(recipe, brief, source, budget):
    result = refine_starts(recipe, source["designs"], brief["min_nm"], brief["max_layers"], budget)
    first = result["first_pass"]
    margins = [(row["value"] - goal.values[0]) * (1 if goal.mode == "min" else -1)
               for goal, row in zip(recipe.goals, result["winner"]["goals"], strict=True)
               if goal.mode != "target" and goal.reduction == "band_mean"]
    return dict(result, generation_seconds=source["seconds"], total_seconds=result["seconds"] + source["seconds"],
                worst_band_margin=min(margins) if margins else None,
                generation={k: v for k, v in source.items() if k not in ("seconds", "designs")},
                time_to_first_pass_seconds=None if first is None else first["seconds"] + source["seconds"])


def evaluate_case(suite, brief, sources, budget):
    r = unpack_recipe(suite, brief)
    arms = {}
    # Rotate execution order so process timing is less sensitive to cache warmup.
    offset = brief["seed"] % len(ARMS)
    for name in ARMS[offset:] + ARMS[:offset]:
        arms[name] = evaluate_arm(r, brief, sources[name], budget)
    return dict(id=brief["id"], device=brief["device"], family=brief["family"], arms=arms)


def summarize(output, suite, protocol, *, baseline=None, followup_arms=(NONZERO,), extra_comparisons=(),
              arm_names=None):
    rows = [read_json(output / "results" / f"{b['id']}.json") for b in suite["briefs"]
            if (output / "results" / f"{b['id']}.json").is_file()]
    arms = ARMS if arm_names is None else arm_names
    comparisons = (("anchored", "physics"), ("oracle_depth", "anchored")) if arm_names is None else extra_comparisons
    if baseline is not None:
        arms = (*ARMS, *followup_arms)
        comparisons += tuple((arm, ref) for arm in followup_arms for ref in ARMS) + extra_comparisons
        for row in rows:
            row["arms"] = {**baseline[row["id"]]["arms"], **row["arms"]}
    groups = {}
    for group in ("all", *FAMILIES):
        cohort = [r for r in rows if group == "all" or r["family"] == group]
        if not cohort:
            continue
        stats = {}
        for arm in arms:
            a = [r["arms"][arm] for r in cohort]
            first = [x["time_to_first_pass_seconds"] for x in a if x["time_to_first_pass_seconds"] is not None]
            margins = [x["worst_band_margin"] for x in a if x.get("worst_band_margin") is not None]
            stats[arm] = dict(n=len(a), passes=sum(x["winner"]["passed"] for x in a),
                              passes_before_refinement=sum(x["start_best"]["passed"] for x in a),
                              mean_target_band_mae=mean(x["winner"]["target_mae"] for x in a),
                              mean_calls=mean(x["calls"] for x in a),
                              max_calls=max(x["calls"] for x in a),
                              median_calls_to_first_pass=median(x["first_pass"]["calls"] for x in a if x["first_pass"]) if first else None,
                              median_time_to_first_pass_seconds=median(first) if first else None,
                              median_generation_seconds=median(x["generation_seconds"] for x in a),
                              median_total_seconds=median(x["total_seconds"] for x in a),
                              mean_winner_layers=mean(x["winner"]["layers"] for x in a),
                              mean_winner_editable_nm=mean(x["winner"]["total_nm"] for x in a),
                              mean_constraint_violation=mean(sum(g["error"] for g in x["winner"]["goals"] if g["violated"]) for x in a),
                              mean_worst_band_margin=mean(margins) if margins else None,
                              raw_valid_proposals=sum(x["raw_valid"] for x in a),
                              raw_nonempty_proposals=sum(x["raw_nonempty"] for x in a),
                              mean_distinct_nonempty_after_repair=mean(x["repaired_unique_nonempty"] for x in a),
                              undersized_draws=sum(x["generation"].get("undersized_draws", 0) for x in a),
                              all_draws_undersized=sum(x["generation"].get("undersized_draws", 0) == protocol["draws"] for x in a))
        for arm in followup_arms if baseline is not None else ():
            a = [r["arms"][arm]["generation"] for r in cohort]
            draws = [x["final_occupied_bins"] for x in a]
            stats[arm].update(
                kept_hint_nonempty=sum(any(d) for rows in draws for d in rows[:4]),
                exploratory_slots_nonempty=sum(any(d) for rows in draws for d in rows[4:]),
                cases_all_draws_empty=sum(not any(any(d) for d in rows) for rows in draws),
                hint_above_capacity_draws=sum(
                    sum(any(h > c for h, c in zip(hints, caps, strict=True))
                        for hints, caps in zip(x["hint_bins"], x["capacity_bins"], strict=True)) for x in a),
            )
            if arm == NONZERO:
                stats[arm]["forced_hint_nonempty"] = stats[arm]["exploratory_slots_nonempty"]
        for left, right in comparisons:
            pairs = [(r["arms"][left]["winner"]["passed"], r["arms"][right]["winner"]["passed"]) for r in cohort]
            stats[f"{left}_vs_{right}"] = dict(left_only=pairs.count((True, False)), right_only=pairs.count((False, True)),
                                               both=pairs.count((True, True)), neither=pairs.count((False, False)),
                                               mean_paired_target_mae_delta=mean(r["arms"][left]["winner"]["target_mae"] -
                                                                                 r["arms"][right]["winner"]["target_mae"] for r in cohort))
        groups[group] = stats
    result = dict(protocol=protocol, completed=len(rows), briefs=len(suite["briefs"]), groups=groups)
    write_json_atomic(output / "summary.json", result)
    print(result, flush=True)
    return result


def read_suite(output):
    suite = read_json(output / "suite.json")
    payload = {k: v for k, v in suite.items() if k != "id"}
    if suite["format"] != FORMAT or suite["id"] != fingerprint(payload):
        raise ValueError("Development suite has changed since it was frozen.")
    return suite


def execute_cases(suite, todo, sampler, evaluator, save, args):
    if args.workers == 1:
        for brief in todo:
            save(evaluator(suite, brief, sampler(brief), args.budget))
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            pending = set()
            for brief in todo:
                pending.add(pool.submit(evaluator, suite, brief, sampler(brief), args.budget))
                if len(pending) >= args.workers:
                    done, pending = wait(pending, return_when=FIRST_COMPLETED)
                    for future in done:
                        save(future.result())
            for future in pending:
                save(future.result())


def run(output, args):
    suite = read_suite(output)
    state, digest = state_identity(args.checkpoint)
    protocol = dict(suite_id=suite["id"], checkpoint=str(args.checkpoint.resolve()), checkpoint_sha256=digest,
                    checkpoint_step=state["step"], checkpoint_completed_epochs=state["epoch"],
                    checkpoint_batches_in_epoch=state["batch_index"], steps=args.steps, draws=args.draws,
                    temperature=args.temperature, budget=args.budget, device=args.device, workers=args.workers,
                    refiner="coordinate-editable-only-v1")
    protocol_path = output / "protocol.json"
    if protocol_path.exists() and read_json(protocol_path) != protocol:
        raise ValueError("Existing results use a different protocol.")
    if not protocol_path.exists():
        write_json_atomic(protocol_path, protocol)
    (output / "results").mkdir(exist_ok=True)
    todo = [b for b in suite["briefs"] if not (output / "results" / f"{b['id']}.json").exists()]
    if args.limit is not None:
        todo = todo[:args.limit]
    print(f"Checkpoint step {state['step']:,}; {len(todo)} briefs to run", flush=True)
    if not todo:
        summarize(output, suite, protocol)
        return
    model = build(state["config"]).to(args.device).eval()
    model.load_state_dict(state["model"])
    del state
    completed = 0

    def save(row):
        nonlocal completed
        write_json_atomic(output / "results" / f"{row['id']}.json", row)
        completed += 1
        outcomes = ", ".join(f"{a}:{'pass' if row['arms'][a]['winner']['passed'] else 'fail'}" for a in ARMS)
        print(f"{completed}/{len(todo)} {row['id']} {outcomes}", flush=True)

    execute_cases(suite, todo, lambda brief: generate(suite, brief, model, args), evaluate_case, save, args)
    summarize(output, suite, protocol)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    sub.add_parser("prepare").add_argument("--out", type=Path, required=True)
    runner = sub.add_parser("run")
    runner.add_argument("--out", type=Path, required=True)
    runner.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    runner.add_argument("--device", default="cpu")
    runner.add_argument("--draws", type=int, default=8)
    runner.add_argument("--steps", type=int, default=16)
    runner.add_argument("--temperature", type=float, default=.5)
    runner.add_argument("--budget", type=int, default=32)
    runner.add_argument("--workers", type=int, default=1)
    runner.add_argument("--limit", type=int)
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.action == "prepare":
        prepare(args.out)
    else:
        if min(args.draws, args.steps, args.workers) < 1 or args.budget < args.draws + 2:
            parser.error("Require positive counts and a budget covering the draws plus two checks.")
        run(args.out, args)


if __name__ == "__main__":
    main()
