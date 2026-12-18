#!/usr/bin/env python
"""Replay the frozen anchored suite with only depth hints or capacity changed."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from optollama.data.anchored_design import batch_conditions
from optollama.data.solar_coating_shards import read_json, write_json_atomic
from optollama.evaluation.anchored_development import ARMS, NONZERO, mixed_depth_hints, unpack_recipe
from scripts.anchored_design import build
from scripts.benchmark_anchored_development import (
    DEFAULT_CHECKPOINT, evaluate_arm, execute_cases, read_suite, sample_source, state_identity, summarize,
)

HINT_ONLY = "hint_only"
CAPACITY_ONLY = "capacity_only"
DIAGNOSTIC_ARMS = (HINT_ONLY, CAPACITY_ONLY)


def evaluate_ablation(suite, brief, sources, budget):
    recipe = unpack_recipe(suite, brief)
    order = DIAGNOSTIC_ARMS[::1 if brief["seed"] % 2 else -1]
    return dict(id=brief["id"], device=brief["device"], family=brief["family"], arms={
        arm: evaluate_arm(recipe, brief, sources[arm], budget) for arm in order
    })


def run(output, baseline, mixed, checkpoint):
    suite = read_suite(baseline)
    base = read_json(baseline / "protocol.json")
    mix = read_json(mixed / "protocol.json")
    locked = ("suite_id", "checkpoint_sha256", "checkpoint_step", "steps", "draws", "temperature", "budget", "device", "refiner")
    if (base["suite_id"], base["draws"], base["budget"], base["refiner"]) != (
        suite["id"], 8, 32, "coordinate-editable-only-v1",
    ) or any(base[k] != mix[k] for k in locked):
        raise ValueError("The two controls must share the frozen checkpoint, suite, and MC8/32-call protocol.")
    controls = {}
    for brief in suite["briefs"]:
        key = brief["id"]
        a = read_json(baseline / "results" / f"{key}.json")
        m = read_json(mixed / "results" / f"{key}.json")
        if a["id"] != key or m["id"] != key or set(a["arms"]) != set(ARMS) or set(m["arms"]) != {NONZERO}:
            raise ValueError(f"Incomplete or mismatched controls for {key}.")
        controls[key] = dict(arms={**a["arms"], **m["arms"]})
    state, digest = state_identity(checkpoint)
    if digest != base["checkpoint_sha256"] or state["step"] != base["checkpoint_step"]:
        raise ValueError("The diagnostic requires the exact original checkpoint.")
    protocol = dict(base, checkpoint=str(checkpoint.resolve()), baseline=str(baseline.resolve()),
                    mixed=str(mixed.resolve()), diagnostic="crossed-recorded-hints-and-capacity-v1")
    output.mkdir(parents=True, exist_ok=True)
    protocol_file = output / "protocol.json"
    if protocol_file.exists() and read_json(protocol_file) != protocol:
        raise ValueError("Existing diagnostic results use a different protocol.")
    if not protocol_file.exists():
        write_json_atomic(protocol_file, protocol)
    (output / "results").mkdir(exist_ok=True)
    todo = [b for b in suite["briefs"] if not (output / "results" / f"{b['id']}.json").exists()]
    args = argparse.Namespace(**protocol)
    if todo:
        model = build(state["config"]).to(args.device).eval()
        model.load_state_dict(state["model"])
        del state

        def generate(brief):
            recipe = unpack_recipe(suite, brief)
            arms = controls[brief["id"]]["arms"]
            ordinary, exploratory = (arms[k]["generation"] for k in ("anchored", NONZERO))
            if exploratory["hint_bins"] != [list(h) for h in mixed_depth_hints(recipe, ordinary["hint_bins"])]:
                raise ValueError(f"Unexpected mixed hints in {brief['id']}.")
            batch = batch_conditions([recipe] * args.draws, model.max_candidates, args.device)
            sources = {}
            for arm, hint_rows, capacity_rows in (
                (HINT_ONLY, exploratory["hint_bins"], ordinary["capacity_bins"]),
                (CAPACITY_ONLY, ordinary["hint_bins"], exploratory["capacity_bins"]),
            ):
                hints = torch.tensor(hint_rows, dtype=torch.long, device=args.device)
                caps = torch.tensor(capacity_rows, dtype=torch.long, device=args.device)
                result = sample_source(recipe, brief, model, args, batch, depth_hints=hints, fixed_capacity=caps)
                if result["hint_bins"] != hint_rows or result["capacity_bins"] != capacity_rows:
                    raise RuntimeError(f"Intervention changed unplanned inputs for {brief['id']}: {arm}")
                sources[arm] = result
            return sources

        completed = 0

        def save(row):
            nonlocal completed
            write_json_atomic(output / "results" / f"{row['id']}.json", row)
            completed += 1
            outcomes = ", ".join(f"{arm}={row['arms'][arm]['winner']['passed']}" for arm in DIAGNOSTIC_ARMS)
            print(f"{completed}/{len(todo)} {row['id']}: {outcomes}", flush=True)

        print(f"Checkpoint step {args.checkpoint_step:,}; {len(todo)} matched diagnostic briefs", flush=True)
        execute_cases(suite, todo, generate, evaluate_ablation, save, args)
    summarize(output, suite, protocol, baseline=controls, followup_arms=(NONZERO, *DIAGNOSTIC_ARMS),
              extra_comparisons=((HINT_ONLY, NONZERO), (CAPACITY_ONLY, NONZERO), (HINT_ONLY, CAPACITY_ONLY)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, default=Path("data/anchored_development_v1"))
    parser.add_argument("--mixed", type=Path, default=Path("data/anchored_development_v1_nonzero"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    args = parser.parse_args()
    if args.out.resolve() in (args.baseline.resolve(), args.mixed.resolve()):
        parser.error("The diagnostic must not overwrite either control.")
    torch.set_num_threads(1)
    run(args.out, args.baseline, args.mixed, args.checkpoint)


if __name__ == "__main__":
    main()
