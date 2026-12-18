#!/usr/bin/env python
"""Add the fixed mixed-depth policy to the frozen MC8 anchored comparison."""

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


def evaluate_nonzero(suite, brief, source, budget):
    r = unpack_recipe(suite, brief)
    return dict(id=brief["id"], device=brief["device"], family=brief["family"],
                arms={NONZERO: evaluate_arm(r, brief, source, budget)})


def run(output, baseline, checkpoint):
    suite = read_suite(baseline)
    base = read_json(baseline / "protocol.json")
    if (base["suite_id"], base["draws"], base["budget"], base["refiner"]) != (
        suite["id"], 8, 32, "coordinate-editable-only-v1",
    ):
        raise ValueError("The baseline must be the frozen MC8/32-call anchored development run.")
    original = {b["id"]: read_json(baseline / "results" / f"{b['id']}.json") for b in suite["briefs"]}
    if any(row["id"] != key or set(row["arms"]) != set(ARMS) for key, row in original.items()):
        raise ValueError("Incomplete or mismatched baseline cases.")
    state, digest = state_identity(checkpoint)
    if digest != base["checkpoint_sha256"] or state["step"] != base["checkpoint_step"]:
        raise ValueError("The follow-up requires the exact original checkpoint, not a newer rolling save.")
    protocol = dict(base, checkpoint=str(checkpoint.resolve()), baseline=str(baseline.resolve()),
                    hint_policy="keep-4-predicted-plus-two-single-gap-30pct-and-two-joint-35-60pct-v1")
    output.mkdir(parents=True, exist_ok=True)
    protocol_path = output / "protocol.json"
    if protocol_path.exists() and read_json(protocol_path) != protocol:
        raise ValueError("Existing follow-up results use a different protocol.")
    if not protocol_path.exists():
        write_json_atomic(protocol_path, protocol)
    (output / "results").mkdir(exist_ok=True)
    todo = [b for b in suite["briefs"] if not (output / "results" / f"{b['id']}.json").exists()]
    if not todo:
        summarize(output, suite, protocol, baseline=original)
        return
    args = argparse.Namespace(**protocol)
    model = build(state["config"]).to(args.device).eval()
    model.load_state_dict(state["model"])
    del state

    def generate(brief):
        recipe = unpack_recipe(suite, brief)
        recorded = original[brief["id"]]["arms"]["anchored"]["generation"]["hint_bins"]
        planned = mixed_depth_hints(recipe, recorded)
        batch = batch_conditions([recipe] * args.draws, model.max_candidates, args.device)
        hints = torch.tensor(planned, dtype=torch.long, device=args.device)
        source = sample_source(recipe, brief, model, args, batch, depth_hints=hints)
        if source["hint_bins"] != list(map(list, planned)):
            raise RuntimeError("The denoiser did not receive the planned depth hints.")
        return source

    completed = 0

    def save(row):
        nonlocal completed
        write_json_atomic(output / "results" / f"{row['id']}.json", row)
        completed += 1
        new = row["arms"][NONZERO]
        print(f"{completed}/{len(todo)} {row['id']} pass={new['winner']['passed']}, calls={new['calls']}", flush=True)

    print(f"Checkpoint step {args.checkpoint_step:,}; {len(todo)} matched follow-up briefs", flush=True)
    execute_cases(suite, todo, generate, evaluate_nonzero, save, args)
    summarize(output, suite, protocol, baseline=original)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, default=Path("data/anchored_development_v1"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.baseline.resolve() == args.out.resolve():
        parser.error("The follow-up output must not overwrite the baseline.")
    run(args.out, args.baseline, args.checkpoint)


if __name__ == "__main__":
    main()
