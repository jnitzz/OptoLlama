#!/usr/bin/env python
"""Compare a matched anchored training pair and physics on the frozen MC8 suite."""

from __future__ import annotations

import argparse
from pathlib import Path
from time import perf_counter

import torch

from optollama.data.anchored_design import batch_conditions
from optollama.data.solar_coating_shards import read_json, write_json_atomic
from optollama.evaluation.anchored_development import mixed_depth_hints, physics_starts, unpack_recipe
from optollama.model.anchored_depth_field_dfm import budgeted_capacity
from scripts.anchored_design import FORK_ARMS, build, checkpoint_identity
from scripts.benchmark_anchored_development import evaluate_arm, execute_cases, read_suite, sample_source, summarize

ARMS = ("physics", *FORK_ARMS)


def mixed_capacity(recipe, batch, slack, hints):
    # Replay the capacity-only policy without copying hints from another checkpoint.
    seeds = hints.new_tensor(mixed_depth_hints(recipe, hints.tolist()))
    return budgeted_capacity(seeds, batch["gap_open"], batch["budget"], slack)


def evaluate_case(suite, brief, sources, budget):
    recipe = unpack_recipe(suite, brief)
    offset = brief["seed"] % len(ARMS)
    return dict(id=brief["id"], device=brief["device"], family=brief["family"], arms={
        arm: evaluate_arm(recipe, brief, sources[arm], budget) for arm in ARMS[offset:] + ARMS[:offset]
    })


def matched_checkpoints(paths):
    info, models = {}, {}
    for arm, path in zip(FORK_ARMS, paths, strict=True):
        state, digest = checkpoint_identity(path)
        if not state.get("lineage") or state["config"].get("fork_arm") != arm or state["samples_seen"] < 1:
            raise ValueError(f"Expected a trained {arm} fork checkpoint: {path}.")
        common = {k: state[k] for k in ("lineage", "dataset_id", "step", "samples_seen", "epoch", "batch_index", "batch_size", "device_type")}
        common["config"] = {k: v for k, v in state["config"].items() if k != "fork_arm"}
        if info and common != expected:
            raise ValueError("Fork checkpoints must share source, dataset, configuration and training exposure.")
        expected = common
        info[arm] = dict(path=str(path.resolve()), sha256=digest)
        model = build(state["config"]).eval()
        model.load_state_dict(state["model"])
        models[arm] = model
        del state
    expected.pop("config")
    return models, info, expected


def run(suite_dir, output, control, anchored_02, *, device, workers, limit=None):
    if output.resolve() == suite_dir.resolve():
        raise ValueError("Use a separate output directory for the fork benchmark.")
    suite = read_suite(suite_dir)
    if len(suite["briefs"]) != 48 or workers < 1 or (limit is not None and not 1 <= limit <= 48):
        raise ValueError("Expected the frozen 48-brief suite, positive worker count, and optional limit of 1-48.")
    models, check, exposure = matched_checkpoints((control, anchored_02))
    protocol = dict(suite_id=suite["id"], checkpoints=check, exposure=exposure, steps=16, draws=8, temperature=.5,
                    budget=32, device=device, workers=workers, refiner="coordinate-editable-only-v1",
                    capacity_policy="four-predicted-two-single-gap-30pct-two-joint-35-60pct-v1")
    output.mkdir(parents=True, exist_ok=True)
    protocol_file = output / "protocol.json"
    if protocol_file.exists() and read_json(protocol_file) != protocol:
        raise ValueError("Existing results use different checkpoints or protocol; choose a different --out.")
    if not protocol_file.exists():
        write_json_atomic(protocol_file, protocol)
    (output / "results").mkdir(exist_ok=True)
    todo = [b for b in suite["briefs"] if not (output / "results" / f"{b['id']}.json").exists()][:limit]
    args = argparse.Namespace(**protocol)
    if todo:
        for model in models.values():
            model.to(device)

        def generate(brief):
            recipe = unpack_recipe(suite, brief)
            start = perf_counter()
            sources = {"physics": dict(designs=physics_starts(recipe, brief, args.draws), seconds=perf_counter() - start)}
            order = FORK_ARMS if brief["seed"] % 2 else FORK_ARMS[::-1]
            for arm in order:
                model = models[arm]
                batch = batch_conditions([recipe] * args.draws, model.max_candidates, args.device)
                sources[arm] = sample_source(recipe, brief, model, args, batch,
                                             capacity_policy=lambda h: mixed_capacity(recipe, batch, model.slack_bins, h))
            return sources

        def save(row):
            write_json_atomic(output / "results" / f"{row['id']}.json", row)
            print(row["id"], {arm: (a["winner"]["passed"], a["calls"]) for arm, a in row["arms"].items()}, flush=True)

        execute_cases(suite, todo, generate, evaluate_case, save, args)
    return summarize(output, suite, protocol, arm_names=ARMS,
                     extra_comparisons=(("anchored-02", "control"), ("anchored-02", "physics"), ("control", "physics")))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite-dir", type=Path, default=Path("data/anchored_development_v1"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--control", type=Path, required=True)
    parser.add_argument("--anchored-02", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--limit", type=int, help="Run only this many remaining briefs for a smoke test.")
    args = parser.parse_args()
    torch.set_num_threads(1)
    run(args.suite_dir, args.out, args.control, args.anchored_02, device=args.device, workers=args.workers, limit=args.limit)


if __name__ == "__main__":
    main()
