"""Paired duration decoder ablation on the frozen Anchored development suite."""

import argparse
import math
from pathlib import Path
from statistics import median
from time import perf_counter

import torch

from optollama.data.anchored_design import DZ_NM, batch_conditions
from optollama.data.solar_coating_shards import read_json, write_json_atomic
from optollama.evaluation.anchored_development import FAMILIES, unpack_recipe
from optollama.model.anchored_duration import DURATION_MODES
from scripts.anchored_design import build, checkpoint_identity
from scripts.benchmark_anchored_development import execute_cases, read_suite, sample_source
from scripts.benchmark_anchored_forks import mixed_capacity
from scripts.benchmark_anchored_temperatures import evaluate_raw, evaluate_temperature, metrics, raw_metrics


def evaluate(suite, brief, sources, budget):
    arms = {}
    for mode, source in sources.items():
        start = perf_counter()
        raw = evaluate_raw(suite, brief, source, len(source["designs"]))["result"]
        raw_seconds = perf_counter() - start
        refined = evaluate_temperature(suite, brief, source, budget)["result"]
        arms[mode] = dict(raw=raw, raw_seconds=raw_seconds, refined=refined)
    return dict(id=brief["id"], family=brief["family"], device=brief["device"], arms=arms)


def summarize(rows, briefs, protocol):
    modes = protocol["modes"]
    limits = {b["id"]: b["max_layers"] for b in briefs}
    for row, brief in zip(rows, briefs, strict=True):
        if row["id"] != brief["id"] or set(row["arms"]) != set(modes):
            raise ValueError(f"Unexpected result for {brief['id']}.")
        baseline = row["arms"][modes[0]]["raw"]["generation"]
        for mode, arm in row["arms"].items():
            raw, refined = arm["raw"], arm["refined"]
            if (raw["calls"] != protocol["draws"] or refined["calls"] > protocol["budget"]
                    or len(raw["draws"]) != protocol["draws"]
                    or [d["layers"] for d in raw["draws"]] != refined["raw_layer_counts"]
                    or raw["generation"] != refined["generation"]
                    or any(raw["generation"][k] != baseline[k] for k in ("hint_bins", "capacity_bins"))
                    or (mode != "control" and any(d["too_thin"] for d in raw["draws"]))
                    or (protocol.get("cap_layers") and any(d["layers"] > brief["max_layers"] for d in raw["draws"]))):
                raise ValueError(f"Invalid paired result: {brief['id']} / {mode}.")
    groups = {}
    for group in ("all", *FAMILIES):
        cohort = [r for r in rows if group == "all" or r["family"] == group]
        groups[group] = {}
        for mode in modes:
            arms = [r["arms"][mode] for r in cohort]
            def inputs(stage):
                return [dict(result=r["arms"][mode][stage], max_layers=limits[r["id"]]) for r in cohort]

            groups[group][mode] = dict(
                raw=raw_metrics(inputs("raw")),
                refined=metrics(inputs("refined")),
                median_raw_seconds=median(a["raw_seconds"] for a in arms),
                median_refiner_seconds=median(a["refined"]["seconds"] for a in arms))
    return dict(protocol=protocol, groups=groups)


def run(args):
    suite = read_suite(args.suite_dir)
    briefs = suite["briefs"]
    if len(briefs) != 48 or args.workers < 1:
        raise ValueError("Expected 48 frozen briefs and a positive worker count.")
    state, digest = checkpoint_identity(args.checkpoint)
    protocol = dict(suite_id=suite["id"], checkpoint_sha256=digest, step=state["step"],
                    samples_seen=state["samples_seen"], steps=16, draws=8, budget=32,
                    device=args.device, workers=args.workers, temperature=1., depth_temperature=1.,
                    void_temperature=1., material_temperature_schedule=[1., .75, .5, .15],
                    capacity_policy="four-predicted-two-single-gap-30pct-two-joint-35-60pct-v1",
                    refiner="coordinate-editable-only-v1", decoder="minimum-duration-ffbs-v1",
                    modes=list(DURATION_MODES), minimum="brief.min_nm")
    if state["config"].get("legality"):
        protocol["constraint_conditioning"] = ("when-structured" if None in state["config"]["legality"]["layer_caps"]
                                               else "when-capped")
    if args.cap_layers:
        protocol.update(modes=["final"], cap_layers=True, maximum="brief.max_layers",
                        decoder="minimum-duration-counted-ffbs-v1")
    results = args.out / "results"
    results.mkdir(parents=True, exist_ok=True)
    path = args.out / "protocol.json"
    if path.exists() and read_json(path) != protocol:
        raise ValueError("Protocol changed; use a different output directory.")
    write_json_atomic(path, protocol)
    model = build(state["config"]).to(args.device).eval()
    model.load_state_dict(state["model"])
    del state
    settings = argparse.Namespace(**protocol)
    modes = protocol["modes"]
    order = {b["id"]: i % len(modes) for i, b in enumerate(briefs)}

    def generate(brief):
        recipe = unpack_recipe(suite, brief)
        batch = batch_conditions([recipe] * settings.draws, model.max_candidates, args.device)
        offset = order[brief["id"]]
        settings.min_layer_bins = math.ceil(brief["min_nm"] / DZ_NM)
        sources = {}
        for mode in modes[offset:] + modes[:offset]:
            settings.duration_mode = mode
            sources[mode] = sample_source(
                recipe, brief, model, settings, batch, depth_temperature=settings.depth_temperature,
                void_temperature=settings.void_temperature,
                capacity_policy=lambda h: mixed_capacity(recipe, batch, model.slack_bins, h))
        return sources

    todo = [b for b in briefs if not (results / (b["id"] + ".json")).exists()]
    completed = len(briefs) - len(todo)

    def save(row):
        nonlocal completed
        write_json_atomic(results / (row["id"] + ".json"), row)
        completed += 1
        print(f"{completed}/{len(briefs)} {row['id']}", flush=True)

    if todo:
        execute_cases(suite, todo, generate, evaluate, save, settings)
    rows = [read_json(results / (b["id"] + ".json")) for b in briefs]
    summary = summarize(rows, briefs, protocol)
    write_json_atomic(args.out / "summary.json", summary)
    for mode, arm in summary["groups"]["all"].items():
        print(mode, arm["raw"]["valid_nonempty_passes"], arm["refined"]["passes"],
              arm["refined"]["target_mae"], arm["refined"]["median_generation_s"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite-dir", type=Path, default=Path("data/anchored_development_v1"))
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--cap-layers", action="store_true",
                        help="Run final-only decoding with each brief's shared editable-layer cap.")
    parser.add_argument("--device", default="cuda")
    torch.set_num_threads(1)
    run(parser.parse_args())
