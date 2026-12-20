"""Paired temperature sweep on the frozen 48-brief anchored development suite."""

import argparse
from pathlib import Path
from statistics import median, mean

import torch

from optollama.data.anchored_design import batch_conditions
from optollama.data.solar_coating_shards import read_json, write_json_atomic
from optollama.evaluation.anchored_development import FAMILIES, unpack_recipe
from scripts.anchored_design import build, checkpoint_identity, sampling_steps
from scripts.benchmark_anchored_development import evaluate_arm, execute_cases, read_suite, sample_source
from scripts.benchmark_anchored_forks import mixed_capacity


def evaluate_temperature(suite, brief, source, budget):
    a = evaluate_arm(unpack_recipe(suite, brief), brief, source, budget)
    return dict(id=brief["id"], family=brief["family"], max_layers=brief["max_layers"], result=a)


def metrics(rows):
    arms = [r["result"] for r in rows]
    counts = [n for a in arms for n in a["raw_layer_counts"]]
    nonempty = sum(n > 0 for n in counts)
    return dict(briefs=len(rows), proposals=len(counts), nonempty=nonempty,
                valid_nonempty=sum(a["raw_valid"] for a in arms) - (len(counts) - nonempty),
                median_raw_layers=median(counts),
                over_limit=sum(n > r["max_layers"] for r in rows for n in r["result"]["raw_layer_counts"]),
                distinct_after_cleanup=mean(a["repaired_unique_nonempty"] for a in arms),
                passes_after_cleanup=sum(a["start_best"]["passed"] for a in arms),
                passes=sum(a["winner"]["passed"] for a in arms),
                target_mae=mean(a["winner"]["target_mae"] for a in arms),
                mean_layers=mean(a["winner"]["layers"] for a in arms),
                mean_nm=mean(a["winner"]["total_nm"] for a in arms),
                mean_calls=mean(a["calls"] for a in arms),
                median_generation_s=median(a["generation_seconds"] for a in arms))


def run(args):
    suite = read_suite(args.suite_dir)
    state, digest = checkpoint_identity(args.checkpoint)
    args.steps = sampling_steps(state["config"], args.steps)
    if len(suite["briefs"]) != 48 or args.steps < 1 or args.workers < 1:
        raise ValueError("Expected 48 frozen briefs and positive steps and workers.")
    protocol = dict(suite_id=suite["id"], checkpoint_sha256=digest, step=state["step"],
                    samples_seen=state["samples_seen"], draws=8, budget=32, steps=args.steps,
                    device=args.device, refiner="coordinate-editable-only-v1",
                    capacity_policy="four-predicted-two-single-gap-30pct-two-joint-35-60pct-v1")
    if args.reuse_03:
        saved = read_json(args.reuse_03 / "protocol.json")
        if saved["temperature"] != .5 or any(saved[k] != v for k, v in protocol.items()):
            raise ValueError("Anchored 03 reference must match this checkpoint, suite and protocol.")
    args.out.mkdir(parents=True, exist_ok=True)
    protocol_file = args.out / "protocol.json"
    if protocol_file.exists() and read_json(protocol_file) != protocol:
        raise ValueError("Different checkpoint or protocol; choose a fresh output directory.")
    write_json_atomic(protocol_file, protocol)
    model = build(state["config"]).to(args.device).eval()
    model.load_state_dict(state["model"])
    del state
    result = {}
    for temp in args.temperatures:
        folder = args.out / f"t{temp:g}"
        folder.mkdir(exist_ok=True)
        settings = argparse.Namespace(**protocol, workers=args.workers, temperature=temp)
        todo = []
        for b in suite["briefs"]:
            filename = b["id"] + ".json"
            if not (folder / filename).exists():
                if args.reuse_03 and temp == .5:
                    old = read_json(args.reuse_03 / "results" / filename)
                    if old["id"] != b["id"]:
                        raise ValueError("Mismatched reference brief.")
                    write_json_atomic(folder / filename, dict(id=b["id"], family=b["family"],
                                      max_layers=b["max_layers"], result=old["arms"]["anchored-03"]))
                else:
                    todo.append(b)

        def generate(brief):
            recipe = unpack_recipe(suite, brief)
            batch = batch_conditions([recipe] * settings.draws, model.max_candidates, args.device)
            return sample_source(recipe, brief, model, settings, batch,
                                 capacity_policy=lambda h: mixed_capacity(recipe, batch, model.slack_bins, h))

        def save(row):
            write_json_atomic(folder / (row["id"] + ".json"), row)
            print(f"T={temp:g} {row['id']} pass={row['result']['winner']['passed']}", flush=True)

        if todo:
            execute_cases(suite, todo, generate, evaluate_temperature, save, settings)
        rows = [read_json(folder / (b["id"] + ".json")) for b in suite["briefs"]]
        for b, row in zip(suite["briefs"], rows, strict=True):
            if (row["id"] != b["id"] or row["result"]["calls"] > 32
                    or len(row["result"]["raw_layer_counts"]) != 8):
                raise ValueError(f"Invalid result for {b['id']}.")
        result[str(temp)] = {group: metrics([r for r in rows if group == "all" or r["family"] == group])
                             for group in ("all", *FAMILIES)}
        write_json_atomic(args.out / "summary.json", dict(protocol=protocol, temperatures=result))
        print(temp, result[str(temp)]["all"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite-dir", type=Path, default=Path("data/anchored_development_v1"))
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--reuse-03", type=Path, help="Reuse a matching Anchored 03 E1 benchmark for T=0.5.")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--steps", type=int, help="Override the checkpoint sampling steps (legacy default 16).")
    parser.add_argument("--temperatures", nargs="+", type=float, default=[.025, .05, .1, .15, .25, .5])
    torch.set_num_threads(1)
    run(parser.parse_args())
