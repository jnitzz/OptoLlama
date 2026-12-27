"""Paired temperature sweep on the frozen 48-brief anchored development suite."""

import argparse
from pathlib import Path
from statistics import median, mean

import torch

from optollama.data.anchored_design import DZ_NM, batch_conditions
from optollama.data.solar_coating_shards import read_json, write_json_atomic
from optollama.evaluation.anchored_development import FAMILIES, score_design, unpack_recipe, valid_gaps
from optollama.model.anchored_depth_field_dfm import sampling_temperatures, temperature_phases
from scripts.anchored_design import build, checkpoint_identity, sampling_steps
from scripts.benchmark_anchored_development import evaluate_arm, execute_cases, read_suite, sample_source
from scripts.benchmark_anchored_forks import mixed_capacity


def evaluate_temperature(suite, brief, source, budget):
    a = evaluate_arm(unpack_recipe(suite, brief), brief, source, budget)
    return dict(id=brief["id"], family=brief["family"], max_layers=brief["max_layers"], result=a)


def evaluate_raw(suite, brief, source, budget):
    """Score exactly the generated MC draws, including thin, over-limit and empty designs."""
    recipe = unpack_recipe(suite, brief)
    if len(source["designs"]) != budget:
        raise ValueError("Raw evaluation requires one TMM call per proposal.")
    draws = []
    for design in source["designs"]:
        result = score_design(recipe, design)
        widths = [nm for gap in design for _, nm in gap]
        result.update(valid=valid_gaps(recipe, design, brief["min_nm"], brief["max_layers"]),
                      single_bins=sum(nm == DZ_NM for nm in widths),
                      too_thin=sum(nm < brief["min_nm"] for nm in widths))
        draws.append(result)
    best = min(range(len(draws)), key=lambda i: draws[i]["rank"])
    feasible = [i for i, d in enumerate(draws) if d["layers"] and d["valid"]]
    best_valid = min(feasible, key=lambda i: draws[i]["rank"], default=None)
    return dict(id=brief["id"], family=brief["family"], max_layers=brief["max_layers"], min_nm=brief["min_nm"],
                result=dict(draws=draws, calls=len(draws), optical_index=best, valid_nonempty_index=best_valid,
                            generation={k: v for k, v in source.items() if k not in ("seconds", "designs")},
                            generation_seconds=source["seconds"]))


def raw_metrics(rows):
    arms = [r["result"] for r in rows]
    draws = [d for a in arms for d in a["draws"]]
    optical = [a["draws"][a["optical_index"]] for a in arms]
    feasible = [a["draws"][a["valid_nonempty_index"]] for a in arms if a["valid_nonempty_index"] is not None]
    return dict(briefs=len(rows), proposals=len(draws), calls=sum(a["calls"] for a in arms),
                nonempty=sum(d["layers"] > 0 for d in draws),
                valid_nonempty=sum(d["layers"] > 0 and d["valid"] for d in draws),
                over_limit=sum(d["layers"] > r["max_layers"] for r in rows for d in r["result"]["draws"]),
                median_raw_layers=median(d["layers"] for d in draws), layers=sum(d["layers"] for d in draws),
                single_bins=sum(d["single_bins"] for d in draws), too_thin=sum(d["too_thin"] for d in draws),
                optical_passes=sum(d["passed"] for d in optical),
                optical_target_mae=mean(d["target_mae"] for d in optical),
                briefs_with_valid_nonempty=len(feasible), valid_nonempty_passes=sum(d["passed"] for d in feasible),
                valid_nonempty_target_mae=mean(d["target_mae"] for d in feasible) if feasible else None)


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


def temperature_cases(args):
    """Keep shared-temperature result keys and cache paths compatible with earlier runs."""
    schedule = getattr(args, "material_temperature_schedule", None)
    void_schedule = getattr(args, "void_temperature_schedule", None)
    if schedule is not None or void_schedule is not None:
        if (args.depth_temperature is None or args.temperatures or args.reuse_03 or
                (args.void_temperature is None) == (void_schedule is None) or
                (args.material_temperature is None) == (schedule is None)):
            raise ValueError("A schedule requires depth and VOID temperatures and a material setting; "
                             "choose one fixed value or schedule per channel, without shared or reused cases.")
        depth, material, void = sampling_temperatures(args.depth_temperature, material_temperature=args.material_temperature,
                                                      void_temperature=args.void_temperature)
        occupancy = (f"v{void:g}" if void_schedule is None else
                     "v-schedule-" + "-".join(f"{t:g}" for t in void_schedule))
        identity = (f"m{material:g}" if schedule is None else
                    "schedule-" + "-".join(f"{t:g}" for t in schedule))
        name = f"d{depth:g}-{occupancy}-{identity}"
        return [(name, name, depth, args.material_temperature, args.void_temperature)]
    if args.depth_temperature is not None or args.material_temperature is not None or args.void_temperature is not None:
        if args.depth_temperature is None or args.material_temperature is None or args.temperatures or args.reuse_03:
            raise ValueError("Supply both split temperatures without --temperatures or --reuse-03.")
        depth, material, void = sampling_temperatures(args.depth_temperature, material_temperature=args.material_temperature,
                                                      void_temperature=args.void_temperature)
        middle = "" if args.void_temperature is None else f"-v{void:g}"
        name = f"d{depth:g}{middle}-m{material:g}"
        return [(name, name, depth, material, void)]
    return [(str(t), f"t{t:g}", *sampling_temperatures(t))
            for t in (args.temperatures or [.025, .05, .1, .15, .25, .5])]


def run(args):
    cases = temperature_cases(args)
    raw = getattr(args, "raw_only", False)
    if raw and args.reuse_03:
        raise ValueError("Refined results cannot be reused for raw evaluation.")
    suite = read_suite(args.suite_dir)
    state, digest = checkpoint_identity(args.checkpoint)
    args.steps = sampling_steps(state["config"], args.steps)
    if len(suite["briefs"]) != 48 or args.steps < 1 or args.workers < 1:
        raise ValueError("Expected 48 frozen briefs and positive steps and workers.")
    protocol = dict(suite_id=suite["id"], checkpoint_sha256=digest, step=state["step"],
                    samples_seen=state["samples_seen"], draws=8, budget=32, steps=args.steps,
                    device=args.device, refiner="coordinate-editable-only-v1",
                    capacity_policy="four-predicted-two-single-gap-30pct-two-joint-35-60pct-v1")
    if raw:
        protocol.update(budget=protocol["draws"], refiner="raw-only-v1")
    if getattr(args, "material_temperature_schedule", None) is not None:
        protocol.update(depth_temperature=args.depth_temperature,
                        material_temperature_schedule=args.material_temperature_schedule,
                        material_temperatures=temperature_phases(args.steps, args.material_temperature_schedule))
    elif args.depth_temperature is not None:
        protocol.update(depth_temperature=args.depth_temperature, material_temperature=args.material_temperature)
    if getattr(args, "void_temperature_schedule", None) is not None:
        protocol.update(void_temperature_schedule=args.void_temperature_schedule,
                        void_temperatures=temperature_phases(args.steps, args.void_temperature_schedule))
    elif args.void_temperature is not None:
        protocol["void_temperature"] = args.void_temperature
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
    for key, name, depth, material, void in cases:
        folder = args.out / name
        folder.mkdir(exist_ok=True)
        settings = argparse.Namespace(**protocol, workers=args.workers, temperature=depth if material is None else material)
        todo = []
        for b in suite["briefs"]:
            filename = b["id"] + ".json"
            if not (folder / filename).exists():
                if args.reuse_03 and material == .5:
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
                                 depth_temperature=depth, material_temperature=material, void_temperature=void,
                                 capacity_policy=lambda h: mixed_capacity(recipe, batch, model.slack_bins, h))

        def save(row):
            write_json_atomic(folder / (row["id"] + ".json"), row)
            a = row["result"]
            if raw:
                i = a["valid_nonempty_index"]
                status = f"optical={a['draws'][a['optical_index']]['passed']} valid_pass={i is not None and a['draws'][i]['passed']}"
            else:
                status = f"pass={a['winner']['passed']}"
            print(f"T={key} {row['id']} {status}", flush=True)

        if todo:
            execute_cases(suite, todo, generate, evaluate_raw if raw else evaluate_temperature, save, settings)
        rows = [read_json(folder / (b["id"] + ".json")) for b in suite["briefs"]]
        for b, row in zip(suite["briefs"], rows, strict=True):
            if (row["id"] != b["id"] or row["result"]["calls"] > settings.budget
                    or len(row["result"]["draws" if raw else "raw_layer_counts"]) != settings.draws):
                raise ValueError(f"Invalid result for {b['id']}.")
        summarize = raw_metrics if raw else metrics
        result[key] = {group: summarize([r for r in rows if group == "all" or r["family"] == group])
                       for group in ("all", *FAMILIES)}
        write_json_atomic(args.out / "summary.json", dict(protocol=protocol, temperatures=result))
        print(key, result[key]["all"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite-dir", type=Path, default=Path("data/anchored_development_v1"))
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--reuse-03", type=Path, help="Reuse a matching Anchored 03 E1 benchmark for T=0.5.")
    parser.add_argument("--raw-only", action="store_true", help="Exact TMM on all MC8 draws, no cleanup or refiner.")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--steps", type=int, help="Override the checkpoint sampling steps (legacy default 16).")
    parser.add_argument("--temperatures", nargs="+", type=float, help="Sweep shared temperatures.")
    parser.add_argument("--depth-temperature", type=float, help="Temperature for initial gap length hints.")
    material = parser.add_mutually_exclusive_group()
    material.add_argument("--material-temperature", type=float, help="Temperature for material identity.")
    material.add_argument("--material-temperature-schedule", type=float, nargs="+",
                          help="Material temperatures in equal phases, from first step to last. Set depth and VOID too.")
    void = parser.add_mutually_exclusive_group()
    void.add_argument("--void-temperature", type=float, help="Fixed occupancy temperature.")
    void.add_argument("--void-temperature-schedule", type=float, nargs="+",
                      help="Occupancy temperatures in equal phases. Set depth and material too.")
    torch.set_num_threads(1)
    run(parser.parse_args())
