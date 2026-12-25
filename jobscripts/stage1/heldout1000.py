#!/usr/bin/env python
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --job-name=heldout1000
#SBATCH --output=stage1-%x-%j.out
"""Evaluate one pilot checkpoint on the audited split, launched from the repo root.

Use python jobscripts/stage1/heldout1000.py --check RUN to check the split on CPU.
Use RUN --steps 4 8 16 64 to complement a completed 32-step evaluation.
The fixed row list requires the original training and validation manifests.
"""

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import sys
import time

for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[var] = "4"
sys.path.insert(0, str(Path.cwd()))

import torch
from omegaconf import OmegaConf

from optollama.stage1 import evaluate as ev

# Pilot used test rows 256..319. Exclude exact training and validation matches
# on any of spectrum, raw stack or raster, and repeated test entries.
START, STOP = 320, 1373
EXCLUDE = {
    322, 329, 338, 375, 409, 410, 414, 420, 452, 471, 511, 516, 528, 564,
    590, 595, 629, 685, 697, 759, 770, 779, 820, 826, 841, 856, 868, 873,
    919, 928, 934, 950, 951, 968, 989, 1004, 1034, 1094, 1107, 1113, 1130,
    1165, 1181, 1194, 1200, 1236, 1237, 1252, 1279, 1311, 1325, 1339, 1367,
}
ROWS = [i for i in range(START, STOP) if i not in EXCLUDE]
MANIFEST = "0e14293448cd5245aa0deb39217ff814cb60c7f18c4448a9b307572b5338ebb5"
SLICE = "24b8d1e138ac971fd094b68d6e69308b261a0b611924fcf19f93c879dd99e829"


def held_out(grid, settings, *, progress=True):
    x, y = grid.subset("TEST", STOP - START, START)
    inputs = grid.manifest["TEST"]
    if len(inputs) != 1 or inputs[0][-1] != SLICE or len(ROWS) != 1000:
        raise ValueError("Unexpected test data or selected row count")
    started = time.monotonic()
    for j, i in enumerate(ROWS, 1):
        yield f"test-{i}", x[i - START].float(), y[i - START], settings["constraints"]
        if progress and (j == 10 or j % 50 == 0):
            print(f"{settings['steps']} steps: {j}/1000 targets in {time.monotonic() - started:.1f} s", flush=True)


def sampling_plan(run, step, settings, counts):
    """Reserve the original output name for the 32-step baseline."""
    plan = []
    for count in counts:
        name = "heldout1000" if count == 32 else f"heldout1000-sampling{count}"
        path = run / f"eval-{name}-step{step}.json"
        plan.append((dict(settings, name=name, steps=count), path))
    return plan


def write_metrics(report, path):
    """Keep the original candidate export and a smaller paired table for transfer."""
    settings = report["settings"]
    fingerprint = hashlib.sha256(json.dumps(
        {k: v for k, v in settings.items() if k not in ("name", "steps")}, sort_keys=True
    ).encode()).hexdigest()
    tmp = path.with_suffix(".csv.tmp")
    with tmp.open("w", encoding="utf-8", newline="") as f:
        for i, t in enumerate(report["targets"]):
            best = t["budgets"][-1]
            winner = t["candidates"][best["best_index"]]
            row = dict(
                method=report["method"], seed=report["seed"], train_step=report["step"],
                sampling_steps=settings["steps"], target=t["name"], eval_seed=t["seed"],
                gpu=report["hardware"]["gpu"], source=report["hardware"]["source"],
                settings_sha256=fingerprint, nk_sha256=report["nk_sha256"],
                forward_calls=t["forward_calls"], generation_s=t["generation_s"],
                scoring_s=t["simulation_scoring_s"], peak_bytes=t["peak_bytes"],
                **{f"mae_{b['n']}": b["mae"] for b in t["budgets"]},
                **{f"pass_{b['n']}": int(b["success"]) for b in t["budgets"]},
                **{k: winner[k] for k in ("layers", "nm", "rmse", "roi_mae")},
                **{f"mae_sigma_{r['sigma_nm']}": r["mae"] for r in winner["robustness"]},
                **{f"failed_{k}": sum(not c["checks"][k] for c in t["candidates"]) for k in winner["checks"]},
                diversity=best["diversity"], duplicate_rate=best["duplicate_rate"],
            )
            if i == 0:
                writer = csv.DictWriter(f, fieldnames=row.keys())
                writer.writeheader()
            writer.writerow(row)
    tmp.replace(path)
    targets = report["targets"]
    n = len(targets)
    print(json.dumps(dict(
        sampling_steps=settings["steps"],
        mean_best_mae=sum(t["budgets"][-1]["mae"] for t in targets) / n,
        success_rate=sum(t["budgets"][-1]["success"] for t in targets) / n,
        generation_s_per_target=sum(t["generation_s"] for t in targets) / n,
        scoring_s_per_target=sum(t["simulation_scoring_s"] for t in targets) / n,
        table=str(path),
    )), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--check", action="store_true", help="Validate data and checkpoint on CPU only")
    parser.add_argument("--steps", type=int, nargs="+", help="Distinct sampling counts, e.g. 4 8 16 64 (default 32)")
    args = parser.parse_args()
    run = args.run
    cfg = json.loads((run / "config.json").read_text())
    meta = json.loads((run / "metadata.json").read_text())
    last = json.loads((run / "history.json").read_text())[-1]
    if hashlib.sha256(json.dumps(meta["manifest"], sort_keys=True).encode()).hexdigest() != MANIFEST:
        raise ValueError("Training or validation manifest differs from the audited pilot")
    if not last["complete"] or last["step"] != cfg["OPTIMIZATION"]["STEPS"] or cfg["NUM_SAMPLES_TEST"] != 256:
        raise ValueError("Expected a completed pilot with the audited validation split")
    settings = OmegaConf.to_container(OmegaConf.load(ev.ROOT / "evaluation.yaml"), resolve=True)
    settings.update(held_out=1000, targets={}, test_rows=ROWS)
    counts = args.steps or [settings["steps"]]
    limit = meta["model_config"]["timesteps"]
    if len(set(counts)) != len(counts) or any(not 2 <= n <= limit for n in counts):
        parser.error(f"Specify distinct sampling step counts between 2 and {limit}")
    plan = sampling_plan(run, last["step"], settings, counts)
    for _, path in plan:
        print(path, flush=True)
        if not args.check and (path.exists() or path.with_suffix(".csv").exists()):
            parser.error(f"Output already exists for {path.name}. Request only missing step counts.")
    torch.set_num_threads(4)
    state = torch.load(run / "last.pt", weights_only=True, map_location="cpu")
    if state["step"] != last["step"] or state["cfg"] != cfg or state["metadata"] != meta:
        raise ValueError("Checkpoint, config, metadata and training history must match")
    del state
    print(f"{run}  step {last['step']}  1000 fresh targets  no application CSVs", flush=True)
    if args.check:
        grid = ev.Grid(cfg)
        if any(meta["manifest"].get(k) != v for k, v in grid.manifest.items()):
            raise ValueError("Token or material mismatch")
        pairs = list(held_out(grid, settings, progress=False))
        for k in (1, 2):
            if len({t[k].numpy().tobytes() for t in pairs}) != 1000:
                raise ValueError("Nonunique spectra or depth fields")
        print("CPU preflight passed. No evaluation was run.")
        return
    original = ev.targets
    try:
        ev.targets = held_out
        for config, path in plan:
            report = ev.evaluate(run, config, device="cuda")
            if [t["name"] for t in report["targets"]] != [f"test-{i}" for i in ROWS]:
                raise ValueError("Unexpected target order")
            write_metrics(report, path.with_suffix(".csv"))
            del report
    finally:
        ev.targets = original


if __name__ == "__main__":
    main()
