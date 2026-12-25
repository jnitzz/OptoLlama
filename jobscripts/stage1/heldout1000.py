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
"""One manual SLURM evaluation of an OptoLlama pilot checkpoint, launched from the repo root.

Use python jobscripts/stage1/heldout1000.py --check RUN to check the split on CPU.
The fixed row list is specific to the six pilot24h-b64 runs. The digests below
bind it to their training and validation manifests and the exact test slice.
"""

import argparse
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


def held_out(grid, settings):
    x, y = grid.subset("TEST", STOP - START, START)
    inputs = grid.manifest["TEST"]
    if len(inputs) != 1 or inputs[0][-1] != SLICE or len(ROWS) != 1000:
        raise ValueError("Unexpected test data or selected row count")
    started = time.monotonic()
    for j, i in enumerate(ROWS, 1):
        yield f"test-{i}", x[i - START].float(), y[i - START], settings["constraints"]
        if j == 10 or j % 50 == 0:
            print(f"{j}/1000 targets completed in {time.monotonic() - started:.1f} s", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--check", action="store_true", help="Validate data and checkpoint on CPU only")
    args = parser.parse_args()
    run = args.run
    cfg = json.loads((run / "config.json").read_text())
    meta = json.loads((run / "metadata.json").read_text())
    last = json.loads((run / "history.json").read_text())[-1]
    if hashlib.sha256(json.dumps(meta["manifest"], sort_keys=True).encode()).hexdigest() != MANIFEST:
        raise ValueError("Training or validation manifest differs from the audited pilot")
    if not last["complete"] or last["step"] != 569489 or cfg["NUM_SAMPLES_TEST"] != 256:
        raise ValueError("Expected the completed 569489-step pilot")
    torch.set_num_threads(4)
    state = torch.load(run / "last.pt", weights_only=True, map_location="cpu")
    if state["step"] != last["step"] or state["cfg"] != cfg or state["metadata"] != meta:
        raise ValueError("Checkpoint, config, metadata and training history must match")
    del state
    settings = OmegaConf.to_container(OmegaConf.load(ev.ROOT / "evaluation.yaml"), resolve=True)
    settings.update(name="heldout1000", held_out=1000, targets={}, test_rows=ROWS)
    print(f"{run}  step {last['step']}  1000 fresh targets  no application CSVs", flush=True)
    if args.check:
        grid = ev.Grid(cfg)
        if any(meta["manifest"].get(k) != v for k, v in grid.manifest.items()):
            raise ValueError("Token or material mismatch")
        pairs = list(held_out(grid, settings))
        for k in (1, 2):
            if len({t[k].numpy().tobytes() for t in pairs}) != 1000:
                raise ValueError("Nonunique spectra or depth fields")
        print("CPU preflight passed. No evaluation was run.")
        return
    ev.targets = held_out
    report = ev.evaluate(run, settings, device="cuda")
    if [t["name"] for t in report["targets"]] != [f"test-{i}" for i in ROWS]:
        raise ValueError("Unexpected target order")


if __name__ == "__main__":
    main()
