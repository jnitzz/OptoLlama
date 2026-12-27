#!/usr/bin/env python
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --mem=48G
#SBATCH --time=1-00:00:00
#SBATCH --job-name=stage1-5m
#SBATCH --output=stage1-%x-%j.out
"""One manually launched seed-3 data scaling run. Start from the repository root."""

import argparse
import os
import sys
from pathlib import Path


def main():
    """Verify inputs, then start or resume exactly one requested method."""
    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[var] = "4"
    sys.path.insert(0, str(Path.cwd()))

    from jobscripts.stage1.heldout1000 import ROWS
    from optollama.stage1.train import train
    from scripts.stage1_5m import config, prepare_split, verify_training

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("method", choices=("masked", "uniform"))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="Verify inputs and prepare the split on CPU only")
    mode.add_argument("--resume", action="store_true", help="Continue this method's incomplete 5M run")
    args = parser.parse_args()
    cfg = config(args.method)
    run = Path(cfg["OUTPUT_PATH"])
    print(f"{run}: 5M rows, seed 3, batch 64, 569489 updates", flush=True)
    if args.resume and not (run / "last.pt").is_file():
        parser.error(f"No 5M checkpoint at {run}")
    if not args.check and not args.resume and run.exists():
        parser.error(f"Existing directory {run}. Use --resume only for an interrupted run.")
    verify_training(cfg)
    prepare_split(cfg, ROWS)
    if args.check:
        print("Verified 5M training rows, 256 validation rows and 1000 evaluation targets.")
        return
    train(cfg, resume=args.resume)


if __name__ == "__main__":
    main()
