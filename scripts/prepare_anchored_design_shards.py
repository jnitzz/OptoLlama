#!/usr/bin/env python
"""Plan, build, and finalize independent CPU shards for Anchored Depth-Field DFM."""

import argparse
from pathlib import Path

import torch
import yaml

from optollama.data.anchored_design_shards import build_task, finalize, make_plan


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    plan = sub.add_parser("plan")
    plan.add_argument("--config", type=Path, default=Path("configs/anchored_depth_field_full_01.yaml"))
    plan.add_argument("--train-rows", type=int, default=1_000_000)
    plan.add_argument("--val-rows", type=int, default=10_240)
    plan.add_argument("--rows-per-task", type=int, default=2_500)
    plan.add_argument("--materials-dir", type=Path, help="Tabulated material CSVs for the engineering profile.")
    task = sub.add_parser("task")
    task.add_argument("--task", type=int, required=True)
    task.add_argument("--workers", type=int, default=1)
    done = sub.add_parser("finalize")
    for subparser in (plan, task, done):
        subparser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.action == "plan":
        conf = yaml.safe_load(args.config.read_text(encoding="utf-8"))
        spec = make_plan(args.out, conf, args.train_rows, args.val_rows, args.rows_per_task, materials_dir=args.materials_dir)
        print(f"Planned {len(spec['tasks'])} tasks; submit --array=0-{len(spec['tasks']) - 1}", flush=True)
    elif args.action == "task":
        path = build_task(args.out, args.task, args.workers)
        print(f"Ready: {path} ({path.stat().st_size:,} bytes)", flush=True)
    else:
        manifest = finalize(args.out)
        if "task_counts" in manifest:
            print(f"Design task counts: {manifest['task_counts']}", flush=True)
        print(f"Finalized {manifest['rows']} in {len(manifest['parts'])} parts: {args.out / 'manifest.json'}", flush=True)


if __name__ == "__main__":
    main()
