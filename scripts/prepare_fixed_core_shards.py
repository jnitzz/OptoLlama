#!/usr/bin/env python
"""Plan, build, and validate a restartable CPU array for fixed-core labels."""

from __future__ import annotations

import argparse
import math
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import save_file

from optollama.data import init_tokens
from optollama.data.open_layer import parse_layer_stack
from optollama.data.solar_coating_shards import (
    BINS, FORMAT, PAD, SPLITS, coating_label, coherent_rat, family_split, fingerprint, plan_arrays, read_json,
    write_json_atomic,
)
from optollama.evaluation.solar_coating import FixedCell, FixedCoreTMM, Layer, View, load_nk

STATE = None


def make_plan(args):
    files, groups = [], []
    if not args.groups or not 1 <= args.files_per_task or args.rows_per_file < 0 or not 2 <= args.points:
        raise ValueError("Invalid plan settings.")
    for group in args.groups:
        paths = sorted(group.glob("*.safetensors"))
        if not paths:
            raise FileNotFoundError(f"No input shards under {group}")
        ids = []
        for path in paths:
            path = path.resolve()
            with safe_open(path, framework="pt", device="cpu") as src:
                rows, width = src.get_slice("thin_films").get_shape()
            if rows <= 0 or args.rows_per_file > rows:
                raise ValueError(f"Requested too many rows or empty input: {path}")
            ids.append(len(files))
            files.append({"path": str(path), "rows": rows, "width": width, "size": path.stat().st_size,
                          "mtime_ns": path.stat().st_mtime_ns})
        groups.extend(ids[i:i + args.files_per_task] for i in range(0, len(ids), args.files_per_task))
    if len({f["path"] for f in files}) != len(files):
        raise ValueError("Do not list an input file twice.")
    wl = np.linspace(400, 870, args.points)
    materials = sorted(args.materials_dir.glob("*.csv"))
    if not 2 <= len(materials) <= 24:
        raise ValueError("Expected 2-24 shard-library materials.")
    nk = np.stack([load_nk(str(f.resolve()), wl, f.parent) for f in materials])
    _, _, tokens, _, _, _, eos, pad, mask = init_tokens(str(args.tokens))
    plan = {"format": FORMAT, "files": files, "tasks": groups, "rows_per_file": args.rows_per_file,
            "input_rows": sum(args.rows_per_file or f["rows"] for f in files), "core_width": max(f["width"] for f in files),
            "seed": args.seed, "wavelength_nm": wl.tolist(), "materials": [p.stem for p in materials],
            "nk": np.stack((nk.real, nk.imag), -1).tolist(), "tokens": tokens, "special": [eos, pad, mask],
            "optics": "air/air, all coherent, normal incidence, unpolarized, front and rear, no jitter, regenerated",
            "excluded_cases": ["st-mapbi3-10nm-screen"]}
    plan["id"] = fingerprint(plan)
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / "plan.json"
    if path.exists():
        if read_json(path)["id"] != plan["id"]:
            raise ValueError(f"Existing plan differs: {path}. Use a fresh output directory.")
    else:
        write_json_atomic(path, plan)
    print(f"Planned {plan['input_rows']:,} input rows in {len(groups)} tasks from {len(files)} files: {path}")


def setup_worker(plan):
    global STATE
    torch.set_num_threads(1)
    STATE = (plan, *plan_arrays(plan), {int(k): v for k, v in plan["tokens"].items()},
             {name: i for i, name in enumerate(plan["materials"])})


def process_chunk(job):
    file_id, rows, audit = job
    plan, wl, nk, tokens, indices = STATE
    eos, pad, mask = plan["special"]
    samples = []
    counts = Counter()
    with safe_open(plan["files"][file_id]["path"], framework="pt", device="cpu") as src:
        stacks = src.get_slice("thin_films")
        contiguous = len(rows) == rows[-1] - rows[0] + 1
        data = stacks[int(rows[0]):int(rows[-1]) + 1] if contiguous else None
        for j, row in enumerate(rows):
            stack = data[j] if contiguous else stacks[int(row):int(row) + 1]
            ids, ds = parse_layer_stack(stack, tokens, indices, eos_idx=eos, pad_idx=pad, msk_idx=mask,
                                        merge_adjacent=True)
            rng = np.random.default_rng([plan["seed"], file_id, int(row), 1])
            sample = coating_label(ids, ds, plan["materials"], rng)
            if sample is None:
                counts["rejected_empty_source"] += 1
                continue
            samples.append((int(row), *sample))
    if not samples:
        return {}, counts, None
    n = len(samples)
    cm = np.full((n, plan["core_width"]), PAD, dtype=np.uint8)
    cd = np.zeros_like(cm, dtype=np.float32)
    assembly = [front[::-1] + core + rear for _, core, (front, rear), *_ in samples]
    max_layers = max(map(len, assembly))
    am = np.full((n, max_layers), PAD, dtype=np.uint8)
    ad = np.zeros_like(am, dtype=np.float64)
    for i, ((_, core, *_), full) in enumerate(zip(samples, assembly, strict=True)):
        cm[i, :len(core)], cd[i, :len(core)] = zip(*core, strict=True)
        am[i, :len(full)], ad[i, :len(full)] = zip(*full, strict=True)
    rat = coherent_rat(am, ad, wl, nk)
    error = None
    if audit:
        names = plan["materials"]
        catalog = {**dict(zip(names, nk, strict=True)), "air": np.ones_like(wl, dtype=complex)}
        i = len(assembly) - 1
        fixed = FixedCell(tuple(Layer(names[k], d) for k, d in assembly[i]))
        ref = FixedCoreTMM(fixed, wl, catalog, (View("front", polarization="s"), View("rear", polarization="s")))
        expected = ref.evaluate().rat
        error = float(np.max(np.abs(expected - rat[i])))
        np.testing.assert_allclose(rat[i], expected, atol=2e-6, rtol=0)
    result = {}
    family = np.array([s[4] for s in samples], dtype=np.int64)
    data = {"core_material": cm, "core_nm": cd, "fields": np.stack([s[3] for s in samples]),
            "rat": rat.astype(np.float16), "family": family,
            "source_file": np.full(n, file_id, dtype=np.int32), "source_row": np.array([s[0] for s in samples], np.int32),
            "kind": np.array([s[5] for s in samples], np.uint8), "mode": np.array([s[6] for s in samples], np.uint8)}
    for i, sample in enumerate(samples):
        counts[("bare", "native", "synthetic")[sample[5]]] += 1
        counts[("mode_bare", "mode_front", "mode_rear", "mode_both")[sample[6]]] += 1
    for split in SPLITS:
        keep = np.fromiter((family_split(x) == split for x in family), bool, count=n)
        if keep.any():
            result[split] = {k: torch.from_numpy(v[keep]) for k, v in data.items()}
    return result, counts, error


def validate_part(out, plan, task):
    path = out / f"part-{task:05d}.json"
    row = read_json(path)
    expected = sum(plan["rows_per_file"] or plan["files"][i]["rows"] for i in plan["tasks"][task])
    if row["plan_id"] != plan["id"] or row["input_rows"] != expected:
        raise ValueError(f"Incompatible part: {path}")
    counts = row["counts"]
    accepted = sum(counts.get(k, 0) for k in ("bare", "native", "synthetic"))
    if accepted + counts.get("rejected_empty_source", 0) != expected or sum(x["rows"] for x in row["parts"]) != accepted:
        raise ValueError(f"Incorrect accounting in {path}")
    for entry in row["parts"]:
        with safe_open(out / entry["path"], framework="pt", device="cpu") as handle:
            axes = {"core_material": (plan["core_width"],), "core_nm": (plan["core_width"],), "fields": (2, BINS),
                    "rat": (2, len(plan["wavelength_nm"]), 3), "family": (), "source_file": (), "source_row": (),
                    "kind": (), "mode": ()}
            if (handle.metadata() != {"plan_id": plan["id"], "split": entry["split"]} or set(handle.keys()) != set(axes)
                    or any(tuple(handle.get_slice(k).get_shape()) != (entry["rows"], *shape) for k, shape in axes.items())):
                raise ValueError(f"Incompatible shard: {entry['path']}")
    return row


def build_task(args):
    plan = read_json(args.out / "plan.json")
    if not 0 <= args.task < len(plan["tasks"]) or args.workers < 1 or args.chunk_size < 1:
        raise ValueError("Invalid task, worker count or chunk size.")
    marker = args.out / f"part-{args.task:05d}.json"
    if marker.is_file():
        validate_part(args.out, plan, args.task)
        print(f"Task {args.task}: already complete")
        return
    jobs = []
    for file_id in plan["tasks"][args.task]:
        info = plan["files"][file_id]
        stat = Path(info["path"]).stat()
        if (stat.st_size, stat.st_mtime_ns) != (info["size"], info["mtime_ns"]):
            raise ValueError(f"Input changed since planning: {info['path']}")
        if plan["rows_per_file"]:
            rng = np.random.default_rng([plan["seed"], file_id, 0])
            rows = np.sort(rng.choice(info["rows"], plan["rows_per_file"], replace=False))
        else:
            rows = np.arange(info["rows"])
        jobs.extend((file_id, rows[i:i + args.chunk_size], i == 0) for i in range(0, len(rows), args.chunk_size))
    start = perf_counter()
    counts, sections, errors = Counter(), {s: [] for s in SPLITS}, []

    def consume(results):
        for i, (values, chunk_counts, error) in enumerate(results, 1):
            counts.update(chunk_counts)
            if error is not None:
                errors.append(error)
            for split, data in values.items():
                sections[split].append(data)
            if i % 20 == 0 or i == len(jobs):
                print(f"Task {args.task}: {i}/{len(jobs)} chunks simulated", flush=True)

    if args.workers == 1:
        setup_worker(plan)
        consume(map(process_chunk, jobs))
    else:
        with ProcessPoolExecutor(max_workers=args.workers, initializer=setup_worker, initargs=(plan,)) as pool:
            consume(pool.map(process_chunk, jobs))
    parts = []
    for split, chunks in sections.items():
        if chunks:
            path = args.out / f"part-{args.task:05d}.{split}.safetensors"
            temp = path.with_suffix(".tmp")
            arrays = {key: torch.cat([chunk[key] for chunk in chunks]) for key in chunks[0]}
            save_file(arrays, temp, metadata={"plan_id": plan["id"], "split": split})
            temp.replace(path)
            parts.append({"path": path.name, "split": split, "rows": len(arrays["rat"])})
    report = {"plan_id": plan["id"], "input_rows": sum(len(job[1]) for job in jobs),
              "counts": dict(counts), "parts": parts, "reference_checks": len(errors),
              "reference_max_abs": max(errors, default=None), "seconds": perf_counter() - start}
    write_json_atomic(marker, report)
    validate_part(args.out, plan, args.task)
    print(f"Task {args.task}: {report}", flush=True)


def finalize(args):
    plan = read_json(args.out / "plan.json")
    missing = [i for i in range(len(plan["tasks"])) if not (args.out / f"part-{i:05d}.json").is_file()]
    if missing:
        raise ValueError(f"CPU array is incomplete. Missing task IDs: {missing}")
    entries = [validate_part(args.out, plan, i) for i in range(len(plan["tasks"]))]
    parts = {s: [p for e in entries for p in e["parts"] if p["split"] == s] for s in SPLITS}
    counts = Counter()
    for entry in entries:
        counts.update(entry["counts"])
    totals = {s: sum(p["rows"] for p in parts[s]) for s in SPLITS}
    if not all(totals.values()):
        raise ValueError(f"At least one split is empty: {totals}. Increase the number of input rows.")
    manifest = {"format": FORMAT, "plan_id": plan["id"], "input_rows": plan["input_rows"], "rows": totals,
                "counts": dict(counts), "parts": parts, "reference_checks": sum(e["reference_checks"] for e in entries),
                "reference_max_abs": max((e["reference_max_abs"] for e in entries if e["reference_max_abs"] is not None),
                                         default=None), "task_seconds_sum": math.fsum(e["seconds"] for e in entries)}
    manifest["id"] = fingerprint(manifest)
    write_json_atomic(args.out / "manifest.json", manifest)
    print(f"Finalized {totals}; label counts: {dict(counts)}; reference checks: {manifest['reference_checks']}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    plan, task, finish = (sub.add_parser(a) for a in ("plan", "task", "finalize"))
    for p in (plan, task, finish):
        p.add_argument("--out", type=Path, required=True)
    plan.add_argument("--groups", type=Path, nargs="+", required=True)
    plan.add_argument("--tokens", type=Path, required=True)
    plan.add_argument("--materials-dir", type=Path, required=True)
    plan.add_argument("--rows-per-file", type=int, default=500, help="0 scans all rows")
    plan.add_argument("--files-per-task", type=int, default=10)
    plan.add_argument("--points", type=int, default=65)
    plan.add_argument("--seed", type=int, default=4)
    task.add_argument("--task", type=int, required=True)
    task.add_argument("--workers", type=int, default=1)
    task.add_argument("--chunk-size", type=int, default=256)
    args = parser.parse_args()
    {"plan": make_plan, "task": build_task, "finalize": finalize}[args.action](args)


if __name__ == "__main__":
    main()
