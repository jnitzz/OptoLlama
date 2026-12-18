"""Array-friendly, precomputed exact-TMM training data for anchored design."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from itertools import accumulate
from math import ceil

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

from .anchored_design import batch_conditions
from .anchored_design_briefs import PROFILE, TASKS, design_example, material_grid, task_name
from .anchored_design_pilot import pilot_example
from .solar_coating_shards import fingerprint, read_json, write_json_atomic

FORMAT = "anchored-design-shards-v1"


def generation_settings(conf):
    p = conf["pilot"]
    settings = dict(seed=p["seed"], bins=conf["model"]["depth_bins"], points=p["wavelength_points"],
                    diverse=p.get("diverse", False), max_candidates=conf["model"]["max_candidates"])
    if "design_data" in conf:
        design = conf["design_data"]
        if design["profile"] != PROFILE or not settings["diverse"]:
            raise ValueError("Unsupported anchored design distribution.")
        quota = [design["quota"][k] for k in TASKS]
        budgets = design["budgets_bins"]
        if (set(design["quota"]) != set(TASKS) or any(type(q) is not int or q < 0 for q in quota)
                or not 1 <= sum(quota) <= 1000 or not budgets
                or any(type(b) is not int or not 4 <= b <= settings["bins"] for b in budgets)):
            raise ValueError("Invalid design task quota or editable budgets.")
        settings["design"] = dict(profile=PROFILE, quota=quota, budgets_bins=budgets)
    return settings


def make_plan(root, conf, train_rows, val_rows, rows_per_task, *, materials_dir=None):
    settings = generation_settings(conf)
    if min(train_rows, val_rows, rows_per_task) < 1:
        raise ValueError("Row counts and rows per task must be positive.")
    if settings["diverse"] and (settings["bins"] < 20 or settings["max_candidates"] < 12):
        raise ValueError("Diverse examples require at least 20 bins and 12 candidate slots.")
    if not 8 <= settings["points"] or not 8 <= settings["bins"] <= 2000:
        raise ValueError("Unsupported query or depth grid for anchored data preparation.")
    tasks = []
    for split, count in (("train", train_rows), ("val", val_rows)):
        for start in range(0, count, rows_per_task):
            tasks.append(dict(id=len(tasks), split=split, start=start, rows=min(rows_per_task, count - start)))
    body = dict(format=FORMAT, settings=settings, tasks=tasks)
    if "design" in settings:
        if materials_dir is None:
            raise ValueError("Engineering data requires --materials-dir pointing to the material CSV directory.")
        body["material_grid"] = material_grid(materials_dir, settings["points"])
    plan = dict(body, id=fingerprint(body))
    root.mkdir(parents=True, exist_ok=True)
    path = root / "plan.json"
    if path.exists():
        if load_plan(root) != plan:
            raise ValueError("Directory has a different data plan; choose a fresh directory.")
    else:
        write_json_atomic(path, plan)
    return plan


def load_plan(root):
    plan = read_json(root / "plan.json")
    if plan["format"] != FORMAT or plan["id"] != fingerprint({k: v for k, v in plan.items() if k != "id"}):
        raise ValueError("Unrecognized or changed anchored data plan.")
    return plan


def _example(params):
    index, split, settings, grid = params
    if "design" in settings:
        return design_example(index, split, settings, grid)
    return pilot_example(index, split, **{k: settings[k] for k in ("seed", "bins", "points", "diverse")})


def _part(root, task):
    return root / f"part-{task['id']:05d}.safetensors"


def _metadata(plan, task):
    return {"plan_id": plan["id"], **{k: str(v) for k, v in task.items()}}


def build_task(root, index, workers):
    plan = load_plan(root)
    if not 0 <= index < len(plan["tasks"]) or workers < 1:
        raise ValueError("Invalid array index or worker count.")
    task = plan["tasks"][index]
    path = _part(root, task)
    if path.exists():
        _validate_part(root, plan, task)
        return path
    if (root / "manifest.json").exists():
        raise ValueError("Finalized anchored dataset is read-only.")
    settings = plan["settings"]
    indices = range(task["start"], task["start"] + task["rows"])
    rows = ((i, task["split"], settings, plan.get("material_grid")) for i in indices)
    if workers == 1:
        examples = list(map(_example, rows))
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            examples = list(pool.map(_example, rows, chunksize=8))
    tensors = batch_conditions([e.recipe for e in examples], settings["max_candidates"], examples=examples, pack_reference=True)
    if "design" in settings:
        tensors["design_task"] = torch.tensor([TASKS.index(task_name(i, task["split"], settings)) for i in indices])
        tensors["family_id"] = torch.tensor([int(e.family.split("-")[1]) for e in examples], dtype=torch.long)
    tensors = {k: (v.to(torch.int16) if v.dtype == torch.int64 and k != "family_id" else v).contiguous()
               for k, v in tensors.items()}
    tmp = path.with_suffix(".tmp")
    save_file(tensors, tmp, metadata=_metadata(plan, task))
    tmp.replace(path)
    return path


def _validate_part(root, plan, task):
    path = _part(root, task)
    if not path.is_file():
        raise FileNotFoundError(f"Missing array output {path}; rerun task {task['id']}.")
    part = dict(task, filename=path.name, bytes=path.stat().st_size)
    with safe_open(path, framework="pt", device="cpu") as file:
        if file.metadata() != _metadata(plan, task) or any(
            file.get_slice(key).get_shape()[0] != task["rows"] for key in file.keys()
        ):
            raise ValueError(f"Shard does not match the plan: {path}.")
        if not {"reference_runs", "lengths", "query"} <= set(file.keys()):
            raise ValueError(f"Shard is missing anchored data: {path}.")
        if "design" in plan["settings"]:
            labels = file.get_tensor("design_task").long()
            families = file.get_tensor("family_id") % 100
            permitted = families < 90 if task["split"] == "train" else (families >= 90) & (families < 95)
            if not permitted.all() or not ((labels >= 0) & (labels < len(TASKS))).all():
                raise ValueError(f"Invalid design task or family partition: {path}.")
            part["counts"] = dict(zip(TASKS, labels.bincount(minlength=len(TASKS)).tolist(), strict=True))
    return part


def finalize(root):
    plan = load_plan(root)
    parts = [_validate_part(root, plan, task) for task in plan["tasks"]]
    body = dict(format=FORMAT, plan_id=plan["id"], settings=plan["settings"], parts=parts,
                rows={split: sum(p["rows"] for p in parts if p["split"] == split) for split in ("train", "val")})
    if "design" in plan["settings"]:
        body["task_counts"] = {
            split: {k: sum(p["counts"][k] for p in parts if p["split"] == split) for k in TASKS}
            for split in ("train", "val")
        }
    manifest = dict(body, id=fingerprint(body))
    write_json_atomic(root / "manifest.json", manifest)
    return manifest


def restore_batch(data, indices, max_candidates, device):
    b = {k: v[indices] for k, v in data.items() if k != "family_id"}
    g = int(b["gap_valid"].sum(1).max())
    l = max(1, int(b["layer_valid"].sum(1).max()))
    q = int(b["goal_valid"].sum(1).max())
    for key in ("gap_valid", "gap_open", "lengths", "reference_runs"):
        b[key] = b[key][:, :g]
    for key in ("layer_indices", "layer_info", "layer_valid", "anchor_fraction"):
        b[key] = b[key][:, :l]
    for key in ("query", "goal_info", "goal_valid", "goal_members"):
        b[key] = b[key][:, :q]
    b["goal_members"] = b["goal_members"][:, :, :l]
    runs = b.pop("reference_runs").numpy()
    fields = np.full((len(indices), g, max(1, int(b["lengths"].max()))), max_candidates, dtype=np.int64)
    for row in range(len(indices)):
        for gap in range(g):
            field = np.repeat(runs[row, gap, :, 0], runs[row, gap, :, 1])
            fields[row, gap, :field.size] = field
    b["fields"] = torch.from_numpy(fields)
    return {k: (v.long() if v.dtype == torch.int16 else v).to(device) for k, v in b.items()}


class ShardedDesignData:
    """One memory-mapped shard at a time; replayable epoch and batch order."""

    def __init__(self, root, conf, batch_size, device):
        self.root, self.batch_size, self.device = root, batch_size, device
        self.manifest = read_json(root / "manifest.json")
        self.id = self.manifest["id"]
        self.seed = conf["pilot"]["seed"]
        settings = generation_settings(conf)
        self.max_candidates = settings["max_candidates"]
        if (self.manifest["format"] != FORMAT or self.manifest["settings"] != settings
                or self.id != fingerprint({k: v for k, v in self.manifest.items() if k != "id"})):
            raise ValueError("Finalized data and training geometry do not match.")
        for part in self.manifest["parts"]:
            if (root / part["filename"]).stat().st_size != part["bytes"]:
                raise ValueError(f"Unexpected shard size: {part['filename']}.")

    def parts(self, split):
        return [p for p in self.manifest["parts"] if p["split"] == split]

    def num_batches(self, split):
        return sum(ceil(p["rows"] / self.batch_size) for p in self.parts(split))

    def batches(self, split, epoch, start=0):
        parts = self.parts(split)
        if split == "train":
            rng = np.random.default_rng(np.random.SeedSequence([self.seed, epoch]))
            parts = [parts[i] for i in rng.permutation(len(parts))]
        ends = accumulate(ceil(p["rows"] / self.batch_size) for p in parts)
        for part, end in zip(parts, ends, strict=True):
            if end <= start:
                continue
            data = load_file(self.root / part["filename"], device="cpu")
            order = np.arange(part["rows"])
            if split == "train":
                rng = np.random.default_rng(np.random.SeedSequence([self.seed, epoch, part["id"]]))
                order = rng.permutation(order)
            base = end - ceil(part["rows"] / self.batch_size)
            for offset in range(max(0, start - base) * self.batch_size, len(order), self.batch_size):
                indices = order[offset:offset + self.batch_size]
                yield restore_batch(data, indices, self.max_candidates, self.device), len(indices)
