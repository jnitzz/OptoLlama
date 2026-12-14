"""Physical recipes, named optical goals, and tensor batches for anchored design."""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import torch
import yaml
from scipy.integrate import trapezoid

from optollama.evaluation.solar_coating import CHANNELS, FixedCell, FixedCoreTMM, Layer, OpticalResult, View, load_nk

DZ_NM = 5


@dataclass(frozen=True)
class DraftLayer:
    id: str
    layer: Layer
    lock: str = "editable"
    bounds_nm: tuple[float, float] | None = None

    def __post_init__(self):
        if not self.id or self.id.startswith("generated/") or self.lock not in ("editable", "exact", "bounded"):
            raise ValueError("Invalid layer ID or lock mode.")
        if self.lock == "bounded":
            if self.bounds_nm is None or len(self.bounds_nm) != 2:
                raise ValueError("Bounded anchors require explicit [min_nm, max_nm].")
            lo, hi = self.bounds_nm
            if not np.isfinite([lo, hi]).all() or not 0 < lo <= self.layer.thickness_nm <= hi:
                raise ValueError("Anchor bounds must contain its nominal positive thickness.")
        elif self.bounds_nm is not None:
            raise ValueError("Thickness bounds are only allowed for bounded anchors.")


@dataclass(frozen=True)
class Goal:
    view: int
    channel: str
    mode: str
    reduction: str
    values: tuple[float | None, ...]
    layer_ids: tuple[str, ...] = ()
    weights: tuple[float, ...] = ()
    weight: float = 1.0

    def __post_init__(self):
        if self.mode not in ("target", "min", "max") or self.reduction not in ("spectrum", "band_mean"):
            raise ValueError("Expected target/min/max and spectrum/band_mean.")
        if (self.channel not in (*CHANNELS, "layer_A") or bool(self.layer_ids) != (self.channel == "layer_A")
                or len(set(self.layer_ids)) != len(self.layer_ids)):
            raise ValueError("layer_A requires distinct named layer IDs; RAT channels take no layer IDs.")
        if not self.values or any(v is not None and (not np.isfinite(v) or not 0 <= v <= 1) for v in self.values):
            raise ValueError("Goal values must be fractions in [0,1] or null.")
        if not np.isfinite(self.weight) or self.weight <= 0:
            raise ValueError("Goal weight must be positive and finite.")

    def grid(self, size):
        weights = np.asarray(self.weights or (1.0,) * size, dtype=float)
        if weights.shape != (size,) or not np.isfinite(weights).all() or (weights < 0).any():
            raise ValueError("Goal weights must be nonnegative and match the wavelength grid.")
        if self.reduction == "band_mean":
            if len(self.values) != 1 or self.values[0] is None or (weights > 0).sum() < 2:
                raise ValueError("band_mean requires a scalar and two or more weighted wavelengths.")
            return np.full(size, self.values[0]), weights
        if len(self.values) != size:
            raise ValueError("Spectrum values must match the wavelength grid.")
        keep = np.array([v is not None for v in self.values])
        weights = weights * keep
        if not weights.any():
            raise ValueError("A goal must constrain at least one wavelength.")
        return np.array([0 if v is None else v for v in self.values]), weights


@dataclass(frozen=True)
class Recipe:
    wavelengths: np.ndarray
    nk: dict[str, np.ndarray]
    candidates: tuple[str, ...]
    views: tuple[View, ...]
    draft: tuple[DraftLayer, ...] = ()
    goals: tuple[Goal, ...] = ()
    media: tuple[str, str] = ("air", "air")
    budget_bins: int = 384
    closed_gaps: tuple[int, ...] = ()

    def __post_init__(self):
        if (self.wavelengths.ndim != 1 or self.wavelengths.size < 2 or not np.isfinite(self.wavelengths).all()
                or self.wavelengths[0] <= 0 or not (np.diff(self.wavelengths) > 0).all() or not self.views):
            raise ValueError("Expected an increasing wavelength grid and at least one optical view.")
        for curve in self.nk.values():
            if (curve.shape != self.wavelengths.shape or not np.isfinite(curve).all()
                    or (curve.real <= 0).any() or (curve.imag < 0).any()):
                raise ValueError("Material curves must be finite, passive, and match the wavelength grid.")
        names = {layer.id for layer in self.draft}
        if len(names) != len(self.draft):
            raise ValueError("Draft IDs must be unique.")
        if (not self.candidates or len(set(self.candidates)) != len(self.candidates) or len(self.media) != 2
                or not set((*self.candidates, *self.media, *(d.layer.material for d in self.draft))) <= self.nk.keys()):
            raise ValueError("Expected distinct editable materials and known draft and ambient materials.")
        if any(self.nk[m].imag.any() for m in self.media):
            raise ValueError("Exterior media must be lossless.")
        if not isinstance(self.budget_bins, int) or self.budget_bins < 0:
            raise ValueError("Editable budget must be a nonnegative integer number of bins.")
        if len(set(self.closed_gaps)) != len(self.closed_gaps) or any(
            not isinstance(g, int) or not 0 <= g <= len(self.anchors) for g in self.closed_gaps
        ):
            raise ValueError("Closed gaps must be distinct front-to-rear gap indices.")
        for goal in self.goals:
            if not 0 <= goal.view < len(self.views) or not set(goal.layer_ids) <= {d.id for d in self.anchors}:
                raise ValueError("Named layer absorption goals must bind to protected anchor IDs.")
            goal.grid(len(self.wavelengths))

    @property
    def anchors(self):
        return tuple(layer for layer in self.draft if layer.lock != "editable")

    def assemble(self, fields, anchor_nm):
        """Return the physical stack in native front-to-rear order. VOID is -1."""
        anchors = self.anchors
        if len(fields) != len(anchors) + 1 or len(anchor_nm) != len(anchors):
            raise ValueError("Wrong number of gaps or anchor thicknesses.")
        stack, occupied = [], 0
        for i, field in enumerate(fields):
            v = np.asarray(field, dtype=np.int64)
            if v.ndim != 1 or (v < -1).any() or (v >= len(self.candidates)).any():
                raise ValueError("Invalid editable field.")
            stop = int(np.flatnonzero(v == -1)[0]) if (v == -1).any() else len(v)
            if (v[stop:] != -1).any() or (i in self.closed_gaps and stop):
                raise ValueError("Fields must have a single trailing VOID region, and closed gaps stay empty.")
            occupied += stop
            cuts = [0, *(np.flatnonzero(v[1:stop] != v[:max(0, stop - 1)]) + 1), stop] if stop else [0]
            for j, (lo, hi) in enumerate(zip(cuts[:-1], cuts[1:], strict=True)):
                stack.append((f"generated/{i}/{j}", Layer(self.candidates[int(v[lo])], int(DZ_NM * (hi - lo)))))
            if i < len(anchors):
                anchor = anchors[i]
                nm = float(anchor_nm[i])
                lo, hi = anchor.bounds_nm or (anchor.layer.thickness_nm,) * 2
                if not lo <= nm <= hi:
                    raise ValueError(f"Thickness of anchor {anchor.id} is outside its permitted interval.")
                stack.append((anchor.id, anchor.layer if anchor.lock == "exact" else replace(anchor.layer, thickness_nm=nm)))
        if occupied > self.budget_bins:
            raise ValueError("Editable thickness exceeds the global budget.")
        return tuple(stack)

    def optics(self, stack):
        layers = tuple(layer for _, layer in stack)
        if layers:
            return FixedCoreTMM(FixedCell(layers, self.media), self.wavelengths, self.nk, self.views).evaluate()
        # A design may contain no layer at all; use the two semi-infinite media directly.
        from tmm import coh_tmm

        rat = []
        for view in self.views:
            left, right = self.media if view.side == "front" else self.media[::-1]
            pols = ("s", "p") if view.polarization == "unpolarized" else (view.polarization,)
            vals = []
            for wl, n1, n2 in zip(self.wavelengths, self.nk[left], self.nk[right], strict=True):
                out = [coh_tmm(pol, [n1, n2], [np.inf, np.inf], np.deg2rad(view.angle_deg), wl) for pol in pols]
                vals.append([np.mean([r["R"] for r in out]), 0.0, np.mean([r["T"] for r in out])])
            rat.append(vals)
        return OpticalResult(np.array(rat), np.zeros((len(self.views), len(self.wavelengths), 0)), None)

    def goal_curve(self, goal, stack, optics):
        if goal.channel in CHANNELS:
            return optics.rat[goal.view, :, CHANNELS.index(goal.channel)]
        indices = {name: i for i, (name, _) in enumerate(stack)}
        return optics.layer_absorption[goal.view][:, [indices[name] for name in goal.layer_ids]].sum(-1)

    def score(self, stack, optics):
        rows = []
        for goal in self.goals:
            y = self.goal_curve(goal, stack, optics)
            target, w = goal.grid(len(self.wavelengths))
            if goal.reduction == "band_mean":
                y, target, w = (np.array([trapezoid(y * w, self.wavelengths) / trapezoid(w, self.wavelengths)]),
                                target[:1], np.ones(1))
            residual = {"target": lambda x: abs(x), "min": lambda x: np.maximum(-x, 0),
                        "max": lambda x: np.maximum(x, 0)}[goal.mode](y - target)
            error = float(np.average(residual, weights=w))
            violated = goal.mode != "target" and bool((residual[w > 0] > 1e-6).any())
            rows.append({"channel": goal.channel, "view": goal.view, "mode": goal.mode, "layer_ids": goal.layer_ids,
                         "error": error, "violated": violated, "value": float(y[0]) if goal.reduction == "band_mean" else None})
        weights = [g.weight * self.views[g.view].weight for g in self.goals]
        return float(np.average([r["error"] for r in rows], weights=weights)), rows


def load_recipe(path: Path) -> Recipe:
    with path.open(encoding="utf-8") as file:
        conf = yaml.safe_load(file)
    wl = np.asarray(conf["wavelengths_nm"], dtype=float)
    nk = {name: load_nk(value, wl, path.parent) for name, value in conf["materials"].items()}
    draft = tuple(DraftLayer(d["id"], Layer(d["material"], d["thickness_nm"], d.get("role", "passive"), d.get("coherent", True)),
                             d.get("lock", "editable"), tuple(d["bounds_nm"]) if "bounds_nm" in d else None)
                  for d in conf.get("draft", ()))
    goals = []
    for row in conf.get("goals", ()):
        reduction, values = row.get("reduction", "spectrum"), row["values"]
        if isinstance(values, (int, float)):
            values = [values] if reduction == "band_mean" else [values] * len(wl)
        weights = np.asarray(row.get("weights", [1.0] * len(wl)), dtype=float)
        if "window_nm" in row:
            lo, hi = row["window_nm"]
            weights = weights * ((wl >= lo) & (wl <= hi))
        goals.append(Goal(row.get("view", 0), row["channel"], row.get("mode", "target"), reduction, tuple(values),
                          tuple(row.get("layer_ids", ())), tuple(weights), row.get("weight", 1.0)))
    budget = float(conf["editable_budget_nm"])
    if not np.isfinite(budget) or budget < 0 or budget % DZ_NM:
        raise ValueError("editable_budget_nm must be a nonnegative multiple of 5 nm.")
    return Recipe(wl, nk, tuple(conf["candidates"]), tuple(View(**v) for v in conf.get("views", [{}])), draft,
                  tuple(goals), tuple(conf.get("media", ["air", "air"])), int(budget / DZ_NM), tuple(conf.get("closed_gaps", ())))


@dataclass(frozen=True)
class Example:
    recipe: Recipe
    fields: tuple[tuple[int, ...], ...]
    anchor_nm: tuple[float, ...]
    family: str


def batch_conditions(recipes, max_candidates, device="cpu", examples=None, *, pack_reference=False):
    """Batch recipes on equal-size (not necessarily equal-valued) wavelength grids."""
    b, w = len(recipes), len(recipes[0].wavelengths)
    l = max(1, max(len(r.draft) for r in recipes))
    g = max(len(r.anchors) + 1 for r in recipes)
    q = max(len(r.goals) for r in recipes)
    m = max(len(r.nk) for r in recipes)
    if not q or any(len(r.wavelengths) != w or not r.goals or len(r.candidates) > max_candidates for r in recipes):
        raise ValueError("Expected nonempty goals, equal-size query grids, and model-supported candidate counts.")
    data = dict(wavelengths=np.zeros((b, w), "f"), nk=np.zeros((b, m, w, 2), "f"), material_valid=np.zeros((b, m), bool),
                candidate_indices=np.zeros((b, max_candidates), "int64"), candidate_valid=np.zeros((b, max_candidates), bool),
                media=np.zeros((b, 2), "int64"), layer_indices=np.zeros((b, l), "int64"), layer_info=np.zeros((b, l, 6), "f"),
                layer_valid=np.zeros((b, l), bool), gap_valid=np.zeros((b, g), bool), gap_open=np.zeros((b, g), bool),
                goal_valid=np.zeros((b, q), bool), goal_members=np.zeros((b, q, l), bool),
                goal_info=np.zeros((b, q, 15), "f"), query=np.zeros((b, q, 2, w), "f"), budget=np.zeros(b, "int64"))
    if examples is not None:
        data.update(lengths=np.zeros((b, g), "int64"), anchor_fraction=np.zeros((b, l), "f"))
        if pack_reference:
            run_counts = [sum(i == 0 or f[i - 1] != v for i, v in enumerate(f)) for e in examples for f in e.fields]
            data["reference_runs"] = np.zeros((b, g, max(1, max(run_counts)), 2), "int16")
        else:
            d = max(1, max(len(f) for e in examples for f in e.fields))
            data["fields"] = np.full((b, g, d), max_candidates, "int64")
    for i, r in enumerate(recipes):
        mat = {name: j for j, name in enumerate(r.nk)}
        curves = np.stack(list(r.nk.values()))
        data["wavelengths"][i], data["nk"][i, :len(mat)] = r.wavelengths, np.stack((curves.real, curves.imag), -1)
        data["material_valid"][i, :len(mat)] = True
        data["candidate_indices"][i, :len(r.candidates)] = [mat[n] for n in r.candidates]
        data["candidate_valid"][i, :len(r.candidates)] = True
        data["media"][i] = [mat[n] for n in r.media]
        data["budget"][i] = r.budget_bins
        data["gap_valid"][i, :len(r.anchors) + 1] = True
        data["gap_open"][i] = data["gap_valid"][i]
        data["gap_open"][i, list(r.closed_gaps)] = False
        gap = 0
        for j, layer in enumerate(r.draft):
            obj, nm = layer.layer, layer.layer.thickness_nm
            lo, hi = layer.bounds_nm or (nm, nm)
            info = [nm, lo, hi, obj.coherent, ("editable", "exact", "bounded").index(layer.lock), gap]
            data["layer_indices"][i, j], data["layer_valid"][i, j] = mat[obj.material], True
            data["layer_info"][i, j] = info
            if layer.lock != "editable":
                if examples is not None and hi > lo:
                    data["anchor_fraction"][i, j] = (examples[i].anchor_nm[gap] - lo) / (hi - lo)
                gap += 1
        for j, goal in enumerate(r.goals):
            v = r.views[goal.view]
            values, weights = goal.grid(w)
            data["goal_valid"][i, j] = True
            data["goal_members"][i, j, :len(r.draft)] = [x.id in goal.layer_ids for x in r.draft]
            data["query"][i, j] = np.stack((values * (weights > 0), weights))
            data["goal_info"][i, j] = [*np.eye(4)[(*CHANNELS, "layer_A").index(goal.channel)],
                *np.eye(3)[("target", "min", "max").index(goal.mode)], goal.reduction == "band_mean", v.side == "rear",
                np.sin(np.deg2rad(v.angle_deg)), *np.eye(3)[("s", "p", "unpolarized").index(v.polarization)],
                np.log1p(goal.weight), np.log1p(v.weight)]
        if examples is not None:
            e = examples[i]
            r.assemble(e.fields, e.anchor_nm)
            for j, field in enumerate(e.fields):
                if any(x < 0 for x in field):
                    raise ValueError("Reference fields must contain only occupied material labels.")
                data["lengths"][i, j] = len(field)
                if pack_reference:
                    cuts = [k for k, v in enumerate(field) if k == 0 or field[k - 1] != v] + [len(field)]
                    for run, (lo, hi) in enumerate(zip(cuts[:-1], cuts[1:], strict=True)):
                        data["reference_runs"][i, j, run] = field[lo], hi - lo
                else:
                    data["fields"][i, j, :len(field)] = field
    return {name: torch.as_tensor(value, device=device) for name, value in data.items()}
