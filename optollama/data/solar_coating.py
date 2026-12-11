"""Recipes, labeled coating pairs, and batches for the fixed-core workflow."""

from __future__ import annotations

import csv
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf

from optollama.evaluation.solar_coating import (
    CHANNELS, Coating, FixedCell, FixedCoreTMM, Layer, Limits, Objective, View, load_nk,
)


def layers(values) -> tuple[Layer, ...]:
    return tuple(Layer(**row) for row in values)


def read_coating(data: dict) -> Coating:
    return Coating(layers(data.get("front", ())), layers(data.get("rear", ())))


def lock_core(stack: tuple[Layer, ...], start: int, stop: int, media=("air", "air")) -> tuple[FixedCell, Coating]:
    if not 0 <= start < stop <= len(stack):
        raise ValueError("core_slice is a nonempty half-open interval of physical layers.")
    return FixedCell(stack[start:stop], tuple(media)), Coating(stack[:start][::-1], stack[stop:])


def _read_target(path: Path, wavelengths):
    with path.open(newline="", encoding="utf-8-sig") as file:
        rows = list(csv.DictReader(file))
    wl = np.array([float(row["wavelength_nm"]) for row in rows])
    if len(wl) < 1 or not np.isfinite(wl).all() or not (np.diff(wl) > 0).all():
        raise ValueError(f"{path}: target wavelengths must be finite and increasing.")
    target, weights = np.zeros((len(wavelengths), 3)), np.zeros((len(wavelengths), 3))
    for j, channel in enumerate(CHANNELS):
        values = np.array([float(row[channel]) if row.get(channel) else np.nan for row in rows])
        present = ~np.isnan(values)
        if not present.any():
            continue
        if not ((values[present] >= 0) & (values[present] <= 1)).all():
            raise ValueError(f"{path}: expected fractions in [0,1] for {channel}.")
        # Do not bridge explicit gaps in a partially specified target.
        left = np.searchsorted(wl, wavelengths, side="right") - 1
        right = np.searchsorted(wl, wavelengths, side="left")
        within = (left >= 0) & (right < len(wl))
        within &= present[left.clip(0, len(wl) - 1)] & present[right.clip(0, len(wl) - 1)]
        target[within, j] = np.interp(wavelengths[within], wl, values)[...]
        weights[within, j] = 1
    defined = weights.astype(bool)
    if ((target * defined).sum(-1) > 1 + 1e-6).any() or (
        np.abs(target.sum(-1)[defined.all(-1)] - 1) > 1e-3
    ).any():
        raise ValueError(f"{path}: inconsistent passive R/A/T target.")
    return target, weights


@dataclass
class CoatingCase:
    name: str
    family: str
    split: str
    solver: FixedCoreTMM
    limits: Limits
    examples: tuple[Coating, ...]
    target: np.ndarray | None
    weights: np.ndarray | None
    active_floor: float | None = None
    photon_flux: np.ndarray | None = None
    bare_measurement: tuple[np.ndarray, np.ndarray] | None = None

    def objective(self):
        if self.target is None:
            raise ValueError(f"{self.name}: supply a target for coating optimization.")
        return Objective(self.solver, self.target, self.weights, active_floor=self.active_floor, photon_flux=self.photon_flux)

    def optical_identity(self) -> str:
        core = self.solver.cell
        digest = hashlib.sha256()
        for material, thickness, coherent in (
            [(core.media[0], None, False)] + [(r.material, r.thickness_nm, r.coherent) for r in core.layers]
            + [(core.media[1], None, False)]
        ):
            digest.update(json.dumps([thickness, coherent]).encode())
            digest.update(self.solver.nk[material].tobytes())
        return digest.hexdigest()


def load_cases(path: Path) -> dict[str, CoatingCase]:
    spec = OmegaConf.to_container(OmegaConf.load(path), resolve=True)
    lo, hi, count = spec["grid_nm"]
    if int(count) != count or count < 2:
        raise ValueError("grid_nm is [start, stop, number_of_points].")
    wavelengths = np.linspace(lo, hi, int(count))
    catalog = {name: load_nk(value, wavelengths, path.parent) for name, value in spec["nk"].items()}
    catalog.setdefault("air", np.ones(len(wavelengths), dtype=complex))
    cases = {}
    for cfg in spec["cells"]:
        name = cfg["id"]
        if name in cases:
            raise ValueError(f"Duplicate cell id: {name}")
        media = tuple(cfg.get("media", ["air", "air"]))
        labels = [read_coating(item) for item in cfg.get("examples", ())]
        representation = cfg.get("representation", "layer_resolved")
        if "full_stack" in cfg:
            if representation != "layer_resolved" or "core" in cfg:
                raise ValueError("A full_stack with core_slice represents layer-resolved data only.")
            fixed, label = lock_core(layers(cfg["full_stack"]), *cfg["core_slice"], media)
            labels.append(label)
        else:
            fixed = FixedCell(layers(cfg["core"]), media, representation)
        options = {**spec.get("coating", {}), **cfg.get("coating", {})}
        options["materials"] = tuple(options["materials"])
        if "enabled" in options:
            options["enabled"] = tuple(options["enabled"])
        limits = Limits(**options)
        views = cfg.get("views", spec.get("views", [{}]))
        solver = FixedCoreTMM(fixed, wavelengths, catalog, tuple(View(**{
            key: row[key] for key in ("side", "angle_deg", "polarization", "weight") if key in row
        }) for row in views))
        for material in (*fixed.media, *(r.material for r in fixed.layers), *limits.materials):
            if material not in catalog:
                raise ValueError(f"{name}: no n,k data for {material!r}.")
        flux = None
        if "photon_flux_csv" in cfg:
            with (path.parent / cfg["photon_flux_csv"]).open(newline="", encoding="utf-8-sig") as file:
                flux_data = np.array([[float(r["wavelength_nm"]), float(r["photon_flux"])] for r in csv.DictReader(file)])
            if (len(flux_data) < 2 or not np.isfinite(flux_data).all() or not (np.diff(flux_data[:, 0]) > 0).all()
                    or (flux_data[:, 1] < 0).any() or flux_data[0, 0] > lo or flux_data[-1, 0] < hi):
                raise ValueError("Photon flux needs nonnegative data covering the entire grid.")
            flux = np.interp(wavelengths, *flux_data.T)
        target = weights = None
        if "target_coating" in cfg:
            known = read_coating(cfg["target_coating"])
            if not limits.allows(known):
                raise ValueError("Synthetic target coating violates its manufacturing bounds.")
            target = solver.evaluate(known).rat
            weights = np.ones_like(target)
        elif any("target_csv" in row for row in views):
            targets = [_read_target(path.parent / row["target_csv"], wavelengths) if "target_csv" in row
                       else (np.zeros((len(wavelengths), 3)), np.zeros((len(wavelengths), 3))) for row in views]
            target, weights = (np.stack(item) for item in zip(*targets, strict=True))
        measurement = None
        if any("bare_csv" in row for row in views):
            measurements = [_read_target(path.parent / row["bare_csv"], wavelengths) if "bare_csv" in row
                            else (np.zeros((len(wavelengths), 3)), np.zeros((len(wavelengths), 3))) for row in views]
            measurement = tuple(np.stack(item) for item in zip(*measurements, strict=True))
        cases[name] = CoatingCase(name, cfg.get("family", name), cfg.get("split", "train"), solver, limits, tuple(labels),
                                  target, weights, cfg.get("active_floor"), flux, measurement)
    return cases


def validate_split(cases):
    groups: dict[str, str] = {}
    for case in cases:
        if case.split not in ("train", "val", "test"):
            raise ValueError(f"Unknown split {case.split!r}.")
        for key in ("family:" + case.family, "core:" + case.optical_identity()):
            prior = groups.setdefault(key, case.split)
            if prior != case.split:
                raise ValueError(f"Core family or identical core leaks across splits: {case.name}")


def coating_fields(coating: Coating, bank: tuple[str, ...], bins: int, void: int, dz: float):
    output = np.full((2, bins), void, dtype=np.int64)
    lengths_out = []
    for side, runs in enumerate((coating.front, coating.rear)):
        end = np.rint(np.cumsum([r.thickness_nm for r in runs]) / dz).astype(int)
        start = 0
        for layer, stop in zip(runs, end, strict=True):
            if not start < stop <= bins:
                raise ValueError("Coating collapsed or exceeded the editable raster budget.")
            output[side, start:stop] = bank.index(layer.material)
            start = stop
        lengths_out.append(start)
    return output, np.asarray(lengths_out)


def decode_coating(fields, bank: tuple[str, ...], void: int, dz: float) -> Coating:
    sides = []
    for row in fields:
        runs = []
        for label in row.tolist():
            if label == void:
                break
            if not 0 <= label < len(bank):
                raise ValueError("Generated padding/MASK or unavailable candidate material.")
            name = bank[label]
            if runs and runs[-1].material == name:
                runs[-1] = Layer(name, runs[-1].thickness_nm + dz)
            else:
                runs.append(Layer(name, dz))
        sides.append(tuple(runs))
    return Coating(*sides)


def batch_conditions(items, *, points: int, candidates: int, bins: int, dz: float, device,
                     rng: np.random.Generator | None = None):
    """Pad ordered core and view banks; interpolate variable physical grids to query coordinates."""
    b = len(items)
    views = max(len(case.solver.views) for case, *_ in items)
    core = max(len(case.solver.cell.layers) + 2 for case, *_ in items)
    output = {
        "wavelengths": np.empty((b, points), np.float32), "spectra": np.zeros((b, views, points, 6), np.float32),
        "views": np.zeros((b, views, 6), np.float32), "view_weights": np.zeros((b, views), np.float32),
        "core_nk": np.zeros((b, core, points, 2), np.float32), "core_mask": np.zeros((b, core), bool),
        "core_geometry": np.zeros((b, core, 6), np.float32),
        "candidate_nk": np.zeros((b, candidates, points, 2), np.float32), "candidate_mask": np.zeros((b, candidates), bool),
        "enabled": np.zeros((b, 2), bool), "cap": np.zeros((b, 2), np.int64),
    }
    clean, lengths_out, banks = [], [], []
    for i, (case, target, weights, coating) in enumerate(items):
        solver = case.solver
        bank = tuple(rng.permutation(case.limits.materials).tolist()) if rng is not None else case.limits.materials
        if len(bank) > candidates:
            raise ValueError(f"{case.name}: candidate bank exceeds model capacity ({candidates}).")
        wl = solver.wavelengths
        # Query the specified interval rather than diluting a narrow target with unobserved wavelengths.
        known = np.any(weights > 0, axis=(0, 2))
        if not known.any():
            raise ValueError(f"{case.name}: no specified target coordinates.")
        q = np.linspace(wl[known][0], wl[known][-1], points)
        if rng is not None and known.all() and rng.random() < 0.3:
            # Retain exact coordinates for random continuous or paired windows.
            span = q[-1] - q[0]
            if rng.random() < 0.5:
                start = q[0] + span * rng.uniform(0, 0.5)
                q = np.linspace(start, min(q[-1], start + span * 0.5), points)
            else:
                q = np.r_[np.linspace(q[0], q[0] + span * 0.3, points // 2),
                          np.linspace(q[-1] - span * 0.3, q[-1], points - points // 2)]
        output["wavelengths"][i] = q
        for j, view in enumerate(solver.views):
            angle = np.deg2rad(view.angle_deg)
            output["views"][i, j] = [view.side == "rear", np.sin(angle), 1 - np.cos(angle),
                                     view.polarization == "s", view.polarization == "p", view.polarization == "unpolarized"]
            l = np.clip(np.searchsorted(wl, q, side="right") - 1, 0, len(wl) - 1)
            r = np.clip(np.searchsorted(wl, q, side="left"), 0, len(wl) - 1)
            for channel in range(3):
                mask = (weights[j, l, channel] > 0) & (weights[j, r, channel] > 0)
                output["spectra"][i, j, :, channel] = np.interp(q, wl, target[j, :, channel]) * mask
                output["spectra"][i, j, :, channel + 3] = mask
            output["view_weights"][i, j] = view.weight if output["spectra"][i, j, :, 3:].any() else 0
        if not output["view_weights"][i].any():
            raise ValueError(f"{case.name}: no target information survived the model query grid.")

        def curve(name):
            nk = solver.nk[name]
            return np.stack((np.interp(q, wl, nk.real), np.interp(q, wl, nk.imag)), -1)

        cell = solver.cell
        descriptors = [(cell.media[0], 0, False, False, -1), *(
            (r.material, r.thickness_nm, r.role == "active", r.coherent, 0) for r in cell.layers
        ), (cell.media[1], 0, False, False, 1)]
        for j, (name, thickness, active, coherent, port) in enumerate(descriptors):
            output["core_nk"][i, j] = curve(name)
            output["core_mask"][i, j] = True
            output["core_geometry"][i, j] = [
                np.log1p(thickness) / 10, j / (len(descriptors) - 1), active, coherent, port,
                cell.representation == "effective",
            ]
        output["candidate_nk"][i, :len(bank)] = np.stack([curve(name) for name in bank])
        output["candidate_mask"][i, :len(bank)] = True
        output["enabled"][i] = case.limits.enabled
        output["cap"][i] = min(bins, int(case.limits.max_added_nm / dz))
        if coating is not None:
            field, length = coating_fields(coating, bank, bins, candidates, dz)
            if np.any(length > output["cap"][i]) or np.any(length[~output["enabled"][i]]):
                raise ValueError("Training labels exceed enabled-side capacity.")
            clean.append(field)
            lengths_out.append(length)
        banks.append(bank)
    if clean:
        if len(clean) != b:
            raise ValueError("A batch cannot mix labeled and unlabeled examples.")
        output.update(fields=np.stack(clean), lengths=np.stack(lengths_out))
    return {key: torch.as_tensor(value, device=device) for key, value in output.items()}, banks
