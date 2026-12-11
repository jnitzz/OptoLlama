"""Compact coherent fixed-core labels and on-demand model batches."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import torch

DZ = 5.0
BINS = 60
PAD = 255
SPLITS = ("train", "val", "test")
FORMAT = "fixed-core-shards-v1"


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def write_json_atomic(path, value):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def family_id(names):
    sequence = tuple(name for i, name in enumerate(names) if i == 0 or name != names[i - 1])
    signature = min(sequence, sequence[::-1])
    return int(fingerprint(signature)[:15], 16)


def family_split(family):
    value = family % 100
    return SPLITS[0 if value < 90 else 1 if value < 95 else 2]


def coherent_rat(material, thickness, wl, nk):
    """Batched normal-incidence coherent Fresnel recursion, air on both sides.

    material and thickness are [batch,layers], with PAD allowed only at zero
    thickness. Propagation uses decaying waves rather than growing transfer terms.
    Returns [batch,front/rear,wavelength,RAT] without rounding the core.
    """
    material = np.asarray(material)
    thickness = np.asarray(thickness, dtype=np.float64)
    if material.ndim != 2 or material.shape != thickness.shape or not np.isfinite(thickness).all():
        raise ValueError("Invalid batched layer shapes or nonfinite thickness.")
    if np.any((material != PAD) & ((material < 0) | (material >= len(nk)))) or np.any(
        np.where(material == PAD, thickness != 0, thickness <= 0)
    ):
        raise ValueError("Invalid material ID, thickness or padding.")
    # PAD is a zero-thickness air layer. The Fresnel recursion cancels its two interfaces.
    n = np.concatenate((nk, np.ones((1, len(wl)), dtype=np.complex128)))
    air = len(nk)
    labels = np.where(material == PAD, air, material)
    outputs = []
    for ids, d in ((labels, thickness), (labels[:, ::-1], thickness[:, ::-1])):
        right = n[air]
        phase = 1.0
        reflect, transmit = 0.0, 1.0
        for i in range(ids.shape[1] - 1, -2, -1):
            left = n[ids[:, i]] if i >= 0 else n[air]
            interface = (left - right) / (left + right)
            round_trip = reflect * phase**2
            denom = 1 + interface * round_trip
            transmit = (1 + interface) * phase * transmit / denom
            reflect = (interface + round_trip) / denom
            if i >= 0:
                phase = np.exp(2j * np.pi * left * d[:, i, None] / wl)
            right = left
        r, t = np.abs(reflect)**2, np.abs(transmit)**2
        rat = np.stack((r, 1 - r - t, t), axis=-1)
        if not np.isfinite(rat).all() or rat.min() < -1e-7 or rat.max() > 1 + 1e-7:
            raise FloatingPointError("Invalid power in coherent label simulation.")
        outputs.append(rat.clip(0, 1))
    return np.stack(outputs, axis=1)


def coating_label(ids, thickness, names, rng, bare_fraction=0.05):
    """Keep a native core; use native legal outer films or bounded synthetic ones."""
    n = len(ids)
    if n == 0:
        return None
    mode = 0 if rng.random() < bare_fraction else int(rng.integers(1, 4))
    allowed = (bool(mode & 1), bool(mode & 2))
    valid = []
    for front in (range(1, 4) if allowed[0] else (0,)):
        for rear in (range(1, 4) if allowed[1] else (0,)):
            stop = n - rear
            if front >= stop:
                continue
            outer = thickness[:front] + thickness[stop:]
            sides = (ids[:front], ids[stop:])
            if (all(20 <= d <= 180 and d % DZ == 0 for d in outer) and sum(outer) <= BINS * DZ
                    and all(a != b for side in sides for a, b in zip(side, side[1:]))):
                valid.append((front, stop))
    if valid:
        start, stop = valid[int(rng.integers(len(valid)))]
        coating = (list(zip(ids[:start][::-1], thickness[:start][::-1], strict=True)),
                   list(zip(ids[stop:], thickness[stop:], strict=True)))
        kind = 0 if mode == 0 else 1
    else:
        start = int(rng.integers(min(3, n)))
        stop = n - int(rng.integers(min(3, n - start)))
        counts = [int(rng.integers(1, 4)) if on else 0 for on in allowed]
        budget, pending = BINS, sum(counts)
        coating = ([], [])
        for count, side in zip(counts, coating, strict=True):
            for _ in range(count):
                pending -= 1
                bank = [i for i in range(len(names)) if not side or i != side[-1][0]]
                mat = int(rng.choice(bank))
                bins = int(rng.integers(4, min(36, budget - pending * 4) + 1))
                budget -= bins
                side.append((mat, bins * DZ))
        kind = 2
    core = list(zip(ids[start:stop], thickness[start:stop], strict=True))
    field = np.full((2, BINS), PAD, dtype=np.uint8)
    for row, side in zip(field, coating, strict=True):
        offset = 0
        for mat, d in side:
            end = offset + int(round(d / DZ))
            row[offset:end] = mat
            offset = end
    return core, coating, field, family_id([names[x] for x, _ in core]), kind, mode


def plan_arrays(plan):
    wl = np.asarray(plan["wavelength_nm"], dtype=np.float64)
    curves = np.asarray(plan["nk"], dtype=np.float64)
    return wl, curves[..., 0] + 1j * curves[..., 1]


def batch_conditions(rows, wl, nk, *, points, candidates, device, rng=None):
    """Build the same solar DFM inputs without creating per-row recipes or solvers."""
    core = rows["core_material"].numpy()
    sizes = (core != PAD).sum(-1)
    b, k = len(core), len(nk)
    col = np.arange(int(sizes.max()) + 2)
    idx = np.arange(b)[:, None]
    ports = col[None, :] == sizes[:, None] + 1
    valid = col[None, :] < sizes[:, None] + 2
    d = np.zeros((b, len(col)), dtype=np.float32)
    d[:, 1:-1] = rows["core_nm"].numpy()[:, :len(col) - 2]
    ids = np.full(d.shape, k, dtype=np.int64)
    ids[:, 1:-1] = np.where(core[:, :len(col) - 2] == PAD, k, core[:, :len(col) - 2])
    geometry = np.zeros((*d.shape, 6), dtype=np.float32)
    geometry[..., 0] = np.log1p(d) / 10
    geometry[..., 1] = col / (sizes[:, None] + 1)
    geometry[..., 3] = d > 0
    geometry[:, 0, 4] = -1
    geometry[..., 4] += ports

    q = np.tile(np.linspace(wl[0], wl[-1], points), (b, 1))
    if rng is not None:
        span = wl[-1] - wl[0]
        for row in q:
            if rng.random() < 0.3:
                if rng.random() < 0.5:
                    start = wl[0] + span * rng.uniform(0, 0.5)
                    row[:] = np.linspace(start, start + span * 0.5, points)
                else:
                    row[:] = np.r_[np.linspace(wl[0], wl[0] + span * 0.3, points // 2),
                                   np.linspace(wl[-1] - span * 0.3, wl[-1], points - points // 2)]
    hi = np.searchsorted(wl, q).clip(1, len(wl) - 1)
    lo = hi - 1
    frac = ((q - wl[lo]) / (wl[hi] - wl[lo]))[:, None, :, None]

    def interpolate(x):
        a = x[idx[:, :, None], np.arange(x.shape[1])[None, :, None], lo[:, None]]
        z = x[idx[:, :, None], np.arange(x.shape[1])[None, :, None], hi[:, None]]
        return (a + frac * (z - a)).astype(np.float32)

    rat = interpolate(rows["rat"].numpy().astype(np.float32))
    curves = np.r_[np.stack((nk.real, nk.imag), -1), np.stack((np.ones_like(wl), np.zeros_like(wl)), -1)[None]]
    curves = interpolate(np.broadcast_to(curves, (b, *curves.shape)))
    order = np.stack([rng.permutation(k) if rng is not None else np.arange(k) for _ in range(b)])
    bank = np.zeros((b, candidates, points, 2), dtype=np.float32)
    bank[:, :k] = curves[idx, order]
    fields = rows["fields"].numpy()
    remap = np.concatenate((np.argsort(order), np.full((b, 1), candidates)), axis=1)
    data = {
        "wavelengths": q.astype(np.float32), "spectra": np.concatenate((rat, np.ones_like(rat)), -1),
        "views": np.broadcast_to(np.array([[0, 0, 0, 0, 0, 1], [1, 0, 0, 0, 0, 1]], dtype=np.float32),
                                 (b, 2, 6)).copy(),
        "view_weights": np.ones((b, 2), dtype=np.float32), "core_nk": curves[idx, ids], "core_mask": valid,
        "core_geometry": geometry, "candidate_nk": bank,
        "candidate_mask": np.tile(np.arange(candidates) < k, (b, 1)), "enabled": np.ones((b, 2), dtype=bool),
        "cap": np.full((b, 2), BINS, dtype=np.int64), "lengths": (fields != PAD).sum(-1),
        "fields": remap[idx[:, :, None], np.where(fields == PAD, k, fields)],
    }
    return {key: torch.as_tensor(value, device=device) for key, value in data.items()}
