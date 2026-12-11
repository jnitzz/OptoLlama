"""Fixed-core optical evaluation and coating-only optimization."""

from __future__ import annotations

import csv
import itertools
from dataclasses import dataclass, replace
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.integrate import trapezoid
from scipy.optimize import minimize

CHANNELS = ("R", "A", "T")


@dataclass(frozen=True)
class Layer:
    material: str
    thickness_nm: float
    role: str = "passive"
    coherent: bool = True

    def __post_init__(self):
        if not np.isfinite(self.thickness_nm) or self.thickness_nm <= 0:
            raise ValueError("Physical layer thickness must be positive and finite.")


@dataclass(frozen=True)
class Coating:
    # Both sides are stored interface-first (core outward).
    front: tuple[Layer, ...] = ()
    rear: tuple[Layer, ...] = ()

    def thicknesses(self) -> np.ndarray:
        return np.array([layer.thickness_nm for layer in self.front + self.rear], dtype=float)

    def with_thicknesses(self, values) -> Coating:
        layers = tuple(replace(layer, thickness_nm=float(value)) for layer, value in
                       zip(self.front + self.rear, values, strict=True))
        return Coating(layers[:len(self.front)], layers[len(self.front):])


@dataclass(frozen=True)
class View:
    side: str = "front"
    angle_deg: float = 0.0
    polarization: str = "unpolarized"
    weight: float = 1.0

    def __post_init__(self):
        if self.side not in ("front", "rear") or self.polarization not in ("s", "p", "unpolarized"):
            raise ValueError("Expected front/rear and s/p/unpolarized.")
        if not 0 <= self.angle_deg < 90 or not np.isfinite(self.weight) or self.weight <= 0:
            raise ValueError("Expected 0 <= angle < 90 degrees and a positive view weight.")


@dataclass(frozen=True)
class FixedCell:
    layers: tuple[Layer, ...]
    media: tuple[str, str] = ("air", "air")
    representation: str = "layer_resolved"

    def __post_init__(self):
        if not self.layers or len(self.media) != 2 or self.representation not in ("layer_resolved", "effective"):
            raise ValueError("Expected a nonempty fixed core, two exterior media, and a valid representation.")
        if self.representation == "effective" and (len(self.layers) != 1 or self.layers[0].role == "active"):
            raise ValueError("An effective cell is one slab and cannot identify active-layer absorption.")

    def assembly(self, coating: Coating) -> tuple[Layer, ...]:
        return coating.front[::-1] + self.layers + coating.rear


@dataclass(frozen=True)
class Limits:
    materials: tuple[str, ...]
    enabled: tuple[bool, bool] = (True, True)
    max_layers: int = 2
    min_nm: float = 20.0
    max_nm: float = 180.0
    max_added_nm: float = 360.0

    def __post_init__(self):
        if not self.materials or len(set(self.materials)) != len(self.materials) or len(self.enabled) != 2:
            raise ValueError("Expected a unique coating bank and two side flags.")
        if (self.max_layers < 1 or not np.isfinite([self.min_nm, self.max_nm, self.max_added_nm]).all()
                or not 0 < self.min_nm <= self.max_nm or self.max_added_nm < self.min_nm):
            raise ValueError("Invalid coating thickness or layer limits.")

    def allows(self, coating: Coating, *, mode: str = "both") -> bool:
        if mode not in ("front", "rear", "both"):
            raise ValueError("Expected front, rear, or both.")
        for side, (name, layers) in enumerate(zip(("front", "rear"), (coating.front, coating.rear), strict=True)):
            if layers and (not self.enabled[side] or (mode != "both" and mode != name)):
                return False
            if len(layers) > self.max_layers or any(
                layer.material not in self.materials or layer.role != "passive" or not layer.coherent
                or not self.min_nm <= layer.thickness_nm <= self.max_nm for layer in layers
            ):
                return False
        return bool(coating.thicknesses().sum() <= self.max_added_nm + 1e-8)


def load_nk(entry, wavelengths: np.ndarray, base: Path) -> np.ndarray:
    """Read an explicit constant pair or wavelength_nm,n,k CSV without extrapolation."""
    if isinstance(entry, str):
        with (base / entry).open(newline="", encoding="utf-8-sig") as file:
            reader = csv.DictReader(file)
            wavelength_key = next((name for name in ("wavelength_nm", "nm", "wavelength", "lambda", "wl")
                                   if name in (reader.fieldnames or ())), None)
            if wavelength_key is None or not {"n", "k"} <= set(reader.fieldnames or ()):
                raise ValueError(f"{entry}: n,k CSV requires wavelength_nm,n,k columns.")
            native = np.array([[float(row[key]) for key in (wavelength_key, "n", "k")] for row in reader])
        if len(native) < 2 or not np.isfinite(native).all() or not (np.diff(native[:, 0]) > 0).all():
            raise ValueError(f"{entry}: n,k CSV requires a finite, strictly increasing wavelength grid.")
        if wavelengths.min() < native[0, 0] or wavelengths.max() > native[-1, 0]:
            raise ValueError(f"{entry}: n,k does not cover the requested wavelength interval.")
        if (native[:, 1] <= 0).any() or (native[:, 2] < 0).any():
            raise ValueError(f"{entry}: expected n > 0 and k >= 0.")
        nk = np.column_stack([np.interp(wavelengths, native[:, 0], native[:, j]) for j in (1, 2)])
    else:
        nk = np.broadcast_to(np.asarray(entry, dtype=float), (len(wavelengths), 2))
    if not np.isfinite(nk).all() or (nk[:, 0] <= 0).any() or (nk[:, 1] < 0).any():
        raise ValueError("Optical constants require finite n > 0 and k >= 0.")
    return nk[:, 0] + 1j * nk[:, 1]


@dataclass(frozen=True)
class OpticalResult:
    rat: np.ndarray  # [views, wavelengths, RAT]
    layer_absorption: np.ndarray  # physical front-to-rear order
    active_absorption: np.ndarray | None


class FixedCoreTMM:
    def __init__(self, cell: FixedCell, wavelengths, nk: dict[str, np.ndarray], views: tuple[View, ...]):
        try:
            import tmm
        except ImportError as exc:
            raise ImportError("Fixed-core optics requires the optional dependency: pip install '.[coatings]'") from exc
        self.tmm = tmm
        self.cell = cell
        self.wavelengths = np.asarray(wavelengths, dtype=float)
        if (self.wavelengths.ndim != 1 or len(self.wavelengths) < 2 or not np.isfinite(self.wavelengths).all()
                or self.wavelengths.min() <= 0 or not (np.diff(self.wavelengths) > 0).all() or not views):
            raise ValueError("Expected an increasing wavelength grid and at least one viewing condition.")
        self.nk = {name: np.array(curve, dtype=complex, copy=True) for name, curve in nk.items()}
        for curve in self.nk.values():
            if curve.shape != self.wavelengths.shape or not np.isfinite(curve).all() or (curve.imag < 0).any() or (curve.real <= 0).any():
                raise ValueError("Each optical curve must match the grid and be passive.")
            curve.setflags(write=False)
        self.views = views
        self.evaluations = 0
        if any(np.any(self.nk[m].imag != 0) for m in cell.media):
            raise ValueError("Exterior half-spaces must be lossless for this power normalization.")

    def evaluate(self, coating: Coating = Coating()) -> OpticalResult:
        self.evaluations += 1
        assembly = self.cell.assembly(coating)
        physical_absorption, spectra = [], []
        for view in self.views:
            reverse = view.side == "rear"
            layers = assembly[::-1] if reverse else assembly
            media = self.cell.media[::-1] if reverse else self.cell.media
            n = np.stack([self.nk[media[0]], *(self.nk[layer.material] for layer in layers), self.nk[media[1]]])
            d = [np.inf, *(layer.thickness_nm for layer in layers), np.inf]
            coherence = ["i", *("c" if layer.coherent else "i" for layer in layers), "i"]
            mixed = "i" in coherence[1:-1]
            angle = np.deg2rad(view.angle_deg)
            pols = ("s", "p") if view.polarization == "unpolarized" else (view.polarization,)
            rat = np.zeros((len(self.wavelengths), 3))
            absorp = np.zeros((len(self.wavelengths), len(layers)))
            for pol in pols:
                for j, wavelength in enumerate(self.wavelengths):
                    if mixed:
                        res = self.tmm.inc_tmm(pol, n[:, j], d, coherence, angle, wavelength)
                        per_layer = self.tmm.inc_absorp_in_each_layer(res)[1:-1]
                    else:
                        res = self.tmm.coh_tmm(pol, n[:, j], d, angle, wavelength)
                        per_layer = self.tmm.absorp_in_each_layer(res)[1:-1]
                    r, t = res["R"], res["T"]
                    per_layer = np.asarray(per_layer)
                    if (not np.isfinite([r, t, *per_layer]).all() or min(r, t, *per_layer) < -1e-7
                            or not np.isclose(r + t + per_layer.sum(), 1, atol=1e-7)):
                        raise FloatingPointError("Invalid optical power balance in fixed-core TMM.")
                    rat[j] += (r, 1 - r - t, t)
                    absorp[j] += per_layer[::-1] if reverse else per_layer
            spectra.append(rat / len(pols))
            physical_absorption.append(absorp / len(pols))
        absorption = np.stack(physical_absorption)
        active = [len(coating.front) + i for i, layer in enumerate(self.cell.layers) if layer.role == "active"]
        return OpticalResult(np.stack(spectra), absorption, absorption[..., active].sum(-1) if active else None)


class Objective:
    def __init__(self, solver: FixedCoreTMM, target: np.ndarray, weights: np.ndarray, *,
                 active_floor: float | None = None, photon_flux: np.ndarray | None = None):
        self.solver = solver
        self.target = np.asarray(target)
        self.weights = np.asarray(weights) * np.array([v.weight for v in solver.views])[:, None, None]
        self.active_floor = active_floor
        self.photon_flux = np.ones_like(solver.wavelengths) if photon_flux is None else np.asarray(photon_flux)
        if (self.target.shape != (len(solver.views), len(solver.wavelengths), 3) or self.weights.shape != self.target.shape
                or not np.isfinite(self.target).all() or not np.isfinite(self.weights).all()
                or (self.weights < 0).any() or not self.weights.sum() > 0):
            raise ValueError("Expected finite RAT targets and nonnegative weights with at least one scored point.")
        if (self.photon_flux.shape != solver.wavelengths.shape or not np.isfinite(self.photon_flux).all()
                or (self.photon_flux < 0).any() or not np.any(self.photon_flux > 0)):
            raise ValueError("Expected positive integrated photon flux on the optical grid.")
        self.baseline = solver.evaluate()
        if active_floor is not None and (not 0 <= active_floor <= 1 or self.baseline.active_absorption is None):
            raise ValueError("An active absorption floor requires identified active layers and a fraction in [0,1].")
        self.bare_active = self.active_metric(self.baseline)

    def active_metric(self, result: OpticalResult):
        if result.active_absorption is None:
            return None
        return trapezoid(result.active_absorption * self.photon_flux, self.solver.wavelengths, axis=-1)

    def score(self, result: OpticalResult) -> tuple[float, bool]:
        score = float(np.sum(self.weights * np.abs(result.rat - self.target)) / self.weights.sum())
        feasible = self.active_floor is None or bool(np.all(
            self.active_metric(result) >= self.active_floor * self.bare_active - 1e-8
        ))
        return score, feasible


def plain_seeds(limits: Limits, mode: str, seed: int):
    """Cover material orders and both side allocations before repeating any family."""
    sides = [()] + [order for n in range(1, limits.max_layers + 1)
                    for order in itertools.product(limits.materials, repeat=n)
                    if all(a != b for a, b in zip(order, order[1:]))]
    sides.sort(key=len)
    left = sides if limits.enabled[0] and mode != "rear" else [()]
    right = sides if limits.enabled[1] and mode != "front" else [()]
    rng = np.random.default_rng(seed)
    joint = mode == "both" and all(limits.enabled)
    pairs = (pair for total in range(2 if joint else 1, 2 * limits.max_layers + 1)
             for a in range(total + 1)
             if not joint or 0 < a < total
             for pair in itertools.product((s for s in left if len(s) == a), (s for s in right if len(s) == total - a)))
    for front, rear in pairs:
        n = len(front) + len(rear)
        if n == 0 or n * limits.min_nm > limits.max_added_nm:
            continue
        upper = min(limits.max_nm, limits.max_added_nm / n)
        for fraction in (0.25, 0.5, 0.8):
            ds = limits.min_nm + (upper - limits.min_nm) * np.clip(fraction + rng.uniform(-0.15, 0.15, n), 0, 1)
            layers = tuple(Layer(m, float(d)) for m, d in zip(front + rear, ds, strict=True))
            yield Coating(layers[:len(front)], layers[len(front):])


def optimize_coatings(objective: Objective, limits: Limits, seeds, *, mode: str, budget: int,
                      max_seconds: float | None = None):
    """Score and refine only coating variables, counting full-assembly TMM calls."""
    if budget < 1:
        raise ValueError("The evaluation budget must be positive.")
    started = perf_counter()
    initial_count = objective.solver.evaluations
    trials = {Coating(): (*objective.score(objective.baseline), objective.baseline)}

    class BudgetExhausted(Exception):
        pass

    def evaluate(coating):
        if coating not in trials:
            if (objective.solver.evaluations - initial_count >= budget
                    or (max_seconds is not None and perf_counter() - started >= max_seconds)):
                raise BudgetExhausted
            result = objective.solver.evaluate(coating)
            trials[coating] = (*objective.score(result), result)
        return trials[coating]

    valid_seeds = []
    for coating in seeds:
        if coating.front or coating.rear:
            if limits.allows(coating, mode=mode) and coating not in trials:
                try:
                    evaluate(coating)
                except BudgetExhausted:
                    break
                valid_seeds.append(coating)
            if len(valid_seeds) >= max(1, budget // 2):
                break

    # Keep the same bounded optimizer for plain and proposal arms.
    for seed in sorted(valid_seeds, key=lambda c: (not trials[c][1], trials[c][0])):
        start = seed.thicknesses()
        def loss(values):
            return evaluate(seed.with_thicknesses(values))[0]

        def absorption_margin(values):
            result = evaluate(seed.with_thicknesses(values))[2]
            return objective.active_metric(result) - objective.active_floor * objective.bare_active

        constraints = [{"type": "ineq", "fun": lambda values: limits.max_added_nm - values.sum()}]
        if objective.active_floor is not None:
            constraints.append({"type": "ineq", "fun": absorption_margin})
        try:
            minimize(loss, start, method="SLSQP", bounds=[(limits.min_nm, limits.max_nm)] * len(start),
                     constraints=constraints, options={"maxiter": 20, "ftol": 1e-7})
        except BudgetExhausted:
            break
    ranked = sorted(
        ((coat, err, fits, result) for coat, (err, fits, result) in trials.items() if limits.allows(coat, mode=mode)),
        key=lambda item: (not item[2], item[1]),
    )
    return ranked, objective.solver.evaluations - initial_count, perf_counter() - started
