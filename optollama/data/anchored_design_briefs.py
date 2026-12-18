"""Feasible engineering specifications for the anchored designer, independent of the dev suite."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
from scipy.integrate import trapezoid

from .anchored_design import DZ_NM, DraftLayer, Example, Goal, Layer, Recipe, View, load_nk
from .anchored_design_pilot import pilot_example
from .solar_coating_shards import family_id, family_split


PROFILE = "engineering-v1"
TASKS = ("reconstruction", "partial", "protected", "improvement", "absorption")
COATINGS = ("MgF2", "SiO2", "Al2O3", "HfO2", "TiO2", "AlN", "MgO", "Ta2O5", "ZnS")


def material_grid(directory, points):
    """Freeze tabulated curves at planning time, not separately on each CPU worker."""
    wl = np.linspace(410., 1000., points)
    curves = {}
    for name in (*COATINGS, "ITO", "Si"):
        nk = load_nk(f"{name}.csv", wl, directory)
        curves[name] = np.stack((nk.real, nk.imag), -1).tolist()
    return dict(wavelengths=wl.tolist(), curves=curves)


def task_name(index, split, settings):
    # Shuffle each complete quota block independently of geometry, shard and worker order.
    mix = settings["design"]["quota"]
    block, offset = divmod(index, sum(mix))
    rng = np.random.default_rng([settings["seed"], int(split == "val"), block, 938])
    return TASKS[int(rng.permutation(np.repeat(np.arange(len(mix)), mix))[offset])]


def _layout(rng, kind, budget, split):
    # Select families before generating layer thicknesses or prompts. Use material names,
    # not local pointer indices, to keep a topology and its reversal in one split.
    for _ in range(1024):
        names = tuple(map(str, rng.choice(COATINGS, size=int(rng.integers(3, len(COATINGS) + 1)), replace=False)))
        n = int(rng.integers(0 if kind == "partial" else 1, 6))
        core = [str(rng.choice((*COATINGS, "ITO"))) for _ in range(n)]
        if n and rng.random() < .5:
            core[int(rng.choice([0, n - 1]))] = "glass"
        if kind == "absorption":
            core[int(rng.integers(n))] = "active"
        if kind == "protected" and rng.random() < .7:
            opened = [0, n]
        else:
            opened = sorted(map(int, rng.choice(n + 1, int(rng.integers(1, n + 2)), replace=False)))
        orders = [[] for _ in range(n + 1)]
        for _ in range(int(rng.integers(1, min(10, budget // 4) + 1))):
            gap = orders[int(rng.choice(opened))]
            gap.append(str(rng.choice([x for x in names if not gap or x != gap[-1]])))
        sequence = [x for j, gap in enumerate(orders) for x in (*gap, *core[j:j + 1])]
        family = family_id(sequence)
        if family_split(family) == split:
            return names, core, opened, orders, family
    raise RuntimeError("Could not draw a topology in the requested partition.")


def _recipe(rng, kind, split, grid, budget):
    names, core, opened, orders, family = _layout(rng, kind, budget, split)
    wl = np.asarray(grid["wavelengths"])
    nk = {"air": np.ones_like(wl, dtype=complex)}
    for name in sorted(set(names).union(core)):
        if name == "glass":
            nk[name] = np.full_like(wl, rng.uniform(1.45, 1.59), dtype=complex)
        elif name == "active":
            if rng.random() < .5:
                n, k = np.asarray(grid["curves"]["Si"]).T
                nk[name] = n + 1j * k
            else:
                uv = (500 / wl) ** 2
                nk[name] = rng.uniform(1.7, 3.2) + .05 * uv + 1j * rng.uniform(.03, .4) * uv
        else:
            n, k = np.asarray(grid["curves"][name]).T
            nk[name] = n + 1j * k
    side = str(rng.choice(["front", "rear"]))
    sides = (side, "rear" if side == "front" else "front") if rng.random() < .5 else (side,)
    views = tuple(View(s, float(rng.choice([0, 0, 12, 24, 35, 45])), str(rng.choice(["s", "p", "unpolarized"])))
                  for s in sides)
    draft, fields, anchor_nm = [], [], []
    count = sum(map(len, orders))
    total = int(rng.integers(4 * count, min(budget, 40 * count) + 1))
    widths = iter(4 + rng.multinomial(total - 4 * count, rng.dirichlet(np.full(count, 2.))))
    for j, gap in enumerate(orders):
        field = []
        for material in gap:
            field.extend([names.index(material)] * int(next(widths)))
        fields.append(tuple(field))
        if kind == "improvement" and gap:
            # A different manufacturable draft; leave headroom for additions and removals.
            width = max(4, int(len(field) * rng.uniform(.35, .9)))
            draft.append(DraftLayer(f"draft-{j}", Layer(str(rng.choice(names)), width * DZ_NM)))
        if j == len(core):
            break
        name = core[j]
        nm = float(rng.uniform(300_000, 1_000_000) if name == "glass" else rng.uniform(20, 200))
        layer = Layer(name, nm, "active" if name == "active" else "passive", coherent=name != "glass")
        if kind == "partial" and layer.coherent and rng.random() < .3:
            draft.append(DraftLayer(f"lock-{j}", layer, "bounded", (.9 * nm, 1.1 * nm)))
            nm *= float(rng.uniform(.91, 1.09))
        else:
            draft.append(DraftLayer(f"lock-{j}", layer, "exact"))
        anchor_nm.append(nm)
    closed = tuple(i for i in range(len(orders)) if i not in opened)
    r = Recipe(wl, nk, names, views, tuple(draft), budget_bins=budget, closed_gaps=closed)
    return Example(r, tuple(fields), tuple(anchor_nm), f"{split}-{family}")


def _band(rng, points):
    width = int(rng.integers(max(3, points // 10), points // 2 + 1))
    lo = int(rng.integers(points - width + 1))
    return tuple(float(lo <= i < lo + width) for i in range(points))


def _mean(wl, curve, band):
    return float(np.clip(trapezoid(curve * band, wl) / trapezoid(band, wl), 0., 1.))


def _prompt(example, kind, rng):
    r = example.recipe
    stack = r.assemble(example.fields, example.anchor_nm)
    optics = r.optics(stack)
    wl = r.wavelengths
    band = _band(rng, len(wl))
    channel = int(rng.integers(2))
    y = optics.rat[0, :, (0, 2)[channel]]
    actual = _mean(wl, y, band)
    if kind in ("improvement", "protected", "absorption"):
        # A feasible improvement must exclude the actual input, not just echo a random draft.
        original = tuple((d.id, d.layer) for d in r.draft)
        baseline = r.optics(original)
        old = _mean(wl, baseline.rat[0, :, (0, 2)[channel]], band)
        if abs(actual - old) < .01 or (kind == "absorption" and (actual > old) != (channel == 1)):
            return None
        mode = "min" if actual > old else "max"
        threshold = old + rng.uniform(.4, .9) * (actual - old)
    else:
        mode = "min" if actual >= .5 else "max"
        threshold = actual + (-1 if mode == "min" else 1) * rng.uniform(.002, .025)
    label = ("R", "T")[channel]
    target = tuple(float(np.clip(v, 0., 1.)) if w else None for v, w in zip(y, band, strict=True))
    goals = [Goal(0, label, "target", "spectrum", target),
             Goal(0, label, mode, "band_mean", (float(threshold),), weights=band)]
    guard_band = _band(rng, len(wl))
    view = len(r.views) - 1
    if kind == "absorption":
        ids = tuple(a.id for a in r.anchors if a.layer.role == "active")
        goal = Goal(view, "layer_A", "min", "band_mean", (0.,), ids, guard_band)
        value = _mean(wl, r.goal_curve(goal, stack, optics), guard_band)
        floor = _mean(wl, r.goal_curve(goal, original, baseline), guard_band)
        if value < .01 or value < floor:
            return None
        goals.append(replace(goal, values=(float(floor + (value - floor) * rng.uniform(0., .75)),)))
    else:
        value = _mean(wl, optics.rat[view, :, (2, 0)[channel]], guard_band)
        goals.append(Goal(view, ("T", "R")[channel], "min", "band_mean",
                          (float(value * rng.uniform(.8, .99)),), weights=guard_band))
    prompted = replace(r, goals=tuple(goals))
    _, checked = prompted.score(stack, optics)
    if any(row["violated"] or not np.isfinite(row["error"]) for row in checked):
        raise ValueError("Non-feasible engineering witness.")
    return replace(example, recipe=prompted)


def design_example(index, split, settings, grid):
    kind = task_name(index, split, settings)
    if kind == "reconstruction":
        return pilot_example(index, split, seed=settings["seed"], bins=settings["bins"],
                             points=settings["points"], diverse=True)
    rng = np.random.default_rng([settings["seed"], int(split == "val"), index, 402])
    for _ in range(128):
        budget = int(rng.choice(settings["design"]["budgets_bins"]))
        example = _recipe(rng, kind, split, grid, budget)
        result = _prompt(example, kind, rng)
        if result is not None:
            return result
    raise RuntimeError(f"No feasible {kind} example at {split}:{index}")
