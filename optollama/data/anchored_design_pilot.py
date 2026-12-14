"""Deterministic generic families for the anchored design pilot (no measured cells)."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
from scipy.integrate import trapezoid

from .anchored_design import DZ_NM, DraftLayer, Example, Goal, Layer, Recipe, View
from .solar_coating_shards import family_id, family_split


# Assign families before choosing locks, making drafts, or generating optical queries.
FAMILIES = {
    "train": ((0, 1, 0), (1, 2, 0, 1), (2, 1, 0, 3, 1), (3, 1, 2, 0), (0, 2, 1, 0, 1, 2)),
    "val": ((2, 0, 2), (1, 3, 0, 2), (0, 2, 3, 0, 2, 1)),
    "test": ((1, 0, 1), (3, 2, 0, 1), (1, 0, 3, 2, 1, 0)),
}


def pilot_example(index, split, *, seed, bins, points, diverse=False):
    split_index = ("train", "val", "test").index(split)
    rng = np.random.default_rng(np.random.SeedSequence([seed, split_index, index]))
    choices = FAMILIES[split]
    family = (index // 3) % len(choices)
    anchor_mode = index % 3
    labels = choices[family]
    if diverse:
        # Split canonical topology (including its reverse) before drawing any optical parameters.
        while True:
            count = int(rng.integers(2, 21))
            sequence = [int(rng.integers(12))]
            for _ in range(count - 1):
                draw = int(rng.integers(11))
                sequence.append(draw + (draw >= sequence[-1]))
            family = family_id(sequence)
            if family_split(family) == split:
                labels = sequence
                break
    wl = np.linspace(380, 1000, points)
    candidates = ("low", "high", "lossy", "glass")
    uv = (500 / wl) ** 2
    nk = {name: n * rng.uniform(.98, 1.02) + .015 * uv + 1j * k * (0.25 + .75 * uv)
          for name, n, k in zip(candidates, (1.43, 2.25, 2.04, 1.53), (0, 0, .07, 0), strict=True)}
    if diverse:
        candidates += tuple(f"optical-{i}" for i in range(8))
        for j, name in enumerate(candidates[4:]):
            n = rng.uniform(1.25, 3.3) + rng.uniform(.01, .16) * uv
            edge = rng.uniform(420, 890)
            k = rng.uniform(.01, .22) / (1 + np.exp((wl - edge) / rng.uniform(20, 130))) if j % 3 == 0 else 0.
            nk[name] = n + 1j * k
    nk["air"] = np.ones_like(wl, dtype=complex)
    view2 = View("rear", float(rng.choice([0, 20, 40])), "p")
    views = (View("front", float(rng.choice([0, 15, 35])), "s"), view2) if index % 2 == 0 else (view2,)
    if diverse:
        high = min(bins, (128, 512, 1200, bins)[index % 4])
        total = int(rng.integers(len(labels), high + 1))
        allocation = rng.dirichlet(np.full(len(labels), 2.0))
    else:
        total = min(bins, int(rng.integers(10, max(11, min(76, bins) + 1))))
        allocation = np.full(len(labels), 1 / len(labels))
    lengths = rng.multinomial(total - len(labels), allocation) + 1
    # Separated anchors exercise free interior gaps. Thick glass is never rasterized.
    anchor_positions = set() if anchor_mode == 0 else {len(labels) // 2} if anchor_mode == 1 else {0, len(labels) - 1}
    if diverse and anchor_mode == 2:
        anchor_positions = set(rng.choice(len(labels), size=int(rng.integers(2, min(len(labels), 6) + 1)), replace=False).tolist())
    if index % 5 == 0 and 3 in labels and anchor_positions:
        anchor_positions.add(labels.index(3))
    true_anchor_nm = []
    draft, fields = [], [[]]
    draft_mode = (index // 2) % 4
    available = tuple(rng.permutation(candidates).tolist())  # Candidate IDs are local to each recipe.
    for j, (label, length) in enumerate(zip(labels, lengths, strict=True)):
        name, nm = candidates[label], float(DZ_NM * length)
        if j in anchor_positions:
            mode = "bounded" if (index + j) % 4 == 0 else "exact"
            glass = label == 3 and index % 5 == 0
            native = float(rng.uniform(300_000, 900_000) if glass else nm + rng.uniform(.1, 3.9))
            true_nm = native if mode == "exact" else native * float(rng.uniform(.9, 1.1))
            bounds = None if mode == "exact" else (.85 * native, 1.15 * native)
            draft.append(DraftLayer(f"layer-{j}", Layer(name, native, "absorber" if label == 2 else "passive", not glass), mode, bounds))
            true_anchor_nm.append(true_nm)
            fields.append([])
        else:
            fields[-1].extend([available.index(name)] * int(length))
            if draft_mode == 0:  # no optional draft
                continue
            if draft_mode == 2:
                action = int(rng.integers(4))
                if action == 0:  # deletion
                    continue
                if action == 1:  # insertion
                    draft.append(DraftLayer(f"insert-{j}", Layer(str(rng.choice(candidates)), float(rng.uniform(12, 100)))))
                elif action == 2:  # replacement
                    name = str(rng.choice([v for v in candidates if v != name]))
                else:
                    nm *= float(rng.uniform(.5, 1.5))
            elif draft_mode == 3:
                nm *= float(rng.uniform(.85, 1.2))
            draft.append(DraftLayer(f"draft-{j}", Layer(name, nm)))
    if index % 31 == 0 and not anchor_positions:  # a genuine all-empty no-anchor design
        draft, fields = [], [[]]
    empty = [j for j, field in enumerate(fields) if not field]
    closed = tuple(empty[:1]) if index % 7 == 0 and anchor_positions else ()
    recipe = Recipe(wl, nk, available, views, tuple(draft), (), ("air", "low") if index % 5 == 2 else ("air", "air"),
                    high if diverse else bins, closed)
    stack = recipe.assemble(fields, true_anchor_nm)
    optical = recipe.optics(stack)
    goals = []
    for view in range(len(views)):
        query_mode = (index // 2 + view) % 3
        lo = int(rng.integers(0, points // 3 + 1))
        hi = int(rng.integers(points * 2 // 3, points + 1))
        keep = np.ones(points, bool) if query_mode == 0 else (np.arange(points) >= lo) & (np.arange(points) < hi)
        for ch, name in enumerate(("R", "A", "T")):
            values = np.clip(optical.rat[view, :, ch], 0, 1)
            goals.append(Goal(view, name, "target", "spectrum", tuple(float(v) if k else None for v, k in zip(values, keep, strict=True))))
            if query_mode == 2:  # include a complementary full-grid constraint on the same view
                goals.append(Goal(view, name, "target", "spectrum", tuple(map(float, values)), weight=.5))
    anchors = recipe.anchors
    if anchors and index % 4 != 0:
        ids = tuple(a.id for a in anchors if a.layer.role == "absorber") or (anchors[index % len(anchors)].id,)
        obs = Goal(0, "layer_A", "target", "spectrum", (0.,) * points, ids)
        values = np.clip(recipe.goal_curve(obs, stack, optical), 0, 1)
        mode = ("target", "min", "max")[index % 3]
        if mode == "target":
            goals.append(replace(obs, values=tuple(map(float, values))))
        else:
            weights = ((wl >= 420) & (wl <= 800)).astype(float)
            actual = trapezoid(values * weights, wl) / trapezoid(weights, wl)
            level = np.clip(actual + (-1 if mode == "min" else 1) * rng.uniform(.001, .03), 0, 1)
            goals.append(Goal(0, "layer_A", mode, "band_mean", (float(level),), ids, tuple(weights)))
    recipe = replace(recipe, goals=tuple(goals))
    return Example(recipe, tuple(map(tuple, fields)), tuple(true_anchor_nm), f"{split}-{family}")
