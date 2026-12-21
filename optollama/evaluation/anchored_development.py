"""Frozen anchored coating briefs and a shared, budgeted thickness refiner."""

from __future__ import annotations

from dataclasses import asdict, replace
from time import perf_counter

import numpy as np
from scipy.integrate import trapezoid

from optollama.data.anchored_design import DZ_NM, DraftLayer, Goal, Recipe, load_nk
from optollama.evaluation.solar_coating import Layer, View

FORMAT = "anchored-development-v1"
FAMILIES = ("semitransparent-absorber", "protected-filter")
ARMS = ("physics", "anchored", "oracle_depth")
NONZERO = "nonzero_depth"


def open_gaps(recipe):
    return tuple(i for i in range(len(recipe.anchors) + 1) if i not in recipe.closed_gaps)


def empty_gaps(recipe):
    return tuple(() for _ in range(len(recipe.anchors) + 1))


def mixed_depth_hints(recipe, predicted):
    """Use four stored predicted hints and four allocations based only on budget and open gaps."""
    gaps = open_gaps(recipe)
    width = len(recipe.anchors) + 1
    budget = recipe.budget_bins
    if len(predicted) != 8 or any(len(row) != width for row in predicted) or len(gaps) != 2 or budget < 6:
        raise ValueError("Mixed MC8 expects eight recorded hints and two usable gaps.")
    first, last = gaps
    singles = max(1, (30 * budget + 50) // 100)
    joint_small = max(2, (35 * budget + 50) // 100)
    joint_large = max(2, (60 * budget + 50) // 100)
    forced = []
    for front, rear in ((singles, 0), (0, singles), (joint_small // 2, (joint_small + 1) // 2),
                        (joint_large // 2, (joint_large + 1) // 2)):
        row = [0] * width
        row[first], row[last] = front, rear
        forced.append(tuple(row))
    return tuple(tuple(row) for row in predicted[:4]) + tuple(forced)


def physical_stack(recipe, gaps):
    """Interleave editable runs with the original immutable Layer objects."""
    anchors = recipe.anchors
    layers = []
    for i, gap in enumerate(gaps):
        layers.extend((f"generated/{i}/{j}", Layer(name, nm)) for j, (name, nm) in enumerate(gap))
        if i < len(anchors):
            layers.append((anchors[i].id, anchors[i].layer))
    return tuple(layers)


def from_field(recipe, fields):
    gaps = [list(g) for g in empty_gaps(recipe)]
    for name, layer in recipe.assemble(fields, [a.layer.thickness_nm for a in recipe.anchors]):
        if name.startswith("generated/"):
            gaps[int(name.split("/")[1])].append((layer.material, float(layer.thickness_nm)))
    return tuple(map(tuple, gaps))


def _band_mean(curve, wl, weights):
    return float(trapezoid(curve * weights, wl) / trapezoid(weights, wl))


def _book(recipe, centre, seed, *, count):
    """Quarter-wave starts in both directions, followed by stratified material/width draws."""
    rng = np.random.default_rng(seed)
    gaps = open_gaps(recipe)
    names = sorted(recipe.candidates, key=lambda n: np.interp(centre, recipe.wavelengths, recipe.nk[n].real))
    low, high, mid = names[0], names[-1], names[len(names) // 2]
    templates = (
        ((low,), ()), ((), (low,)), ((low,), (low,)), ((low, high), ()),
        ((), (high, low)), ((low, high), (low, high)), ((mid, high), (low,)),
        ((high, low), (mid, low)),
    )
    for k in range(count):
        if k < len(templates):
            orders = templates[k]
            factors = (1., 1.)
        else:
            ns = rng.integers(0, 4, size=2)
            if not ns.any():
                ns[k % 2] = 1
            orders = tuple(tuple(rng.choice(names, size=n)) for n in ns)
            factors = tuple(rng.uniform(.36, 1.65, size=2))
        design = [list(x) for x in empty_gaps(recipe)]
        for g, order, scale in zip(gaps, orders, factors, strict=True):
            for name in order:
                n = np.interp(centre, recipe.wavelengths, recipe.nk[name].real)
                nm = float(max(20, DZ_NM * round((centre / (4 * n) * scale) / DZ_NM)))
                design[g].append((str(name), nm))
        yield tuple(map(tuple, design))


def valid_gaps(recipe, design, min_nm, max_layers):
    if len(design) != len(recipe.anchors) + 1:
        return False
    return (not any(design[i] for i in recipe.closed_gaps)
            and sum(map(len, design)) <= max_layers
            and sum(nm for gap in design for _, nm in gap) <= DZ_NM * recipe.budget_bins + 1e-8
            and all(name in recipe.candidates and np.isfinite(nm) and nm >= min_nm - 1e-8
                    for gap in design for name, nm in gap))


def _case_recipe(family, device, variant, wl, bank):
    coating = ("MgF2", "SiO2", "Al2O3", "HfO2", "TiO2")
    if family == FAMILIES[0]:
        anchors = (Layer("glass", 600_000 + 35_000 * device, coherent=False),
                   Layer("ITO", 60 + 12 * device), Layer("perovskite_lit", 35 + 10 * device, role="active"),
                   Layer("ITO", 50 + 10 * (device % 4)))
        names = ("substrate", "front-contact", "absorber", "rear-contact")
        allowed = (0, len(anchors))
        budget, limit = 450, 5
    elif family == FAMILIES[1]:
        anchors = (Layer("glass", 500_000 + 47_000 * device, coherent=False),
                   Layer("Al2O3", 83 + 11 * device), Layer("TiO2", 45 + 7 * (device % 5)))
        names = ("substrate", "protected-spacer", "protected-film")
        allowed = (0 if device % 2 == 0 else 1, len(anchors))
        budget, limit = 800, 6
    else:
        raise ValueError(f"Unknown family {family}.")
    views = (View("front", (0, 16, 29)[(device + variant) % 3], ("s", "p")[(device + variant) % 2]),
             View("rear", (0, 13, 33)[(2 * device + variant) % 3], ("p", "s")[(device + 2 * variant) % 2]))
    layers = tuple(DraftLayer(name, layer, "exact") for name, layer in zip(names, anchors, strict=True))
    nk = {name: bank[name] for name in sorted(set(coating) | {a.material for a in anchors} | {"air"})}
    return Recipe(wl, nk, coating, views, layers, budget_bins=budget // DZ_NM,
                  closed_gaps=tuple(i for i in range(len(anchors) + 1) if i not in allowed)), 20, limit


def make_suite(root):
    """48 constructed, witness-feasible briefs; no measured 10 nm case or model scores."""
    wl = np.arange(430., 791., 6.)
    files = {m: f"data/materials/{m}.csv" for m in ("MgF2", "SiO2", "Al2O3", "HfO2", "TiO2", "ITO")}
    files["perovskite_lit"] = "cases/transparentperovskiteglass/prepared_nk/MAPbI3_literature.csv"
    bank = {name: load_nk(path, wl, root) for name, path in files.items()}
    bank.update(air=load_nk([1., 0.], wl, root), glass=load_nk([1.52, 0.], wl, root))
    briefs = []
    for family_index, family in enumerate(FAMILIES):
        for device in range(8):
            for variant in range(3):
                r, min_nm, max_layers = _case_recipe(family, device, variant, wl, bank)
                case_seed = 9001 + 1000 * family_index + 16 * device + variant
                view = variant % 2
                centre = (510, 610, 700)[variant] + 6 * (device % 3 - 1)
                weights = tuple(((wl >= centre - 45) & (wl <= centre + 45)).astype(float))
                guard_weights = tuple(((wl >= (670 if centre < 600 else 448))
                                       & (wl <= (765 if centre < 600 else 535))).astype(float))
                channel, sign = (("T", 1) if variant == 2 else ("R", -1)) if family_index == 0 else (
                    ("T", 1) if variant == 2 else ("R", 1))
                mode = "min" if sign == 1 else "max"
                primary = Goal(view, channel, mode, "band_mean", (0.,), weights=weights)
                guard = (Goal(view, "layer_A", "min", "band_mean", (0.,), ("absorber",),
                              tuple(np.where((wl >= 450) & (wl <= 750), 550 / wl, 0))) if family_index == 0
                         else Goal(1 - view, "T", "min", "band_mean", (0.,), weights=guard_weights))
                bare_stack = physical_stack(r, empty_gaps(r))
                bare = r.optics(bare_stack)
                base = _band_mean(r.goal_curve(primary, bare_stack, bare), wl, weights)
                base_guard = _band_mean(r.goal_curve(guard, bare_stack, bare), wl, guard.weights)
                guard_level = .98 * base_guard if family_index == 0 else max(0., base_guard - .10)
                guard = replace(guard, values=(guard_level,))
                minimum_gain = .0075 if family_index == 0 else .025
                # Witness construction deliberately does not use (or pick from) the eight baseline starts.
                for witness_trial, design in enumerate(_book(r, centre, case_seed + 72_181, count=200), 1):
                    if witness_trial <= 8:
                        continue
                    if not valid_gaps(r, design, min_nm, max_layers):
                        continue
                    stack = physical_stack(r, design)
                    optics = r.optics(stack)
                    guarded = _band_mean(r.goal_curve(guard, stack, optics), wl, guard.weights)
                    achieved = _band_mean(r.goal_curve(primary, stack, optics), wl, weights)
                    if guarded + 1e-8 < guard_level or (achieved - base) * sign < minimum_gain:
                        continue
                    target = r.goal_curve(primary, stack, optics).clip(0, 1)
                    curve_goal = Goal(view, channel, "target", "spectrum",
                                      tuple(float(x) if w else None for x, w in zip(target, weights, strict=True)))
                    r = replace(r, goals=(curve_goal, replace(primary, values=(base + .65 * (achieved - base),)), guard))
                    witness_score, witness_goals = r.score(stack, optics)
                    _, bare_goals = r.score(bare_stack, bare)
                    assert not any(g["violated"] for g in witness_goals) and any(g["violated"] for g in bare_goals)
                    briefs.append(dict(id=f"{family}-{device + 1:02d}-{variant + 1}", family=family,
                                       device=f"{family}-{device + 1:02d}", seed=case_seed, centre_nm=centre,
                                       min_nm=min_nm, max_layers=max_layers, draft=[asdict(x) for x in r.draft],
                                       views=[asdict(x) for x in r.views], goals=[asdict(x) for x in r.goals],
                                       closed_gaps=r.closed_gaps, budget_bins=r.budget_bins, candidates=r.candidates,
                                       materials=tuple(r.nk), witness=design, witness_trial=witness_trial,
                                       witness_score=witness_score, bare_goals=bare_goals, witness_goals=witness_goals,
                                       oracle_depth_bins=[int(sum(nm for _, nm in g) / DZ_NM) for g in design]))
                    break
                else:
                    raise ValueError(f"No admissible witness for {family} device {device + 1}, brief {variant + 1}.")
    return dict(format=FORMAT, wavelengths_nm=wl.tolist(), input_material_files=files,
                nk={m: np.stack((v.real, v.imag), -1).tolist() for m, v in bank.items()}, briefs=briefs)


def unpack_recipe(suite, brief):
    nk = {m: np.array(suite["nk"][m]) for m in brief["materials"]}
    return Recipe(np.array(suite["wavelengths_nm"]), {m: v[:, 0] + 1j * v[:, 1] for m, v in nk.items()},
                  tuple(brief["candidates"]), tuple(View(**v) for v in brief["views"]),
                  tuple(DraftLayer(a["id"], Layer(**a["layer"]), a["lock"]) for a in brief["draft"]),
                  tuple(Goal(g["view"], g["channel"], g["mode"], g["reduction"], tuple(g["values"]),
                             tuple(g["layer_ids"]), tuple(g["weights"]), g["weight"]) for g in brief["goals"]),
                  budget_bins=brief["budget_bins"], closed_gaps=tuple(brief["closed_gaps"]))


def _coalesce(gap):
    out = []
    for name, nm in gap:
        if out and out[-1][0] == name:
            out[-1] = (name, out[-1][1] + nm)
        else:
            out.append((name, float(nm)))
    return out


def process_repair(design, min_nm, max_layers):
    """Deterministic shared topology cleanup, without optics or edits across anchors."""
    parts = [_coalesce(g) for g in design]
    while True:
        layers = [(nm, g, i) for g, gap in enumerate(parts) for i, (_, nm) in enumerate(gap)]
        if not layers:
            break
        nm, g, i = min(layers)
        if nm >= min_nm and len(layers) <= max_layers:
            break
        gap = parts[g]
        if len(gap) == 1:
            gap.pop(i)
            continue
        j = max((x for x in (i - 1, i + 1) if 0 <= x < len(gap)), key=lambda x: gap[x][1])
        gap[j] = (gap[j][0], gap[j][1] + nm)
        gap.pop(i)
        parts[g] = _coalesce(gap)
    return tuple(map(tuple, parts))


def physics_starts(recipe, brief, count):
    return list(_book(recipe, brief["centre_nm"], brief["seed"], count=count))


def score_design(recipe, design):
    """One exact TMM evaluation, without modifying or judging fabrication geometry."""
    stack = physical_stack(recipe, design)
    optics = recipe.optics(stack)
    score, goals = recipe.score(stack, optics)
    margins = sum(g["error"] for g in goals if g["violated"])
    passed = not any(g["violated"] for g in goals)
    target = float(np.mean([g["error"] for g in goals if g["mode"] == "target"]))
    return dict(rank=(not passed, margins, target), passed=passed, target_mae=target,
                weighted_error=score, goals=goals, design=design, rat=optics.rat.tolist(),
                layers=sum(map(len, design)), total_nm=sum(nm for g in design for _, nm in g))


def refine_starts(recipe, designs, min_nm, max_layers, budget, *, clock=perf_counter):
    """Shared first-pass ranking and fixed-topology continuous coordinate refinement.

    Every distinct scored stack, including the bare baseline and final independent
    verification, counts as a full-grid, all-view TMM evaluation within the budget.
    """
    if budget < len(designs) + 2:
        raise ValueError("Budget must cover starts, the bare stack, and final verification.")
    start = clock()
    evaluations = {}
    calls = 0
    first_pass = None
    raw_valid = sum(valid_gaps(recipe, g, min_nm, max_layers) for g in designs)
    repaired = [process_repair(g, min_nm, max_layers) for g in designs]

    def evaluate(design, *, verify=False):
        nonlocal calls, first_pass
        if not verify and design in evaluations:
            return evaluations[design]
        if calls >= budget:
            raise RuntimeError("TMM budget exceeded")
        if not valid_gaps(recipe, design, min_nm, max_layers):
            raise ValueError("Refiner attempted a fabrication-inadmissible design.")
        calls += 1
        result = score_design(recipe, design)
        evaluations[design] = result
        if result["passed"] and first_pass is None:
            first_pass = dict(calls=calls, seconds=clock() - start)
        return result

    def rank(row):
        return (*row["rank"], row["layers"], row["total_nm"])

    bare = evaluate(empty_gaps(recipe))
    for design in repaired:
        evaluate(design)
    seed_top = min(evaluations.values(), key=rank)
    seed_passes = sum(row["passed"] for row in evaluations.values())
    chosen = []
    seen_orders = set()
    for row in sorted(evaluations.values(), key=rank):
        order = tuple(tuple(m for m, _ in g) for g in row["design"])
        if row["layers"] and order not in seen_orders:
            chosen.append(row)
            seen_orders.add(order)
        if len(chosen) == 2:
            break

    for si, seed in enumerate(chosen):
        remaining = budget - 1 - calls
        cap = calls + (remaining // (len(chosen) - si))
        current = seed
        variables = [(g, i) for g, gap in enumerate(seed["design"]) for i in range(len(gap))]
        radius = max(10., min(50., .22 * seed["total_nm"] / len(variables)))
        rounds = 0
        while calls < cap and radius >= .25 and rounds < 80:
            improved = False
            for gi, li in variables:
                candidates = [current]
                for sign in (-1, 1):
                    design = [list(x) for x in current["design"]]
                    name, old = design[gi][li]
                    upper = DZ_NM * recipe.budget_bins - current["total_nm"] + old
                    new = round(float(np.clip(old + sign * radius, min_nm, upper)), 7)
                    if abs(new - old) < 1e-6:
                        continue
                    design[gi][li] = (name, new)
                    candidates.append(evaluate(tuple(map(tuple, design))))
                    if calls >= cap:
                        break
                new_best = min(candidates, key=rank)
                improved |= new_best is not current
                current = new_best
                if calls >= cap:
                    break
            radius *= .85 if improved else .5
            rounds += 1
    winner = min(evaluations.values(), key=rank)
    verified = evaluate(winner["design"], verify=True)
    if not np.allclose(verified["rat"], winner["rat"], atol=1e-12, rtol=0):
        raise RuntimeError("Independent winner verification disagrees with search.")
    return dict(calls=calls, seconds=clock() - start, first_pass=first_pass, bare=bare,
                winner=verified, start_best=seed_top, start_passes=seed_passes, raw_valid=raw_valid,
                raw_nonempty=sum(any(d) for d in designs), raw_layer_counts=[sum(map(len, d)) for d in designs],
                repaired_unique_nonempty=len(set(d for d in repaired if any(d))))
