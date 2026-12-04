"""Bounded, exact-TMM search for aligned stack editing labels."""

from __future__ import annotations

import random
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass

import torch

from optollama.model.stack_editor import Stack, compact_stack

TMM = Callable[[Sequence[Stack]], torch.Tensor]


@dataclass(frozen=True)
class Score:
    """Full-grid optical error and independent guard errors."""

    mae: float
    guards: tuple[float, ...]


class StackScorer:
    """Score only unique physical stacks, caching repeated trials for one target."""

    def __init__(
        self,
        simulate: TMM,
        target: torch.Tensor,
        wavelengths: Sequence[float],
        bands_nm: Sequence[Sequence[float]],
    ) -> None:
        self.simulate = simulate
        self.target = target.cpu()
        wl = torch.as_tensor(wavelengths)
        if self.target.shape != (3, len(wl)) or not torch.isfinite(self.target).all():
            raise ValueError("Expected finite RAT target on the recorded full grid.")
        self.masks = [(wl >= lo) & (wl <= hi) for lo, hi in bands_nm]
        if any(not mask.any() for mask in self.masks):
            raise ValueError("Every guard band must intersect the wavelength grid.")
        self.cache: dict[Stack, Score] = {}

    def __call__(self, candidates: Sequence[Stack]) -> list[Score]:
        """Return full-grid, per-channel, and per-band MAE in candidate order."""
        keys = [compact_stack(stack) for stack in candidates]
        new = list(dict.fromkeys(stack for stack in keys if stack not in self.cache))
        if new:
            spectra = self.simulate(new).cpu()
            if spectra.shape != (len(new), *self.target.shape) or not torch.isfinite(spectra).all():
                raise ValueError("TMM returned invalid spectra for stack search.")
            error = (spectra - self.target).abs()
            guards = torch.cat([error.mean(-1), *(error[..., m].mean(-1) for m in self.masks)], dim=1)
            for stack, value, guard in zip(new, error.mean((1, 2)).tolist(), guards.tolist(), strict=True):
                self.cache[stack] = Score(value, tuple(guard))
        return [self.cache[stack] for stack in keys]


def boundary_trials(stack: Stack, rng: random.Random, cap: int, step: int) -> Iterable[Stack]:
    """Propose integer moves without removing or relabeling any surviving layer."""
    active = [i for i, (_, bins) in enumerate(stack) if bins]
    total = sum(bins for _, bins in stack)
    if not active:
        return
    next_active = dict(zip(active[:-1], active[1:], strict=True))
    for _ in range(4 * len(active) + 32):
        trial = list(stack)
        i = rng.choice(active)
        j = next_active.get(i)
        delta = rng.choice((-step, -1, 1, step))
        mat, bins = trial[i]
        if bins + delta <= 0:
            continue
        trial[i] = (mat, bins + delta)
        if j is not None and rng.random() < 0.65:
            next_mat, next_bins = trial[j]
            if next_bins - delta <= 0:
                continue
            trial[j] = (next_mat, next_bins - delta)
        elif total + delta > cap:
            continue
        yield tuple(trial)


def structural_trials(stack: Stack, rng: random.Random, materials: int) -> Iterable[Stack]:
    """Try local deletion, neighbor merges, relabeling, and suffix removal."""
    occupied = [i for i, (_, bins) in enumerate(stack) if bins]
    if not occupied:
        return
    for count in (1, 2, 4, 8, 16, 32, len(occupied)):
        if count <= len(occupied):
            first = occupied[-count]
            yield tuple((mat, bins if i < first else 0) for i, (mat, bins) in enumerate(stack))
    for neighbor_idx, i in sorted(enumerate(occupied), key=lambda x: stack[x[1]][1])[:16]:
        mat, bins = stack[i]
        trial = list(stack)
        trial[i] = (mat, 0)
        yield tuple(trial)
        for k in (neighbor_idx - 1, neighbor_idx + 1):
            if 0 <= k < len(occupied):
                trial = list(stack)
                trial[i] = (stack[occupied[k]][0], bins)
                yield tuple(trial)
        if materials > 1:
            trial = list(stack)
            trial[i] = ((mat + rng.randrange(1, materials)) % materials, bins)
            yield tuple(trial)


def teach(
    stack: Stack,
    scorer: StackScorer,
    *,
    cap: int,
    materials: int,
    seed: int,
    shared_rounds: int,
    extra_rounds: int,
    trials: int,
    step_bins: int,
    simplify_tolerance: float,
    guard_tolerance: float,
) -> tuple[Stack, Stack, dict[str, float | int]]:
    """Return equal-budget boundary and joint labels, aligned to proposal slots."""
    original = scorer([stack])[0]
    rng = random.Random(seed)
    eps = 1e-7

    def improve(state: Stack, proposals: Iterable[Stack], baseline: Score, *, simplify: bool) -> Stack:
        distinct: dict[Stack, Stack] = {}
        key = compact_stack(state)
        for proposal in proposals:
            compact = compact_stack(proposal)
            if compact != key and compact not in scorer.cache:
                distinct.setdefault(compact, proposal)
            if len(distinct) == trials:
                break
        candidates = [state, *distinct.values()]
        scores = scorer(candidates)
        deployable = [0]
        for i, score in enumerate(scores[1:], 1):
            if any(value > ref + guard_tolerance for value, ref in zip(score.guards, baseline.guards, strict=True)):
                continue
            within_tolerance = (
                simplify
                and len(compact_stack(candidates[i])) < len(key)
                and score.mae <= min(original.mae, baseline.mae) + simplify_tolerance + eps
            )
            if score.mae < scores[0].mae - eps or within_tolerance:
                deployable.append(i)
        best = min(scores[i].mae for i in deployable)
        if not simplify:
            return candidates[min(deployable, key=lambda i: scores[i].mae)]
        eligible = [
            i
            for i in deployable
            if scores[i].mae <= best + simplify_tolerance + eps and scores[i].mae <= original.mae + simplify_tolerance + eps
        ]
        return candidates[min(eligible, key=lambda i: (len(compact_stack(candidates[i])), scores[i].mae))]

    shared = stack
    for round_idx in range(shared_rounds):
        shared = improve(shared, boundary_trials(shared, rng, cap, max(1, step_bins - round_idx)), original, simplify=False)
    joint = boundary = shared
    # Each arm gets the same per-round candidate cap after the shared boundary pass.
    # Independent caches prevent one arm from consuming the other's search options.
    shared_cache = scorer.cache.copy()
    before = len(shared_cache)
    for round_idx in range(extra_rounds):
        boundary = improve(boundary, boundary_trials(boundary, rng, cap, max(1, step_bins - round_idx)), original, simplify=False)
    boundary_score = scorer([boundary])[0]
    boundary_calls = len(scorer.cache) - before
    scorer.cache = shared_cache
    shared_score = scorer([shared])[0]
    for round_idx in range(extra_rounds):
        structural = list(structural_trials(joint, rng, materials))
        # Mix suffix trials and local edits, leaving part of the budget for thickness.
        early = min(3, len(structural), trials // 3)
        local = structural[early:]
        rng.shuffle(local)
        edits = [*structural[:early], *local[: max(0, trials // 2 - early)]]
        thickness = boundary_trials(joint, rng, cap, max(1, step_bins - round_idx))
        joint = improve(joint, (*edits, *thickness), shared_score, simplify=True)
    joint_score = scorer([joint])[0]
    joint_calls = len(scorer.cache) - before
    joint_mae = joint_score.mae
    joint_layers = len(compact_stack(joint))
    # Use the joint branch only when its extra edits add value over boundary-only.
    within_guards = all(a <= b + guard_tolerance for a, b in zip(joint_score.guards, original.guards, strict=True))
    simpler = len(compact_stack(joint)) < len(compact_stack(boundary))
    if not within_guards or not (
        joint_score.mae < boundary_score.mae - eps or (simpler and joint_score.mae <= boundary_score.mae + simplify_tolerance)
    ):
        joint, joint_score = boundary, boundary_score
    return (
        boundary,
        joint,
        {
            "original_mae": original.mae,
            "boundary_mae": boundary_score.mae,
            "teacher_mae": joint_score.mae,
            "joint_mae": joint_mae,
            "joint_layers": joint_layers,
            "boundary_layers": len(compact_stack(boundary)),
            "shared_trials": before - 1,
            "boundary_trials": boundary_calls,
            "joint_trials": joint_calls,
        },
    )
