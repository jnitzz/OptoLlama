"""Training-only supervision and visible material defects for editable gaps."""

import math

import torch
from torch.nn import functional as F


def validate_structure(settings):
    mix = settings["corruption_mix"]
    if len(mix) != 4 or any(not math.isfinite(x) or x < 0 for x in mix) or not math.isclose(sum(mix), 1.):
        raise ValueError("Expected probabilities for MASK only, island, fragment and shift.")
    weight = settings["continuity_weight"]
    if not math.isfinite(weight) or weight < 0 or not 0 < settings["max_noise_time"] <= 1:
        raise ValueError("Invalid continuity weight or defect noise time.")
    for key in ("fragment_width_bins", "shift_width_bins"):
        lo, hi = settings[key]
        if not isinstance(lo, int) or not isinstance(hi, int) or not 1 <= lo <= hi:
            raise ValueError(f"Invalid {key}.")


def continuity_loss(logits, labels, occupied):
    """Balanced same/different BCE on adjacent occupied bins within each gap."""
    # Condition on non-VOID. Do not penalize the occupancy head for material uncertainty.
    p = logits[..., :-1].float().softmax(-1)
    agree = (p[..., 1:, :] * p[..., :-1, :]).sum(-1)
    pair = occupied[..., 1:] & occupied[..., :-1]
    same = labels[..., 1:] == labels[..., :-1]
    correct_prob = torch.where(same, agree, 1. - agree)
    nll = -correct_prob.clamp_min(1e-7).log()
    masks = torch.stack((pair & same, pair & ~same))
    counts = masks.flatten(1).sum(1)
    means = (nll * masks).flatten(1).sum(1) / counts.clamp_min(1)
    return means.sum() / (counts > 0).sum().clamp_min(1)


def corrupt_visible(x, occupied, candidates, t, settings, generator):
    """Replace one visible interval per selected example without touching MASK or VOID.

    x is already block-masked. Both flanks must be visible. Islands and fragments
    sit strictly inside a run; shifts extend the adjacent run without deleting one.
    """
    rows, gaps, width = x.shape
    device = x.device

    def rand(*shape):
        return torch.rand(shape, device=device, generator=generator)

    def sizes(key):
        lo, hi = settings[key]
        return torch.randint(lo, hi + 1, (rows,), device=device, generator=generator)

    cut = torch.tensor(settings["corruption_mix"], device=device).cumsum(0)
    mode = (rand(rows, 1) >= cut[:3]).sum(1)
    # t decreases from 1 to 0. Keep both source and clean endpoints intact.
    enabled = (t > 0) & (t < 1) & (t <= settings["max_noise_time"]) & (rand(rows) < 16 * t)
    shift = mode == 3
    span = torch.where(shift, sizes("shift_width_bins"),
                       torch.where(mode == 2, sizes("fragment_width_bins"), 1))
    reverse = (shift & (rand(rows) < .5))[:, None, None]

    def orient(a):
        return torch.where(reverse, a.flip(-1), a)

    # -1 separates visible runs even when a neighboring hidden label is identical.
    visible = orient(x.masked_fill(~occupied | (x >= candidates.size(1)), -1))
    pos = torch.arange(width, device=device).view(1, 1, -1)
    left = F.pad(visible[..., :-1], (1, 0), value=-1)
    starts = torch.where(visible != left, pos, 0).cummax(-1).values
    end = pos + span[:, None, None]
    right_start = starts.gather(2, end.clamp_max(width - 1).expand_as(x))
    legal = (visible >= 0) & (left >= 0) & (end < width) & (right_start <= pos)
    legal &= (left != visible) == shift[:, None, None]
    selected = rand(*x.shape).masked_fill(~legal, -1.).flatten(1).argmax(1)
    row = torch.arange(rows, device=device)
    gap, start = selected // width, selected % width
    enabled &= (mode != 0) & legal[row, gap, start]
    current = visible[row, gap, start]
    alternatives = candidates & (torch.arange(candidates.size(1), device=device) != current[:, None])
    enabled &= shift | alternatives.any(1)
    other = rand(*candidates.shape).masked_fill(~alternatives, -1.).argmax(1)
    replacement = torch.where(shift, left[row, gap, start], other)
    chosen = (torch.arange(gaps, device=device) == gap[:, None]) & enabled[:, None]
    offset = pos - start[:, None, None]
    edit = chosen[..., None] & (offset >= 0) & (offset < span[:, None, None])
    return torch.where(orient(edit), replacement[:, None, None], x)
