"""Differentiable fabrication constraints for the Anchored 06 endpoint."""

import math
from typing import NamedTuple

import torch
from torch.nn import functional as F


class Limits(NamedTuple):
    features: torch.Tensor
    caps: torch.Tensor
    eligible: torch.Tensor
    indices: torch.Tensor
    minimum: torch.Tensor


def minimum_options(cfg):
    bins = cfg["minimum_bins"]
    return bins if isinstance(bins, list) else [bins]


def validate_legality(cfg):
    for key in ("boundary_weight", "structured_weight"):
        if not math.isfinite(cfg[key]) or cfg[key] < 0:
            raise ValueError(f"Invalid {key}.")
    if not 0 < cfg["batch_fraction"] <= 1 or not 0 <= cfg["condition_dropout"] < 1:
        raise ValueError("Invalid structured subset or constraint dropout.")
    caps, widths = cfg["layer_caps"], minimum_options(cfg)
    if not isinstance(caps, list) or not caps or any(x is not None and (type(x) is not int or x < 1) for x in caps):
        raise ValueError("Layer caps must be positive integers or null for unrestricted.")
    if not widths or any(type(x) is not int or x < 1 for x in [*widths, cfg["max_budget_bins"]]):
        raise ValueError("Minimum widths and structured budget must be positive integers.")
    probs = cfg.get("layer_cap_probs")
    if probs is not None and (not isinstance(probs, list) or len(probs) != len(caps)
                              or any(type(x) not in (int, float) or not math.isfinite(x) or x < 0 for x in probs)
                              or not math.isclose(sum(probs), 1.)):
        raise ValueError("Expected one probability per layer cap, summing to one.")


def boundary_loss(scores, labels, occupied):
    """Balanced interface BCE, excluding gap edges, padding and the VOID suffix."""
    pairs = occupied[..., 1:] & occupied[..., :-1]
    changed = labels[..., 1:] != labels[..., :-1]
    error = F.binary_cross_entropy_with_logits(scores.float(), changed.float(), reduction="none")
    groups = torch.stack((pairs & changed, pairs & ~changed))
    count = groups.flatten(1).sum(1)
    means = (error * groups).flatten(1).sum(1) / count.clamp_min(1)
    return means.sum() / (count > 0).sum().clamp_min(1)


def feasible_references(labels, occupied, minimum, caps):
    """Count runs across gaps; no clean lengths or counts are fed to the network."""
    starts = occupied & F.pad(labels[..., 1:] != labels[..., :-1], (1, 0), value=True)
    ends = occupied & F.pad(labels[..., 1:] != labels[..., :-1], (0, 1), value=True)
    pos = torch.arange(labels.size(-1), device=labels.device)
    last = torch.where(starts, pos, 0).cummax(-1).values
    if isinstance(minimum, torch.Tensor):
        minimum = minimum[:, None, None]
    short = ends & (pos - last + 1 < minimum)
    holes = occupied & ((~occupied).int().cumsum(-1) > 0)
    return ((caps == -1) | (starts.sum((1, 2)) <= caps)) & ~(short | holes).any((1, 2))


def _other_materials(end, zero):
    left = F.pad(end.logcumsumexp(-1)[..., :-1], (1, 0), value=zero)
    right = F.pad(end.flip(-1).logcumsumexp(-1).flip(-1)[..., 1:], (0, 1), value=zero)
    return torch.logaddexp(left, right)


class _UncappedPartition(torch.autograd.Function):
    """Log partition relative to all VOID, with an explicit occupancy gradient.

    Compute both scan directions together. Retaining only the conditional
    marginals avoids backpropagating through hundreds of individual scan steps.
    """

    @staticmethod
    def forward(ctx, odds, minimum):
        zero = -1.e30
        # [width, direction, gaps, materials]. The reverse scan may begin
        # anywhere (a VOID suffix); the forward scan must start at bin zero.
        x = odds.double().transpose(0, 1)
        x = torch.stack((x, x.flip(0)), 1)
        windows = x.unfold(0, minimum, 1).sum(-1)
        initial = torch.zeros_like(x[0])
        empty = initial.clone()
        empty[0].fill_(zero)
        before = [initial] + [empty] * (minimum - 1)
        ends = []
        end = torch.full_like(initial, zero)
        for i, window in enumerate(windows.unbind()):
            end = torch.logaddexp(end + x[i + minimum - 1], before[i] + window)
            ends.append(end)
            before.append(torch.logaddexp(_other_materials(end, zero), empty))
        left, right = torch.stack(ends).unbind(1)
        prev, following = torch.stack(before[:len(ends)]).unbind(1)
        occupied = left.logsumexp((0, 2))
        log_z = torch.logaddexp(occupied, torch.zeros_like(occupied))
        # The derivative w.r.t. a bin's log odds is its posterior occupancy:
        # runs started through this bin minus runs ended strictly before it.
        starts = (prev + right.flip(0) - log_z[:, None]).exp()
        stops = (left + following.flip(0) - log_z[:, None]).exp()
        delta = torch.zeros_like(x[:, 0])
        delta[:len(starts)] = starts
        delta[minimum:] -= stops[:-1]
        ctx.save_for_backward(delta.cumsum(0).transpose(0, 1).to(odds.dtype))
        return log_z.to(odds.dtype)

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad):
        (occupancy,) = ctx.saved_tensors
        return grad[:, None, None] * occupancy, None


def legal_log_mass(logits, capacity, candidates, minimum, caps, max_count):
    """Log probability of legal material prefixes and VOID tails, one value per stack.

    For each run count, sum over all start positions by a prefix scan rather
    than a Python loop over bins. Convolve per-gap counts under a shared cap.
    A finite log-zero avoids undefined gradients for unreachable DP states.
    """
    zero = -1.e6
    batch, gaps, width, _ = logits.shape
    valid = torch.arange(width, device=logits.device) < capacity[..., None]
    scores = logits.float()
    material = scores[..., :-1].masked_fill(~candidates[:, None, None, :], zero)
    logp = F.log_softmax(torch.cat((material, scores[..., -1:]), -1), -1)
    # Score the material prefix directly, not relative to a potentially tiny VOID probability.
    material = logp[..., :-1].masked_fill(~candidates[:, None, None, :], 0.)
    void = logp[..., -1].masked_fill(~valid, 0.)
    tail = F.pad(void.flip(-1).cumsum(-1).flip(-1), (0, 1))
    if max_count is None:
        base = tail[..., 0]
        if width < minimum:
            return base.sum(1)
        allowed = valid[..., None] & candidates[:, None, None, :]
        odds = (material - void[..., None]).masked_fill(~allowed, -1.e30)
        partition = _UncappedPartition.apply(odds.flatten(0, 1), minimum)
        return (base + partition.reshape_as(base)).sum(1)
    cumulative = F.pad(material.cumsum(2), (0, 0, 1, 0))
    masses = [tail[..., 0]]
    for count in range(1, max_count + 1):
        offset = minimum * count
        if offset > width:
            break
        if count == 1:
            end = cumulative[:, :, minimum:]
        else:
            # At a new interface sum predecessors of every OTHER material.
            previous = _other_materials(end, zero)[:, :, :-minimum]
            start = previous - cumulative[:, :, offset - minimum:-minimum]
            end = cumulative[:, :, offset:] + start.logcumsumexp(2)
        end = end.masked_fill(~candidates[:, None, None, :], zero)
        stop = end.logsumexp(-1) + tail[..., offset:]
        masses.append(stop.masked_fill(~valid[..., offset - 1:], zero).logsumexp(-1))

    mass = F.pad(torch.stack(masses, -1), (0, max_count + 1 - len(masses)), value=zero)
    counts = torch.arange(max_count + 1, device=logits.device)
    remainder = counts[:, None] - counts[None, :]
    total = mass[:, 0]
    for gap in range(1, gaps):
        pairs = total[:, None, :] + mass[:, gap, remainder.clamp_min(0)]
        total = pairs.masked_fill(remainder < 0, zero).logsumexp(-1)
    return total.masked_fill(counts > caps[:, None], zero).logsumexp(-1)


def training_limits(labels, occupied, capacity, budget, settings, generator):
    """Draw independent limits before checking feasibility; never clamp a cap to the true count."""
    options = torch.tensor([x if x is not None else -1 for x in settings["layer_caps"]], device=budget.device)
    widths = torch.tensor(minimum_options(settings), device=budget.device)
    rand = torch.rand(4 if len(widths) > 1 else 3, len(budget), device=budget.device, generator=generator)
    probs = settings.get("layer_cap_probs")
    if probs is None:
        caps = options[(rand[0] * len(options)).long()]
    else:
        cut = torch.tensor(probs, device=budget.device).cumsum(0)[:-1]
        caps = options[(rand[0, :, None] >= cut).sum(1)]
    minimum = widths[(rand[3] * len(widths)).long()] if len(widths) > 1 else widths.expand(len(budget))
    eligible = feasible_references(labels, occupied, minimum, caps)
    eligible &= (budget <= settings["max_budget_bins"]) & (capacity.sum(1) > 0)
    features = torch.stack((minimum, caps), 1).float()
    features *= (eligible & (rand[1] >= settings["condition_dropout"]))[:, None]
    size = math.ceil(len(budget) * settings["batch_fraction"])
    indices = rand[2].masked_fill(~eligible, -1.).topk(size).indices
    return Limits(features, caps, eligible, indices, minimum)


def structured_loss(logits, capacity, candidates, limits, settings):
    _, caps, eligible, indices, minimum = limits
    if isinstance(settings["minimum_bins"], int) and None not in settings["layer_caps"]:
        # Retain the original fixed-width 06 loss and reduction order on resume.
        width = min(settings["max_budget_bins"], logits.size(2))
        lengths = capacity[indices] * eligible[indices, None]
        log_mass = legal_log_mass(logits[indices, :, :width], lengths, candidates[indices],
                                  settings["minimum_bins"], caps[indices], max(settings["layer_caps"]))
        return -log_mass.sum() / lengths.sum().clamp_min(1)

    # One small host transfer for the selected rows. Crop each DP to the actual
    # longest gap, not the padded width of unrelated reconstruction examples.
    groups = {}
    info = torch.stack((indices, minimum[indices], caps[indices], capacity[indices].amax(1),
                        eligible[indices].long()), 1)
    for row, width, cap, length, use in info.tolist():
        if use:
            groups.setdefault((width, cap == -1), []).append((row, cap, length))
    total = logits[..., -1].float().sum() * 0.
    for (width, uncapped), group in groups.items():
        rows, bounds, lengths = zip(*group)
        idx = list(rows)
        mass = legal_log_mass(logits[idx, :, :max(lengths)], capacity[idx], candidates[idx],
                              width, caps[idx], None if uncapped else max(bounds))
        total = total - mass.sum()
    return total / (capacity[indices] * eligible[indices, None]).sum().clamp_min(1)
