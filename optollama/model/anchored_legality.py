"""Differentiable fabrication constraints for the Anchored 06 endpoint."""

import math

import torch
from torch.nn import functional as F


def validate_legality(cfg):
    for key in ("boundary_weight", "structured_weight"):
        if not math.isfinite(cfg[key]) or cfg[key] < 0:
            raise ValueError(f"Invalid {key}.")
    if not 0 < cfg["batch_fraction"] <= 1 or not 0 <= cfg["condition_dropout"] < 1:
        raise ValueError("Invalid structured subset or constraint dropout.")
    if not cfg["layer_caps"] or any(type(x) is not int or x < 1 for x in
                                    [*cfg["layer_caps"], cfg["minimum_bins"], cfg["max_budget_bins"]]):
        raise ValueError("Layer caps, minimum width and structured budget must be positive integers.")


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
    short = ends & (pos - last + 1 < minimum)
    holes = occupied & ((~occupied).int().cumsum(-1) > 0)
    return (starts.sum((1, 2)) <= caps) & ~(short | holes).any((1, 2))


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
    cumulative = F.pad(material.cumsum(2), (0, 0, 1, 0))
    void = logp[..., -1].masked_fill(~valid, 0.)
    tail = F.pad(void.flip(-1).cumsum(-1).flip(-1), (0, 1))
    masses = [tail[..., 0]]
    for count in range(1, max_count + 1):
        offset = minimum * count
        if offset > width:
            break
        if count == 1:
            end = cumulative[:, :, minimum:]
        else:
            # At a new interface sum predecessors of every OTHER material.
            left = F.pad(end.logcumsumexp(-1)[..., :-1], (1, 0), value=zero)
            right = F.pad(end.flip(-1).logcumsumexp(-1).flip(-1)[..., 1:], (0, 1), value=zero)
            previous = torch.logaddexp(left, right)[:, :, :-minimum]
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
    options = torch.tensor(settings["layer_caps"], device=budget.device)
    rand = torch.rand(3, len(budget), device=budget.device, generator=generator)
    caps = options[(rand[0] * len(options)).long()]
    minimum = settings["minimum_bins"]
    eligible = feasible_references(labels, occupied, minimum, caps)
    eligible &= (budget <= settings["max_budget_bins"]) & (capacity.sum(1) > 0)
    features = torch.stack((torch.full_like(caps, minimum), caps), 1).float()
    features *= (eligible & (rand[1] >= settings["condition_dropout"]))[:, None]
    size = math.ceil(len(budget) * settings["batch_fraction"])
    indices = rand[2].masked_fill(~eligible, -1.).topk(size).indices
    return features, caps, eligible, indices


def structured_loss(logits, capacity, candidates, limits, settings):
    _, caps, eligible, indices = limits
    width = min(settings["max_budget_bins"], logits.size(2))
    lengths = capacity[indices] * eligible[indices, None]
    log_mass = legal_log_mass(logits[indices, :, :width], lengths, candidates[indices],
                              settings["minimum_bins"], caps[indices], max(settings["layer_caps"]))
    return -log_mass.sum() / lengths.sum().clamp_min(1)
