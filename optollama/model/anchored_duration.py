"""Inference-only minimum-duration endpoint distribution for editable gaps."""

import numpy as np
import torch


DURATION_MODES = ("control", "final", "early-final", "all")


def structured_step(mode, step, steps):
    return (mode == "all" or (mode != "control" and step == steps - 1)
            or (mode == "early-final" and 2 * step < steps))


def _other_materials(prev, combine):
    # Exclusive reductions avoid subtracting nearly equal probabilities.
    other = np.full_like(prev, -np.inf)
    other[:, 1:] = combine.accumulate(prev[:, :-1], axis=1)
    right = combine.accumulate(prev[:, :0:-1], axis=1)[:, ::-1]
    other[:, :-1] = combine(other[:, :-1], right)
    return other


def _prefix_scores(odds, valid, minimum, viterbi):
    """Log mass (or best score) of legal occupied prefixes ending in each material.

    Relative to all VOID, the suffix has zero score. A terminal run either
    extends by one bin or begins exactly 'minimum' bins ago after another
    material. The alternatives are disjoint, even for long homogeneous runs.
    """
    rows, width, materials = odds.shape
    combine = np.maximum if viterbi else np.logaddexp
    prefix = np.full((width + 1, rows, materials), -np.inf)
    cumulative = np.zeros_like(prefix)
    np.cumsum(odds.swapaxes(0, 1), axis=0, out=cumulative[1:])
    starts = cumulative[minimum:] - cumulative[:-minimum]
    starts[:, ~valid] = -np.inf
    prefix[minimum] = starts[0]
    for i in range(minimum + 1, width + 1):
        extend = prefix[i - 1] + odds[:, i - 1]
        if i < 2 * minimum:
            prefix[i] = extend
            continue
        other = _other_materials(prefix[i - minimum], combine)
        prefix[i] = combine(extend, other + starts[i - minimum])
    return prefix, starts


def _counted_stack(gaps, minimum, limit, viterbi, uniforms):
    """Forward-filter all gaps jointly, then trace one stack backwards.

    gaps contains (row, log odds, legal material columns). Counts include
    earlier gaps, but a new gap always begins a fresh material run.
    """
    combine = np.maximum if viterbi else np.logaddexp
    totals = np.full(limit + 1, -np.inf)
    totals[0] = 0.
    history = []
    for row, odds, columns in gaps:
        width, materials = odds.shape
        cumulative = np.vstack((np.zeros(materials), odds.cumsum(axis=0)))
        starts = cumulative[minimum:] - cumulative[:-minimum]
        # prefix[i, k-1, m]: i occupied bins in this gap, k runs so far.
        prefix = np.full((width + 1, limit, materials), -np.inf)
        prefix[minimum] = totals[:-1, None] + starts[0]
        for i in range(minimum + 1, width + 1):
            prefix[i] = prefix[i - 1] + odds[i - 1]
            if i >= 2 * minimum and limit > 1:
                prev = _other_materials(prefix[i - minimum, :-1], combine)
                prefix[i, 1:] = combine(prefix[i, 1:], prev + starts[i - minimum])
        history.append((row, odds, columns, prefix, starts, totals))
        # Empty gaps leave the count unchanged. A VOID suffix costs zero.
        totals = totals.copy()
        totals[1:] = combine(totals[1:], combine.reduce(prefix, axis=(0, 2)))

    def choose(scores):
        if viterbi:
            return int(scores.argmax())
        cdf = np.exp(scores - scores.max()).cumsum()
        return int(np.searchsorted(cdf, next(uniforms) * cdf[-1], side="right"))

    count = choose(totals)
    for row, odds, columns, prefix, starts, prior in reversed(history):
        if not count:
            break
        stop = choose(np.append(prefix[:, count - 1].ravel(), prior[count]))
        if stop == len(prefix) * len(columns):
            continue
        i, m = divmod(stop, len(columns))
        while i >= 2 * minimum and count > 1:
            weights = prefix[i - minimum, count - 2] + starts[i - minimum, m]
            weights[m] = prefix[i - 1, count - 1, m] + odds[i - 1, m]
            previous = choose(weights)
            j = i - (1 if previous == m else minimum)
            yield row, j, i, columns[m]
            count -= int(previous != m)
            i, m = j, previous
        yield row, 0, i, columns[m]
        count -= 1


@torch.no_grad()
def duration_endpoint(logits, capacity, candidate_valid, minimum, *, generator=None, viterbi=False,
                      max_layers=None, gaps_per_stack=1):
    """Sample a single-prefix field per gap, conditioning on the minimum run length.

    Input logits already contain the material and VOID temperatures. Candidate
    masks are separate so a padded vocabulary entry can never become legal.
    The small sequential DP runs on CPU in float64, batched over active gaps.
    """
    rows, width, classes = logits.shape
    void = classes - 1
    if type(minimum) is not int or minimum < 1:
        raise ValueError("Minimum layer width must be a positive number of bins.")
    if capacity.shape != (rows,) or candidate_valid.shape != (rows, void):
        raise ValueError("Expected one capacity and candidate mask per gap.")
    if max_layers is not None and (type(max_layers) is not int or max_layers < 0
                                   or type(gaps_per_stack) is not int or gaps_per_stack < 1
                                   or rows % gaps_per_stack):
        raise ValueError("Expected a nonnegative layer cap and complete groups of gaps.")
    lengths = capacity.cpu().numpy()
    if np.any((lengths < 0) | (lengths > width)):
        raise ValueError("Capacity outside endpoint grid.")
    result = np.full((rows, width), void, dtype=np.int64)
    active = np.flatnonzero(lengths >= minimum)
    # One exponential per logit, as for a one-draw categorical sample. Use
    # separate VOID variates for tracing predecessors and material variates
    # for selecting the joint (stop, last material) state.
    noise = None
    if not viterbi:
        noise = torch.empty_like(logits, dtype=torch.float32, memory_format=torch.contiguous_format)
        noise.exponential_(generator=generator)
    if not len(active) or max_layers == 0:
        return torch.from_numpy(result).to(logits.device)

    valid = candidate_valid.cpu().numpy()[active]
    columns = np.flatnonzero(valid.any(axis=0))
    if not len(columns):
        return torch.from_numpy(result).to(logits.device)
    scores = logits.float().cpu().numpy()[active].astype(np.float64)
    odds = scores[:, :, columns] - scores[:, :, void, None]
    legal = valid[:, None, columns] & (np.arange(width)[None, :, None] < lengths[active, None, None])
    odds = np.where(legal, odds, 0.)
    if not np.isfinite(odds).all():
        raise ValueError("Non-finite score for an active duration candidate.")
    prefix, starts = _prefix_scores(odds, valid[:, columns], minimum, viterbi)
    terminal = prefix[1:].swapaxes(0, 1).copy()
    empty = np.zeros(len(active))
    if noise is not None:
        draws = noise.cpu().numpy()[active].astype(np.float64)
        terminal -= np.log(draws[:, :, columns])
        empty -= np.log(draws[:, 0, void])

    for r, row in enumerate(active):
        end = terminal[r, :lengths[row]]
        i, m = np.unravel_index(end.argmax(), end.shape)
        if end[i, m] <= empty[r]:
            continue
        i += 1
        while i >= 2 * minimum:
            # Index m encodes an extension. Other entries begin a new run.
            weights = prefix[i - minimum, r] + starts[i - minimum, r, m]
            weights[m] = prefix[i - 1, r, m] + odds[r, i - 1, m]
            if viterbi:
                previous = weights.argmax()
            else:
                cdf = np.exp(weights - weights.max()).cumsum()
                u = np.exp(-draws[r, i - 1, void])
                previous = np.searchsorted(cdf, u * cdf[-1])
            j = i - (1 if previous == m else minimum)
            result[row, j:i] = columns[m]
            i, m = j, previous
        result[row, :i] = columns[m]
    if max_layers is not None:
        # Keep accepted samples: their law is already conditional on the cap.
        # Redraw rejected stacks exactly, without rejection loops or truncation.
        runs = (result != void) & (result != np.roll(result, 1, axis=1))
        runs[:, 0] = result[:, 0] != void
        counts = runs.reshape(rows // gaps_per_stack, -1).sum(axis=1)
        for stack in np.flatnonzero(counts > max_layers):
            start = stack * gaps_per_stack
            result[start:start + gaps_per_stack] = void
            gaps = []
            for r in np.flatnonzero(active // gaps_per_stack == stack):
                row = active[r]
                keep = valid[r, columns]
                if keep.any():
                    gaps.append((row, odds[r, :lengths[row]][:, keep], columns[keep]))
            uniforms = None
            if not viterbi:
                size = 1 + sum(len(o) + 1 for _, o, _ in gaps)
                uniforms = iter(torch.rand(size, device=logits.device, dtype=torch.float64,
                                           generator=generator).cpu().numpy())
            for row, lo, hi, material in _counted_stack(gaps, minimum, max_layers, viterbi, uniforms):
                result[row, lo:hi] = material
    return torch.from_numpy(result).to(logits.device)
