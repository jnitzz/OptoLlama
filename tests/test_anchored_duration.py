from collections import Counter
from itertools import groupby, product

import numpy as np
import pytest
import torch

from optollama.model.anchored_duration import _prefix_scores, duration_endpoint, structured_step


def legal(path, minimum):
    stop = path.index(2) if 2 in path else len(path)
    return (all(x == 2 for x in path[stop:])
            and all(len(list(group)) >= minimum for _, group in groupby(path[:stop])))


@pytest.mark.parametrize("minimum", [1, 2, 4])
def test_duration_against_enumeration(minimum):
    scores = torch.randn(6, 3, generator=torch.Generator().manual_seed(7)) * .45
    valid = torch.ones(1, 2, dtype=torch.bool)
    paths = [p for p in product(range(3), repeat=6) if legal(p, minimum)]
    logp = torch.stack([scores[range(6), p].sum() for p in paths])
    odds = (scores[:, :2] - scores[:, 2:]).double().numpy()[None]
    mass, _ = _prefix_scores(odds, valid.numpy(), minimum, False)
    assert np.logaddexp.reduce(mass.ravel(), initial=0.) == pytest.approx(
        (logp.logsumexp(0) - scores[:, 2].sum()).item(), abs=1e-6)
    best = duration_endpoint(scores[None], torch.tensor([6]), valid, minimum, viterbi=True)
    assert tuple(best[0].tolist()) == paths[logp.argmax()]
    n = 8000
    draws = duration_endpoint(scores.expand(n, -1, -1), torch.full((n,), 6), valid.expand(n, -1),
                              minimum, generator=torch.Generator().manual_seed(4))
    histogram = Counter(map(tuple, draws.tolist()))
    assert set(histogram) <= set(paths)
    for path, prob in zip(paths, logp.softmax(0).tolist()):
        assert abs(histogram[path] / n - prob) < 6 * (prob * (1 - prob) / n) ** .5 + .001


def test_duration_masks_padding_and_long_fields():
    logits = torch.zeros(6, 2000, 3)
    logits[:, :, 2] = -1e4
    mask = torch.tensor([[False, True], [True, False]] * 3)
    cap = torch.tensor([0, 3, 4, 13, 69, 2000])
    for viterbi in [False, True]:
        fields = duration_endpoint(logits, cap, mask, 4, viterbi=viterbi)
        for i, n in enumerate(cap.tolist()):
            stop = n if n >= 4 else 0
            assert fields[i, :stop].eq(1 - i % 2).all()
            assert fields[i, stop:].eq(2).all()
    with pytest.raises(ValueError):
        duration_endpoint(logits, cap, mask, 0)


def test_stage_one_steps():
    for mode, expected in [('control', []), ('final', [16]), ('early-final', [*range(1, 9), 16]),
                           ('all', list(range(1, 17)))]:
        assert [i + 1 for i in range(16) if structured_step(mode, i, 16)] == expected


@pytest.mark.parametrize("minimum,limit", [(1, 2), (2, 1)])
def test_joint_count_against_enumeration(minimum, limit):
    logits = torch.randn(2, 3, 3, generator=torch.Generator().manual_seed(7)) * .7
    logits[:, :, 2] -= .8
    paths = [p for p in product(range(3), repeat=3) if legal(p, minimum)]
    pairs = [a + b for a, b in product(paths, repeat=2)
             if sum(m != 2 for p in (a, b) for m, _ in groupby(p)) <= limit]
    logp = torch.stack([logits.reshape(6, 3)[range(6), p].sum() for p in pairs])

    def sample(n, best=False):
        return duration_endpoint(logits.repeat(n, 1, 1), torch.full((2*n,), 3),
                                 torch.ones(2*n, 2, dtype=torch.bool), minimum,
                                 max_layers=limit, gaps_per_stack=2, viterbi=best,
                                 generator=torch.Generator().manual_seed(33)).reshape(n, 6)

    assert tuple(sample(1, True)[0].tolist()) == pairs[logp.argmax()]
    assert torch.equal(sample(32), sample(32))
    n = 5000
    histogram = Counter(map(tuple, sample(n).tolist()))
    assert set(histogram) <= set(pairs)
    for pair, prob in zip(pairs, logp.softmax(0).tolist()):
        assert abs(histogram[pair] / n - prob) < 6 * (prob * (1 - prob) / n) ** .5 + .001


def test_cap_is_shared_across_gaps_not_stacks():
    logits = torch.zeros(6, 8, 3)
    logits[:, :, 0] = torch.tensor([2., 9., 7., 8., 4., 1.])[:, None]
    logits[:, :, 1] = 50.  # Unavailable material.
    valid = torch.tensor([[True, False]] * 6)
    lengths = torch.tensor([8, 3, 7, 5, 0, 8])

    def decode(limit):
        return duration_endpoint(logits, lengths, valid, 4, max_layers=limit,
                                 gaps_per_stack=3, viterbi=True)

    assert (decode(1) == 0).sum(1).tolist() == [0, 0, 7, 5, 0, 0]
    assert decode(0).eq(2).all()
    assert torch.equal(decode(2), decode(None))
    with pytest.raises(ValueError):
        decode(-1)
