from pathlib import Path

import pytest
import torch
import yaml

from optollama.model.anchored_structure import continuity_loss, corrupt_visible, validate_structure
from scripts.anchored_design import check_structural_source
from scripts.benchmark_anchored_temperatures import evaluate_raw, raw_metrics

ROOT = Path(__file__).resolve().parents[1]
CONF = yaml.safe_load((ROOT / "configs/anchored_depth_field_05.yaml").read_text())
SETTINGS = CONF["structural_training"]


def test_source_config_and_checks():
    parent = yaml.safe_load((ROOT / "configs/anchored_depth_field_04.yaml").read_text())
    state = dict(config=parent, epoch=1, batch_index=0, samples_seen=5_000_000)
    check_structural_source(state, CONF)
    for change in (dict(epoch=2), dict(batch_index=1), dict(samples_seen=42), dict(config=CONF)):
        with pytest.raises(ValueError):
            check_structural_source(state | change, CONF)
    validate_structure(SETTINGS)
    with pytest.raises(ValueError):
        validate_structure(SETTINGS | {"corruption_mix": [0., 0., 0., .9]})


def test_continuity_class_balance_and_exclusions():
    # Two equal pairs at P(same)=.82 and one interface at P(same)=.5
    labels = torch.tensor([[[0, 0, 0, 1, 2], [1, 2, 2, 2, 2]]])
    p = torch.tensor([.9, .9, .9, .5, .2]).expand_as(labels)
    logits = torch.stack([p, 1 - p, torch.ones_like(p)], -1).log().requires_grad_()
    loss = continuity_loss(logits, labels, labels != 2)
    torch.testing.assert_close(loss, -torch.tensor([.82, .5]).log().mean())
    loss.backward()
    assert logits.grad[..., :-1].abs().sum() > 0
    assert not logits.grad[..., -1].any() and not logits.grad[:, 1].any()
    assert not logits.grad[labels == 2].any()
    assert continuity_loss(logits, labels, labels < 0).item() == 0
    assert continuity_loss(logits[..., :1, :], labels[..., :1], labels[..., :1] != 2).item() == 0


@pytest.mark.parametrize("mode", range(4))
def test_visible_defects_preserve_hidden_bins_gaps_and_candidate_bank(mode):
    settings = dict(SETTINGS, corruption_mix=[float(i == mode) for i in range(4)])
    x = torch.tensor([[[0] * 8 + [1] * 8 + [4, 3], [3] * 18]]).repeat(64, 1, 1)
    occupied = x != 3
    candidates = torch.tensor([[True, True, False]]).expand(64, -1)

    def apply(t, bank=candidates):
        return corrupt_visible(x, occupied, bank, torch.full((64,), t), settings,
                               torch.Generator().manual_seed(7))

    y = apply(.4)
    assert torch.equal(y, apply(.4))
    assert torch.equal(x, apply(0.)) and torch.equal(x, apply(1.))
    assert torch.equal(y[:, 1], x[:, 1]) and torch.equal(y[:, 0, 16:], x[:, 0, 16:])
    assert (y[:, 0, :16] < 2).all()
    for delta in (x != y)[:, 0]:
        edits = delta.nonzero().flatten().tolist()
        if mode == 0:
            assert not edits
            continue
        assert edits == list(range(edits[0], edits[-1] + 1))
        if mode == 3:
            assert 1 <= len(edits) <= 4 and (edits[-1] == 7 or edits[0] == 8)
        else:
            assert len(edits) in ((1,) if mode == 1 else (2, 3))
            assert not {0, 7, 8, 15}.intersection(edits)
    if mode in (1, 2):
        single = x.clone().masked_fill(x == 1, 0)
        only = candidates.clone()
        only[:, 1] = False
        assert torch.equal(single, corrupt_visible(single, occupied, only, torch.full((64,), .5), settings, None))


def test_raw_scoring_does_not_repair_or_count_invalid_optical_passes(monkeypatch):
    from scripts import benchmark_anchored_temperatures as bench
    from optollama.data.anchored_design import load_recipe

    recipe = load_recipe(ROOT / "configs/anchored_depth_field_example.yaml")
    monkeypatch.setattr(bench, "unpack_recipe", lambda *args: recipe)
    empty = ((),) * (1 + len(recipe.anchors))
    gap = next(i for i in range(len(empty)) if i not in recipe.closed_gaps)
    thin = list(empty)
    thin[gap] = ((recipe.candidates[0], 5.),)
    monkeypatch.setattr(bench, "score_design", lambda r, d: dict(layers=sum(map(len, d)), passed=True,
                                                               target_mae=.1, rank=(False, 0, .1), design=d))
    brief = dict(id="test", family="filter", min_nm=20, max_layers=5)
    row = evaluate_raw({}, brief, dict(designs=[empty, tuple(thin)], seconds=0., hint_bins=[1, 2]), 2)
    assert row["result"]["draws"][1]["design"] == tuple(thin)
    assert row["result"]["generation"]["hint_bins"] == [1, 2]
    metrics = raw_metrics([row])
    assert metrics["optical_passes"] == 1 and metrics["valid_nonempty_passes"] == 0
    assert metrics["single_bins"] == metrics["too_thin"] == 1
    assert metrics["valid_nonempty_target_mae"] is None
