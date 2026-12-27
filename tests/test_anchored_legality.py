from argparse import Namespace
from itertools import groupby, product
from pathlib import Path

import pytest
import torch
import yaml
from torch.nn import functional as F

from optollama.data.anchored_design_shards import build_task, finalize, generation_settings, make_plan
from optollama.model.anchored_legality import (
    boundary_loss, feasible_references, legal_log_mass, structured_loss, training_limits, validate_legality,
)
from scripts.anchored_design import build, checkpoint_identity, read_checkpoint, train


ROOT = Path(__file__).resolve().parents[1]


def config(number):
    return yaml.safe_load((ROOT / f"configs/anchored_depth_field_{number:02}.yaml").read_text())


@pytest.mark.parametrize("minimum, cap", [(1, 2), (2, 1), (2, 3), (5, 2),
                                         (1, None), (2, None), (3, None), (5, None)])
def test_joint_probability_and_gradient(minimum, cap):
    logits = torch.randn(1, 2, 4, 4, generator=torch.Generator().manual_seed(7), requires_grad=True)
    candidates = torch.tensor([[True, True, False]])
    actual = legal_log_mass(logits, torch.tensor([[4, 2]]), candidates, minimum, torch.tensor([cap or -1]),
                            3 if cap else None)
    logp = logits[0, :, :, [0, 1, 3]].log_softmax(-1)
    values = []
    for path in product(range(3), repeat=6):
        runs = []
        for gap in (path[:4], path[4:]):
            stop = gap.index(2) if 2 in gap else len(gap)
            if any(x != 2 for x in gap[stop:]):
                break
            runs.extend(len(list(g)) for _, g in groupby(gap[:stop]))
        else:
            if (cap is None or len(runs) <= cap) and all(n >= minimum for n in runs):
                values.append(logp[0, range(4), path[:4]].sum() + logp[1, range(2), path[4:]].sum())
    expected = torch.stack(values).logsumexp(0)
    torch.testing.assert_close(actual[0], expected)
    torch.testing.assert_close(torch.autograd.grad(actual.sum(), logits)[0],
                               torch.autograd.grad(expected, logits)[0])


def test_feasible_targets_and_empty_subset():
    labels = torch.tensor([[[0, 0, 1, 1]], [[0, 1, 1, 2]], [[0, 2, 0, 2]], [[2, 2, 2, 2]]])
    assert feasible_references(labels, labels != 2, 2, torch.tensor([2, 2, 2, 2])).tolist() == [
        True, False, False, True]
    cfg = config(6)["legality"] | {"minimum_bins": [2], "layer_caps": [1], "layer_cap_probs": [1.]}
    capacity = torch.tensor([[4], [4], [4], [0]])
    limits = training_limits(labels, labels != 2, capacity, capacity[:, 0], cfg, None)
    assert not limits[0].any() and not limits[2].any()
    logits = torch.randn(4, 1, 4, 3, requires_grad=True)
    loss = structured_loss(logits, capacity, torch.ones(4, 2, dtype=torch.bool), limits, cfg)
    loss.backward()
    assert loss.item() == 0 and not logits.grad.any()
    edges = torch.zeros(4, 1, 3, requires_grad=True)
    boundary_loss(edges, labels, labels != 2).backward()
    assert edges.grad[0, 0, 0] > 0 and edges.grad[0, 0, 1] < 0
    assert not edges.grad[2:].any()


def test_training_mixture_and_condition_dropout():
    settings = config(6)["legality"] | {"condition_dropout": 0.}
    validate_legality(settings)
    labels = torch.zeros(20000, 1, 6, dtype=torch.long)
    length = torch.full((len(labels),), 6)

    def draw(cfg):
        return training_limits(labels, labels == 0, length[:, None], length, cfg, torch.Generator().manual_seed(7))

    result = draw(settings)
    assert all(torch.equal(x, y) for x, y in zip(result, draw(settings)))
    assert result.eligible.all()
    assert (result.features[:, 0] == result.minimum).all()
    assert (result.features[:, 1] == result.caps).all()
    dropped = draw(settings | {"condition_dropout": .25})
    assert torch.equal(dropped.caps, result.caps)
    assert dropped.features.eq(0).all(1).float().mean().item() == pytest.approx(.25, abs=.015)
    for cap, p in zip([3, 5, 6, 10, 16, 24, -1], [.1, .1, .1, .15, .15, .1, .3]):
        assert (result.caps == cap).float().mean().item() == pytest.approx(p, abs=.012)
    for width in range(2, 7):
        assert (result.minimum == width).float().mean().item() == pytest.approx(.2, abs=.012)
        assert ((result.caps == -1) & (result.minimum == width)).any()
    for key, bad in [("minimum_bins", [0]), ("layer_caps", [False]), ("layer_cap_probs", [1.]),
                     ("layer_cap_probs", [0.] * 7), ("layer_cap_probs", [-.2] + [.2] * 6)]:
        with pytest.raises(ValueError):
            validate_legality(settings | {key: bad})
    legacy = settings | {"minimum_bins": 4, "layer_caps": [5, 6]}
    legacy.pop("layer_cap_probs")
    validate_legality(legacy)
    assert draw(legacy).minimum.eq(4).all()


def test_unrestricted_allows_more_than_24_but_not_short_layers():
    labels = (torch.arange(60) // 2 % 2).reshape(1, 1, -1).expand(3, -1, -1)
    caps = torch.tensor([24, -1, -1])
    assert feasible_references(labels, labels >= 0, torch.tensor([2, 2, 3]), caps).tolist() == [False, True, False]
    logits = (F.one_hot(labels[:1], 3).float() * 18).requires_grad_()
    args = (logits, torch.tensor([[60]]), torch.tensor([[True, True]]), 2)
    allowed = legal_log_mass(*args, caps[1:2], None)
    restricted = legal_log_mass(*args, caps[:1], 24)
    assert allowed.item() > -.001 and restricted.item() < -10.
    allowed.sum().backward()
    assert torch.isfinite(logits.grad).all()


def test_grouped_loss_ignores_padding_and_ineligible_rows():
    cfg = config(6)["legality"] | {"batch_fraction": 1.}
    labels = torch.zeros(32, 2, 12, dtype=torch.long)
    capacity = torch.tensor([[12, 9]] * 32)
    budget = capacity.sum(1)
    budget[0] = 1000
    labels[:, 1, 9:] = 2
    limits = training_limits(labels, labels != 2, capacity, budget, cfg, torch.Generator().manual_seed(3))
    assert (limits.caps == -1).any() and (limits.caps > 0).any()
    logits = torch.randn(32, 2, 12, 3, requires_grad=True)
    mask = torch.ones(32, 2, dtype=torch.bool)
    actual = structured_loss(logits, capacity, mask, limits, cfg)
    expected = []
    for i in range(1, len(labels)):
        cap = int(limits.caps[i])
        expected.append(legal_log_mass(logits[i:i+1], capacity[i:i+1], mask[i:i+1],
                                       int(limits.minimum[i]), limits.caps[i:i+1], cap if cap > 0 else None))
    torch.testing.assert_close(actual, -torch.cat(expected).sum() / capacity[1:].sum())
    actual.backward()
    assert torch.isfinite(logits.grad).all() and not logits.grad[0].any()
    assert not logits.grad[:, 1, 9:].any()


def test_single_candidate_and_extreme_logits():
    scores = torch.randn(2, 3, 60, 5, generator=torch.Generator().manual_seed(8)) * 30
    scores.requires_grad_()
    p = legal_log_mass(scores, torch.tensor([[60, 17, 0], [1, 3, 40]]),
                       torch.tensor([[True, False, False, False], [True]*4]), 4, torch.tensor([5, 6]), 6)
    p.sum().backward()
    assert (p <= 0).all() and torch.isfinite(scores.grad).all()
    assert not scores.grad[0, :, :, 1:4].any()


def test_06_sharded_fork_and_resume(tmp_path):
    pytest.importorskip("tmm")
    conf = config(6)
    assert generation_settings(conf) == generation_settings(config(5))
    assert {k: v for k, v in conf.items() if k != "legality"} == config(5)
    conf.pop("design_data")
    conf["pilot"].update(train_examples=4, val_examples=2, wavelength_points=12, diverse=False)
    conf["model"].update(d_model=32, n_blocks=1, n_heads=4, spectrum_encoder_blocks=1,
                         spectrum_encoder_heads=4, depth_bins=128, spectrum_shape=[2, 12])
    conf["training"].update(bf16=False, warmup_samples=2)
    conf["legality"].update(source_epoch=2, minimum_bins=[1, 2], layer_caps=[12, None],
                            layer_cap_probs=[.5, .5], condition_dropout=0.)
    parent = {k: v for k, v in conf.items() if k != "legality"}
    grandparent = {k: v for k, v in parent.items() if k != "structural_training"}
    grandparent["training"] = dict(grandparent["training"], from_scratch=True)
    data = tmp_path / "shards"
    plan = make_plan(data, conf, 4, 2, 4)
    for task in plan["tasks"]:
        build_task(data, task["id"], 1)
    finalize(data)

    def run(name, cfg, epochs, fork=None, resume=None, stop=None):
        path = tmp_path / (name + ".yaml")
        path.write_text(yaml.safe_dump(cfg))
        out = tmp_path / name
        train(Namespace(config=path, epochs=epochs, data=data, batch_size=2, save_every=1, device="cpu",
                        out=out, fork_from=fork, resume=resume, max_steps=stop))
        return out / "progress.pt"

    base = run("04", grandparent, 1)
    source = run("05", parent, 2, fork=base)
    with pytest.raises(ValueError, match="pinned"):
        run("bad", conf, 3, fork=source)
    conf["legality"]["parent_sha256"] = checkpoint_identity(source)[1]
    direct = read_checkpoint(run("06", conf, 3, fork=source))
    step = run("split", conf, 3, fork=source, stop=5)
    resumed = read_checkpoint(run("split", conf, 3, resume=step))
    assert direct["history"] == resumed["history"]
    assert direct["history"][-1]["lr"] == 1.e-5
    assert direct["history"][-1]["train"]["structured_fraction"] > 0
    assert direct["model"]["boundary_head.weight"].abs().sum() > 0
    assert direct["model"]["limit_embedding.weight"].abs().sum() > 0
    assert all(torch.equal(value, resumed["model"][k]) for k, value in direct["model"].items())
    build(resumed["config"]).load_state_dict(resumed["model"])
