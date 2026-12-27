from argparse import Namespace
from itertools import groupby, product
from pathlib import Path

import pytest
import torch
import yaml

from optollama.data.anchored_design_shards import build_task, finalize, generation_settings, make_plan
from optollama.model.anchored_legality import (
    boundary_loss, feasible_references, legal_log_mass, structured_loss, training_limits,
)
from scripts.anchored_design import build, checkpoint_identity, read_checkpoint, train


ROOT = Path(__file__).resolve().parents[1]


def config(number):
    return yaml.safe_load((ROOT / f"configs/anchored_depth_field_{number:02}.yaml").read_text())


@pytest.mark.parametrize("minimum, cap", [(1, 2), (2, 1), (2, 3), (5, 2)])
def test_joint_probability_and_gradient(minimum, cap):
    logits = torch.randn(1, 2, 4, 4, generator=torch.Generator().manual_seed(7), requires_grad=True)
    candidates = torch.tensor([[True, True, False]])
    actual = legal_log_mass(logits, torch.tensor([[4, 2]]), candidates, minimum, torch.tensor([cap]), 3)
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
            if len(runs) <= cap and all(n >= minimum for n in runs):
                values.append(logp[0, range(4), path[:4]].sum() + logp[1, range(2), path[4:]].sum())
    expected = torch.stack(values).logsumexp(0)
    torch.testing.assert_close(actual[0], expected)
    torch.testing.assert_close(torch.autograd.grad(actual.sum(), logits)[0],
                               torch.autograd.grad(expected, logits)[0])


def test_feasible_targets_and_empty_subset():
    labels = torch.tensor([[[0, 0, 1, 1]], [[0, 1, 1, 2]], [[0, 2, 0, 2]], [[2, 2, 2, 2]]])
    assert feasible_references(labels, labels != 2, 2, torch.tensor([2, 2, 2, 2])).tolist() == [
        True, False, False, True]
    cfg = config(6)["legality"] | {"minimum_bins": 2, "layer_caps": [1]}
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
    conf["legality"].update(source_epoch=2, minimum_bins=1, layer_caps=[12], condition_dropout=0.)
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
