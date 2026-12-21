"""Numerical, optical and restart checks for the matched pilot."""

import json

import numpy as np
import pytest
import torch
from omegaconf import OmegaConf
from safetensors.torch import save_file

from optollama.data.depth_field import rasterize_stack_to_depth_field
from optollama.model.depth_field_diffusion import DepthFieldModelConfig, build_depth_field_model
from optollama.model.open_vocab_depth_field_dfm import dfm_step_flip_probability
from optollama.stage1.data import Grid
from optollama.stage1.evaluate import checks, evaluate, restore, summarize
from optollama.stage1.process import jump_probability, objective, sample, transition
from optollama.stage1.settings import ROOT, settings
from optollama.stage1.train import train
from scripts.stage1_analysis import frontier, paired
from scripts.stage1_budget import estimate


@pytest.fixture
def model():
    """Create a categorical model independent of material files."""
    return build_depth_field_model(
        DepthFieldModelConfig(
            spectrum_shape=(3, 8),
            depth_bins=8,
            num_materials=3,
            d_model=16,
            n_blocks=1,
            model_type="optollama_depth_windowed_v3",
            timesteps=8,
        )
    )


@pytest.fixture
def toy(tmp_path):
    """Provide constant optical tables and real tokens for isolated tests."""
    tables = tmp_path / "materials"
    tables.mkdir()
    for name, n, k in [("Ag", 0.25, 3), ("SiO2", 1.45, 0), ("EVA", 1.5, 0)]:
        (tables / f"{name}.csv").write_text(f"nm,n,k\n300,{n},{k}\n1700,{n},{k}\n")
    tokens = tmp_path / "tokens.json"
    tokens.write_text(json.dumps(["Ag_10", "SiO2_15", "<EOS>", "<PAD>", "<MSK>"]))
    return [
        f"PATHS.DATA_PATH={tmp_path.as_posix()}",
        f"PATHS.TOKENS_PATH={tokens.as_posix()}",
        "OPTIMIZATION.STEPS=4",
        "OPTIMIZATION.ACCUMULATE=2",
        "OPTIMIZATION.VALIDATE=2",
    ]


def test_oracle_marginals():
    """Propagate exact Bayes posteriors through coarse and fine categorical grids."""
    source = torch.full((3,), 1 / 3, dtype=torch.float64)
    target = source.new_tensor([0.01, 0.22, 0.77])
    for grid in ([7, 6, 5, 4, 3, 2, 1, 0, -1], [7, 4, 0, -1]):
        p = source
        for now, later in zip(grid, grid[1:]):
            noise = ((now + 1) / 8) ** 2
            joint = noise * torch.outer(source, target) + (1 - noise) * torch.diag(target)
            posterior = joint / p[:, None]
            prob = jump_probability(now, later)
            assert 0 < prob <= 1
            if later == now - 1:
                assert prob == dfm_step_flip_probability(7 - now, 8)
            kernel = transition(torch.arange(3), posterior, prob)
            assert (kernel >= 0).all()
            torch.testing.assert_close(kernel.sum(1), torch.ones_like(p))
            generator = (kernel - torch.eye(3)) / prob
            torch.testing.assert_close(generator.sum(1), torch.zeros_like(p))
            assert (generator[~torch.eye(3, dtype=torch.bool)] >= 0).all()
            p = p @ kernel
            q = ((later + 1) / 8) ** 2
            torch.testing.assert_close(p, q * source + (1 - q) * target)
        torch.testing.assert_close(p, target)
    for args in ((1, 1), (0, 1), (0, -2)):
        with pytest.raises(ValueError):
            jump_probability(*args)


def test_conditional_oracle_sampler(model, monkeypatch):
    """Recover two known categorical laws using the actual revisable sampler."""
    target = torch.tensor([[0.05, 0.2, 0.75], [0.7, 0.2, 0.1]])
    labels = torch.arange(4000) % 2
    spectra = labels[:, None, None].float()

    def oracle(x, fields, times):
        prior = target[x[:, 0, 0].long()][:, None, :]
        noise = model.noise_probability(times)[:, None, None]
        likelihood = noise / 3 + (1 - noise) * torch.nn.functional.one_hot(fields, 3)
        return (prior * likelihood).log()

    monkeypatch.setattr(model, "forward", oracle)
    samples = sample(model, "uniform", spectra, 4, torch.Generator().manual_seed(7))
    for label in (0, 1):
        freq = samples[labels == label].flatten().bincount(minlength=3) / samples[labels == label].numel()
        torch.testing.assert_close(freq, target[label], rtol=0, atol=0.015)


def test_masked_mixture_equivalence_and_uniform_source(model):
    """Share mask draws exactly with the IID legacy process, including endpoints."""
    y = torch.zeros(5000, 8, dtype=torch.long)
    t = torch.arange(len(y)) % 8
    for replacement in [0.0, 1.0]:
        corrupted, mask = model.corrupt(y, t, random_replace_prob=replacement, generator=torch.Generator().manual_seed(7))
        draw = torch.rand(y.shape, generator=torch.Generator().manual_seed(7))
        path = draw < (((t.float() + 1) / 8) ** 2)[:, None]
        assert torch.equal(path, mask)
        assert mask[t == 7].all()
        if not replacement:
            assert torch.equal(corrupted, torch.where(path, model.mask_id, y))
        else:
            assert torch.equal(corrupted[~mask], y[~mask])
            freq = corrupted[mask].bincount(minlength=3) / mask.sum()
            torch.testing.assert_close(freq, torch.full((3,), 1 / 3), atol=0.015, rtol=0)


@pytest.mark.parametrize("method", ["masked", "uniform"])
def test_objective_and_sampler(method, model):
    """Verify all-site CE, gradients, evaluation counts and reproducible finite samples."""
    x = torch.randn(4, 3, 8)
    y = torch.randint(3, (4, 8))
    torch.manual_seed(7)
    loss = objective(model, method, x, y, 2)
    torch.manual_seed(7)
    legacy = model.training_loss(x, y, void_id=2, void_loss_weight=1, random_replace_prob=float(method == "uniform"))
    torch.testing.assert_close(loss, torch.nn.functional.cross_entropy(legacy["logits"].transpose(1, 2), y))
    loss.backward()
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())
    assert model.input_embedding.weight.grad.abs().sum() > 0
    calls = []
    hook = model.register_forward_hook(lambda m, args, out: calls.append(int(args[2][0])))
    a = sample(model, method, x, 4, torch.Generator().manual_seed(77))
    hook.remove()
    assert calls == [7, 5, 2, 0]
    assert torch.equal(a, sample(model, method, x, 4, torch.Generator().manual_seed(77)))
    assert a.min() >= 0 and a.max() < 3
    if method == "masked":
        assert torch.equal(a, model.sample(x, steps=4, remask_strategy="random", generator=torch.Generator().manual_seed(77)))
    with pytest.raises(ValueError):
        sample(model, method, x, 1, None)
    with torch.no_grad():
        model.input_embedding.weight.fill_(float("nan"))
    with pytest.raises(FloatingPointError):
        sample(model, method, x, 2, None)


def test_raster_termination_and_legacy(toy):
    """Match original padding, EOS, VOID and strictly restore old state format."""
    g = Grid(settings("tiny", "masked", toy))
    stack = torch.tensor([[0, 3, 4, 1, 2, 0], [2, 1, 3, 3, 3, 3]])
    expected = rasterize_stack_to_depth_field(
        stack, g.names, g.vocab, dz_nm=g.dz, max_thickness_nm=80, eos_idx=2, pad_idx=3, msk_idx=4
    )
    torch.testing.assert_close(g.raster(stack), expected)
    assert g.decode(expected[1]) == []
    assert [r["thickness_nm"] for r in g.decode(expected[0])] == [10, 15]
    with pytest.raises(ValueError):
        g.raster(torch.zeros(1, 9, dtype=torch.long))
    with pytest.raises(ValueError):
        g.decode(torch.tensor([g.vocab.mask_id]))
    original = build_depth_field_model(g.model_config)
    legacy = dict(
        model_state=original.state_dict(),
        extra=dict(model_config=g.model_config.to_dict(), depth_field=dict(vocab=g.vocab.to_dict(), dz_nm=g.dz)),
    )
    restored = restore(legacy, g)
    torch.testing.assert_close(original.state_dict(), restored.state_dict())


def test_constraints_require_same_design():
    """Do not combine a thin candidate and an accurate candidate into success."""
    rules = dict(
        max_mae=0.1,
        min_layer_nm=10,
        max_nm=40,
        allowed_materials=["Ag"],
        max_layers=1,
        min_T=[550, 550, 0.5],
        min_R=[550, 550, 0.2],
        max_robust_mae=0.2,
    )
    rows = []
    for nm, error, m in [(50, 0.05, "Ag"), (30, 0.2, "Ag"), (5, 0.05, "Ge"), (25, 0.05, "Ag")]:
        runs = [dict(material=m, thickness_nm=nm)]
        tests = checks(runs, np.array([[0.3], [0], [0.7]]), np.array([550]), error, 0.12, rules)
        rows.append(dict(runs=runs, mae=error, checks=tests, success=all(tests.values()), prediction=[error]))
    assert not summarize(rows, 3, 4)["success"]
    assert summarize(rows, 4, 4)["success"]
    assert summarize(rows + [rows[-1]], 5, 4)["duplicate_rate"] == pytest.approx(0.2)


@pytest.mark.parametrize("method", ["masked", "uniform"])
def test_resume_and_optics(tmp_path, toy, method):
    """Require bitwise CPU replay through accumulation, validation and sampling."""

    def config(name):
        return settings("tiny", method, toy + [f"PATHS.OUTPUT_PATH={(tmp_path / name).as_posix()}"])

    train(config("a"))
    cfg = config("b")
    train(cfg, stop_after=3)
    history = train(cfg, resume=True)
    assert history[-1]["complete"]
    a, b = [torch.load(tmp_path / name / "last.pt", weights_only=True) for name in ("a", "b")]
    for key in ("model_state", "optimizer_state", "rng"):
        torch.testing.assert_close(a[key], b[key], atol=0, rtol=0)
    ev = OmegaConf.to_container(OmegaConf.load(ROOT / "smoke.yaml"))
    ev.update(targets={}, budgets=[1, 3], held_out=1)
    report = evaluate(tmp_path / "b", ev)
    t = report["targets"][0]
    assert t["budgets"][1]["mae"] <= t["budgets"][0]["mae"]
    assert len(t["candidates"][0]["robustness"]) == 2
    assert t["forward_calls"] == ev["steps"]


def test_overhead():
    """Budget includes warmup, validation, checkpoint, logging and reserve."""
    rows = [
        dict(steps=10, step=10, train_s=20, startup_s=10, validation_s=0, checkpoint_s=0, seconds=30),
        dict(steps=10, step=20, train_s=10, startup_s=0, validation_s=2, checkpoint_s=3, seconds=45, complete=True),
    ]
    assert estimate(rows, 1, validate=10, checkpoint=10, reserve=580, margin=0)["steps"] == 2000
    assert estimate(rows, 1, validate=10, checkpoint=10, reserve=580, margin=0.1)["steps"] == 1800


def test_real_loader_slices(tmp_path, toy):
    """Keep offsets disjoint across shard boundaries and preserve pre-EOS bins."""
    for i in range(2):
        save_file(
            {"spectra": torch.full((2, 3, 281), i, dtype=torch.float16), "thin_films": torch.tensor([[0, 2, 1], [1, 2, 0]])},
            tmp_path / f"{i}.safetensors",
        )
    grid = Grid(settings("local", "masked", toy + [f"PATHS.TEST={tmp_path.as_posix()}"]))
    x, y = grid.subset("TEST", 2, 1)
    assert x[:, 0, 0].tolist() == [0, 1]
    assert (y != grid.vocab.void_id).sum(1).tolist() == [3, 2]


def test_wall_stop(tmp_path, toy, monkeypatch):
    """Stop between updates before timeout and resume with the same horizon."""
    monkeypatch.delenv("SLURM_JOB_END_TIME", raising=False)
    cfg = settings("tiny", "uniform", toy + [f"PATHS.OUTPUT_PATH={tmp_path.as_posix()}/timed", "OPTIMIZATION.HOURS=0.0000001"])
    h = train(cfg)
    assert h[-1]["step"] == 1 and not h[-1]["complete"]
    state = torch.load(tmp_path / "timed" / "last.pt", weights_only=True)
    assert state["step"] == 1 and state["optimizer_state"]["state"]
    assert train(cfg, resume=True)[-1]["step"] == 2


def test_paired_statistics():
    """Preserve method pairing and exclude invalid designs on the frontier."""
    stats = paired(np.full((2, 4), 0.25))
    assert stats["ci95"] == [0.25, 0.25]
    assert frontier(
        [dict(nm=nm, mae=mae, checks={"valid": nm > 0}) for nm, mae in [(0, 0), (1, 0.5), (2, 0.6), (3, 0.1), (5, 0.1)]]
    ) == [1, 3]


@pytest.mark.parametrize("method", ["masked", "uniform"])
def test_conditional_overfit(toy, tmp_path, method):
    """Learn two optically different constant fields and recover them from noise."""
    cfg = settings(
        "overfit",
        method,
        toy
        + [
            f"PATHS.OUTPUT_PATH={tmp_path.as_posix()}/fit",
            "OPTIMIZATION.STEPS=60",
            "OPTIMIZATION.VALIDATE=30",
            "OPTIMIZATION.ACCUMULATE=1",
        ],
    )
    h = train(cfg)
    assert h[-1]["val_bin_accuracy"] > 0.95
    assert h[-1]["train_loss"] < h[0]["train_loss"] * 0.1
