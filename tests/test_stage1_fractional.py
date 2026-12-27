"""Verify the unrounded Stage 1 sampler independently of the HPC data."""

import pytest
import torch

from jobscripts.stage1.heldout1000 import sampling_plan
from optollama.model.depth_field_diffusion import DepthFieldModelConfig, build_depth_field_model
from optollama.stage1.process import jump_probability
from optollama.stage1.process import sample as legacy_sample
from scripts.stage1_fractional import sample, time_grid


@pytest.fixture
def model():
    """Use the same time embedding and depth backbone as the pilot."""
    return build_depth_field_model(
        DepthFieldModelConfig(
            spectrum_shape=(3, 8),
            depth_bins=32,
            num_materials=3,
            d_model=16,
            n_blocks=1,
            model_type="optollama_depth_windowed_v3",
            timesteps=8,
        )
    )


@pytest.mark.parametrize("steps", [256, 512, 1024])
def test_grid(steps):
    """Cover the trained domain once and finish with an exact clean jump."""
    times = time_grid(200, steps)
    assert len(times) == steps and times[0] == 199 and times[-1] == 0
    assert (times[:-1] > times[1:]).all()
    assert (times != times.round()).any()
    remaining = 1.0
    clock = times.tolist() + [-1.0]
    for now, later in zip(clock, clock[1:]):
        p = jump_probability(now, later)
        assert 0 < p <= 1
        remaining *= 1 - p
        assert remaining == pytest.approx(((later + 1) / 200) ** 2)
    assert remaining == 0


@pytest.mark.parametrize("method", ["masked", "uniform"])
def test_full_grid_and_interpolation(method, model):
    """Recover the legacy trajectory and RNG state, then exercise fractional inputs."""
    x = torch.randn(2, 3, 8)
    a, b = [torch.Generator().manual_seed(7) for _ in range(2)]
    expected = legacy_sample(model, method, x, model.timesteps, a)
    assert torch.equal(sample(model, method, x, model.timesteps, b), expected)
    assert torch.equal(a.get_state(), b.get_state())

    calls = []
    hook = model.time_embedding.register_forward_pre_hook(lambda module, args: calls.append(args[0].clone()))
    fields = sample(model, method, x, 19, torch.Generator().manual_seed(3))
    hook.remove()
    assert torch.equal(torch.stack(calls), time_grid(8, 19)[:, None].expand(-1, 2))
    assert fields.shape == (2, 32) and 0 <= fields.min() and fields.max() < 3
    assert torch.equal(fields, sample(model, method, x, 19, torch.Generator().manual_seed(3)))
    with pytest.raises(ValueError):
        sample(model, method, x, 1, None)
    with torch.no_grad():
        model.input_embedding.weight.fill_(float("nan"))
    with pytest.raises(FloatingPointError):
        sample(model, method, x, 19, None)


def test_separate_outputs(tmp_path):
    """An interpolated sweep cannot overwrite the rounded baseline even at equal calls."""
    legacy = sampling_plan(tmp_path, 42, {}, [32, 128])
    frac = sampling_plan(tmp_path, 42, {}, [32, 128, 1024], fractional=True)
    assert [path.name for _, path in legacy] == ["eval-heldout1000-step42.json", "eval-heldout1000-sampling128-step42.json"]
    assert len({path for _, path in legacy + frac}) == 5
    assert frac[-1][1].name == "eval-heldout1000-fractional1024-step42.json"
