"""Endpoint-prediction discrete flow and legacy masked reference."""

import torch

from optollama.model.depth_field_diffusion import DepthFieldDiffusion

# The legacy constant replacement policy draws uniformly over all clean
# classes (including VOID). Both extremes consume the same training RNG.
SOURCE = {"masked": 0.0, "uniform": 1.0}


def objective(model: DepthFieldDiffusion, method, spectra, fields, void_id):
    """Match integer time draws, quadratic path, and unweighted all-site CE."""
    return model.training_loss(spectra, fields, void_id=void_id, void_loss_weight=1.0, random_replace_prob=SOURCE[method])["loss"]


def jump_probability(current: int, following: int) -> float:
    """Integrate the quadratic mixture hazard on one grid interval (-1 is clean)."""
    if not -1 <= following < current:
        raise ValueError("Require strictly decreasing time to the clean endpoint.")
    return 1 - ((following + 1) / (current + 1)) ** 2


def transition(current, posterior, probability):
    """Return one normalized marginal kernel for diagnostics and oracle tests."""
    if not 0 <= probability <= 1:
        raise ValueError("Invalid jump probability")
    return (posterior * probability).scatter_add(-1, current[..., None], posterior.new_full((*current.shape, 1), 1 - probability))


@torch.no_grad()
def sample(model: DepthFieldDiffusion, method, spectra, steps, generator):
    """Draw fields with exactly steps forward calls and a shared discrete clock."""
    if not 2 <= steps <= model.timesteps:
        raise ValueError("Use 2..timesteps evaluations to avoid repeated or appended steps")
    model.eval()
    if method == "masked":
        fields = model.sample(spectra, steps=steps, remask_strategy="random", generator=generator)
        if model._last_sampling_nonfinite_positions:
            raise FloatingPointError("Invalid masked logits")
        return fields
    if method != "uniform":
        raise ValueError(method)
    device = spectra.device
    fields = torch.randint(model.num_materials, (len(spectra), model.depth_bins), device=device, generator=generator)
    times = torch.linspace(model.timesteps - 1, 0, steps, device=device).round().long().tolist() + [-1]
    for now, later in zip(times, times[1:]):
        logits = model(spectra, fields, torch.full((len(fields),), now, device=device))
        endpoint, _, repaired = model._sample_logits(logits, temperature=1.0, top_k=0, deterministic=False, generator=generator)
        if repaired.item():
            raise FloatingPointError("Invalid flow logits")
        # Sample the kernel without allocating another [B,D,K] tensor.
        update = torch.rand(fields.shape, device=device, generator=generator) < jump_probability(now, later)
        fields = torch.where(update, endpoint, fields)
    return fields
