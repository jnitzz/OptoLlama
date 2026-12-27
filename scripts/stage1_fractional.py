"""Evaluation-only, unrounded time coordinates for existing Stage 1 checkpoints."""

import torch

from optollama.model.depth_field_diffusion import depth_field_corruption_mask
from optollama.stage1.process import jump_probability


def time_grid(timesteps, steps):
    """Keep both trained endpoints. The clean state at -1 needs no model call."""
    if timesteps < 2 or steps < 2:
        raise ValueError("Fractional sampling requires at least two times and two calls")
    times = torch.linspace(timesteps - 1, 0, steps, dtype=torch.float32, device="cpu")
    if not (times[:-1] > times[1:]).all():
        raise ValueError("Sampling grid exceeds float32 time resolution")
    return times


@torch.no_grad()
def sample(model, method, spectra, steps, generator):
    """Use Stage 1 endpoint draws and the original quadratic schedule between training times."""
    model.eval()
    times = time_grid(model.timesteps, steps)
    device = spectra.device
    shape = (len(spectra), model.depth_bins)
    if method == "masked":
        fields = torch.full(shape, model.mask_id, dtype=torch.long, device=device)
        fractions = model.noise_probability(times).tolist()
    elif method == "uniform":
        fields = torch.randint(model.num_materials, shape, device=device, generator=generator)
    else:
        raise ValueError(method)

    # Keep interval calculations on the host and pass unrounded float32 times to the network.
    clock = times.tolist() + [-1.0]
    for i, (now, later) in enumerate(zip(clock, clock[1:])):
        t = torch.full((len(spectra),), now, dtype=torch.float32, device=device)
        logits = model(spectra, fields, t)
        endpoint, _, repaired = model._sample_logits(logits, temperature=1.0, top_k=0, deterministic=False, generator=generator)
        if repaired.item():
            raise FloatingPointError(f"Invalid {method} logits at fractional step {i + 1}")
        if method == "uniform":
            update = torch.rand(shape, device=device, generator=generator) < jump_probability(now, later)
            fields = torch.where(update, endpoint, fields)
        else:
            fields = endpoint
            # Preserve the legacy random sampler's skip for less than half an expected masked bin.
            if later >= 0 and round(fractions[i + 1] * model.depth_bins) > 0:
                probs = torch.full((len(spectra),), fractions[i + 1], device=device)
                mask = depth_field_corruption_mask(fields, probs, generator=generator)
                fields = torch.where(mask, model.mask_id, fields)
    return fields
