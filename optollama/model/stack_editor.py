"""Proposal-conditioned edits on an ordered 5 nm material stack."""

from __future__ import annotations

import math
from collections.abc import Sequence

import torch
import torch.nn.functional as functional
from torch import nn

from .open_layer_flow import (
    MaterialCurveEncoder,
    OpenLayerDecoderBlock,
    OpenLayerFlowConfig,
    TargetQueryEncoder,
    WavelengthFeatures,
)

KEEP, DELETE, RELABEL = range(3)
Stack = tuple[tuple[int, int], ...]


def compact_stack(stack: Stack) -> Stack:
    """Drop zero-thickness slots and merge adjacent identical materials."""
    out: list[tuple[int, int]] = []
    for mat, bins in stack:
        if bins:
            if out and out[-1][0] == mat:
                bins += out.pop()[1]
            out.append((mat, bins))
    return tuple(out)


def decode_edits(stack: Stack, actions: Sequence[int], labels: Sequence[int], deltas: Sequence[float], cap: int) -> Stack:
    """Apply aligned edits and round to positive integer bins under the cap."""
    wanted = [
        (int(label) if action == RELABEL else mat, max(1.0, bins + float(delta)))
        for (mat, bins), action, label, delta in zip(stack, actions, labels, deltas, strict=True)
        if action != DELETE
    ]
    if not wanted:
        return ()
    budget = cap - len(wanted)
    if budget < 0:
        raise ValueError("More surviving layers than the depth cap.")
    extra = [bins - 1 for _, bins in wanted]
    scale = min(1.0, budget / sum(extra)) if sum(extra) else 1.0
    extra = [x * scale for x in extra]
    rounded = [math.floor(x) for x in extra]
    remainder = min(budget, round(sum(extra))) - sum(rounded)
    for i in sorted(range(len(wanted)), key=lambda i: extra[i] - rounded[i], reverse=True)[:remainder]:
        rounded[i] += 1
    return compact_stack(tuple((mat, bins + 1) for (mat, _), bins in zip(wanted, rounded, strict=True)))


class StackEditor(nn.Module):
    """Read the entire proposal and predict aligned actions, labels, and residual depths."""

    def __init__(self, *, width: int = 128, blocks: int = 3, heads: int = 4, cap: int = 2000, delta_scale: float = 10.0) -> None:
        super().__init__()
        self.cap = cap
        self.delta_scale = delta_scale
        config = OpenLayerFlowConfig(
            target_channels=3,
            d_model=width,
            n_heads=heads,
            n_blocks=blocks,
            ffn_multiplier=2.0,
            query_encoder_blocks=1,
            dropout=0.0,
            adaln_zero=False,
        )
        coordinates = WavelengthFeatures(config.wavelength_scale_nm, config.wavelength_fourier_bands)
        self.target = TargetQueryEncoder(config, coordinates)
        self.material = MaterialCurveEncoder(config, coordinates)
        self.geometry = nn.Sequential(nn.Linear(4, width), nn.SiLU(), nn.Linear(width, width))
        self.optical = nn.Linear(3, width)
        self.blocks = nn.ModuleList(OpenLayerDecoderBlock(config) for _ in range(blocks))
        self.norm = nn.LayerNorm(width)
        self.actions = nn.Linear(width, 3)
        self.pointer = nn.Linear(width, width)
        self.delta = nn.Linear(width, 1)
        nn.init.zeros_(self.delta.weight)
        nn.init.zeros_(self.delta.bias)
        with torch.no_grad():
            self.actions.bias[KEEP] = 1.0

    def forward(
        self,
        material_ids: torch.Tensor,
        bins: torch.Tensor,
        mask: torch.Tensor,
        spectrum: torch.Tensor,
        wavelengths: torch.Tensor,
        nk: torch.Tensor,
        optical: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return action logits, candidate-local material logits, and scaled deltas."""
        query_mask = torch.ones_like(wavelengths, dtype=torch.bool)
        bank_mask = torch.ones(nk.shape[:2], dtype=torch.bool, device=nk.device)
        bank = self.material(wavelengths, nk, query_mask, bank_mask)
        spectral = self.target(wavelengths, spectrum, query_mask)
        before = bins.cumsum(1) - bins
        after = before + bins
        position = mask.cumsum(1) / mask.sum(1, keepdim=True).clamp_min(1)
        geometry = torch.stack((torch.log1p(bins) / math.log1p(self.cap), before / self.cap, after / self.cap, position), dim=-1)
        x = bank.gather(1, material_ids[..., None].expand(-1, -1, bank.size(-1))) + self.geometry(geometry)
        # A dummy key avoids all-masked attention for proposals without any layers.
        layer_keys = mask | (~mask.any(dim=1, keepdim=True) & (torch.arange(mask.size(1), device=mask.device) == 0))
        condition = self.optical(optical)
        for block in self.blocks:
            x = block(
                x,
                time_embedding=condition,
                layer_padding_mask=~layer_keys,
                target_memory=spectral,
                query_padding_mask=~query_mask,
                material_memory=bank,
                candidate_padding_mask=~bank_mask,
            )
        x = self.norm(x)
        labels = self.pointer(x) @ bank.transpose(1, 2) / math.sqrt(bank.size(-1))
        return self.actions(x), labels, self.delta(x).squeeze(-1)


def editor_loss(
    prediction: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    material: torch.Tensor,
    bins: torch.Tensor,
    mask: torch.Tensor,
    edited_material: torch.Tensor,
    edited_bins: torch.Tensor,
    *,
    delta_scale: float,
    thickness_weight: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Supervise only valid actions, relabeled materials, and surviving thicknesses."""
    actions, labels, delta = prediction
    survives = mask & (edited_bins > 0)
    relabel = survives & (material != edited_material)
    target_actions = torch.where(survives, torch.where(relabel, RELABEL, KEEP), DELETE)
    action_ce = functional.cross_entropy(actions.transpose(1, 2), target_actions, reduction="none")
    material_ce = functional.cross_entropy(labels.transpose(1, 2), edited_material, reduction="none")
    depth_huber = functional.smooth_l1_loss(delta, (edited_bins - bins) / delta_scale, reduction="none")
    action_loss = (action_ce * mask).sum() / mask.sum().clamp_min(1)
    material_loss = (material_ce * relabel).sum() / relabel.sum().clamp_min(1)
    thickness_loss = (depth_huber * survives).sum() / survives.sum().clamp_min(1)
    return action_loss + material_loss + thickness_weight * thickness_loss, action_loss, material_loss, thickness_loss
