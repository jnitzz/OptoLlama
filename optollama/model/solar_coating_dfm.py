"""Joint coating-only Patch4 DFM with a read-only ordered cell encoder."""

from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F

from .depth_field_diffusion import attention_forward
from .open_vocab_depth_field import OpenVocabularyDepthFieldConfig
from .open_vocab_depth_field_dfm import DiscreteFlowConfig, dfm_step_flip_probability
from .open_vocab_depth_field_length import OpenVocabularyRevisableLengthDFM


class SolarCoatingDFM(OpenVocabularyRevisableLengthDFM):
    """Two core-outward fields share attention, but not spatial convolutions or corruption."""

    def __init__(self, config: OpenVocabularyDepthFieldConfig, slack_bins: int = 16):
        ranges = tuple((min(lo, config.depth_bins), min(hi, config.depth_bins))
                       for lo, hi in ((8, 16), (16, 64), (64, 128)))
        flow = DiscreteFlowConfig(1, 0, 0, "block", block_ranges=ranges, block_scale_probs=(1 / 3,) * 3)
        super().__init__(config, flow, {"REVISION": {"SLACK_BINS": slack_bins}})
        width = self.d_model
        self.core_geometry = nn.Linear(6, width)
        self.core_layer = nn.TransformerEncoderLayer(width, config.n_heads, width * 2, config.dropout, batch_first=True)
        self.core_attention = nn.MultiheadAttention(width, config.n_heads, batch_first=True)
        self.view_embedding = nn.Linear(6, width)
        self.view_fusion = nn.Sequential(nn.Linear(2 * width, width), nn.SiLU(), nn.Linear(width, width))
        self.side_embedding = nn.Parameter(torch.randn(2, width) * 0.02)
        self.side_hints = nn.Linear(4, width)
        self.length_head = nn.Sequential(nn.LayerNorm(4 * width), nn.Linear(4 * width, width), nn.SiLU(),
                                         nn.Linear(width, 2 * (self.depth_bins + 1)))
        del self.length_condition

    def conditions(self, b):
        wavelengths = b["wavelengths"]
        batch, views, queries, channels = b["spectra"].shape
        spectra = b["spectra"].reshape(batch * views, queries, channels).transpose(1, 2)
        wl = wavelengths[:, None, :].expand(-1, views, -1).reshape(batch * views, queries)
        target = self._query_spectrum_tokens(spectra, wl).reshape(batch, views, -1, self.d_model)
        view_weights = b["view_weights"][:, :, None, None]
        view = self.view_embedding(b["views"])[:, :, None].expand_as(target)
        target = ((target + self.view_fusion(torch.cat((target, view), -1))) * view_weights).sum(1)
        target = target / view_weights.sum(1).clamp_min(1e-8)
        candidate_mask = b["candidate_mask"]
        materials = self.encode_materials(wavelengths, b["candidate_nk"], candidate_mask)
        pooled = materials.sum(1) / candidate_mask.sum(1, keepdim=True)
        core_mask = b["core_mask"]
        core = self.encode_materials(wavelengths, b["core_nk"], core_mask)
        core = core + self.core_geometry(b["core_geometry"])
        core = self.core_layer(core, src_key_padding_mask=~core_mask)
        core_pooled = core.masked_fill(~core_mask[..., None], 0).sum(1) / core_mask.sum(1, keepdim=True)
        flags = self.side_hints(F.pad(b["enabled"].float(), (2, 0)))
        priors = self.length_head(torch.cat((target[:, -1], pooled, core_pooled, flags), -1))
        target = torch.cat((target[:, :-1], self.candidate_context(pooled)[:, None], core_pooled[:, None],
                            target[:, -1:] + flags[:, None]), dim=1)
        return target, materials, core, priors.reshape(batch, 2, self.depth_bins + 1)

    def _joint_denoise(self, fields, hints, capacity, time, enabled, encoded, candidate_mask, core_mask):
        target, materials, core, _ = encoded
        b, _, bins = fields.shape
        patch = self.depth_patch_size
        valid = torch.arange(bins, device=fields.device) < capacity[:, :, None]
        patches = valid.reshape(b, 2, bins // patch, patch).any(-1)
        flat = patches.flatten(1)
        padding = ~(flat | (~flat.any(1, keepdim=True) & (torch.arange(flat.size(1), device=fields.device) == 0)))
        depth = self._material_state(fields.flatten(1), materials).reshape(b, 2, bins, -1)
        depth = depth.masked_fill(~valid[..., None], 0)
        depth = self.depth_patch_input(depth.reshape(b, 2, bins // patch, -1))
        position = self.positional_encoding(depth[:, 0]).to(depth.dtype)
        side = self.side_embedding[None, :, None].to(depth.dtype)
        conditioned_time = self.time_embedding(time) + self.side_hints(
            torch.cat((hints.float() / self.depth_bins, enabled.float()), -1)
        )
        depth = (depth + position + side + conditioned_time[:, None, None]).flatten(1, 2)
        depth = depth.masked_fill(~flat[..., None], 0)
        context, _ = attention_forward(self.core_attention, depth, core, core, fp32=self.open_vocab_config.fp32_attention,
                                       key_padding_mask=~core_mask)
        depth = (depth + context).masked_fill(~flat[..., None], 0)
        cond = self._block_condition(target, conditioned_time[:, None]).to(depth.dtype)
        conv_time = self.conv_time_condition(cond).repeat_interleave(2, 0)
        conv_spectrum = self.conv_spectrum_condition(target[:, -1]).repeat_interleave(2, 0)
        for block, conv, norm, attention, gate in zip(
                self.blocks, self.conv_blocks, self.candidate_attn_norms, self.candidate_attn, self.candidate_attn_gates, strict=True):
            depth = block(depth, target, cond, depth_padding_mask=padding)
            update, _ = attention_forward(attention, norm(depth), materials, materials,
                                           fp32=self.open_vocab_config.fp32_attention, key_padding_mask=~candidate_mask)
            depth = conv((depth + torch.tanh(gate) * update).reshape(b * 2, bins // patch, -1),
                         conv_time, conv_spectrum, patches.flatten(0, 1)).reshape(b, 2 * (bins // patch), -1)
        depth = self.depth_patch_output(depth).reshape(b * 2, bins, self.d_model)
        local = self.depth_patch_refine(self.depth_patch_refine_norm(depth).masked_fill(
            ~valid.flatten(0, 1)[..., None], 0).transpose(1, 2)).transpose(1, 2)
        query = self.pointer_query(self.final_depth_norm(depth + self.depth_patch_refine_scale * local))
        return self._endpoint_logits(query.reshape(b, 2 * bins, -1), materials, candidate_mask).reshape(b, 2, bins, -1)

    def _capacity(self, hints, enabled, cap):
        return torch.minimum(self.depth_capacity(hints), cap).masked_fill(~enabled, 0)

    def _source(self, bank, width, generator=None):
        return self._sample_block_source(bank.repeat_interleave(2, 0), depth_bins=width, generator=generator)

    def loss(self, batch, *, length_weight=0.1, generator=None):
        """Only coating slots get targets or corruption; disabled sides have no loss."""
        encoded = self.conditions(batch)
        lengths, clean = batch["lengths"], batch["fields"]
        enabled, cap = batch["enabled"], batch["cap"]
        jitter = self.hint_jitter_bins
        hints = (lengths + torch.randint(-jitter, jitter + 1, lengths.shape, device=lengths.device,
                                        generator=generator)).clamp(0, self.depth_bins) if self.training else lengths
        hints = hints.masked_fill(~enabled, 0)
        capacity = self._capacity(hints, enabled, cap)
        width = max(4, math.ceil(int(capacity.max()) / 4) * 4)
        clean = clean[..., :width]
        valid = torch.arange(width, device=capacity.device) < capacity[..., None]
        time = torch.rand(len(lengths), device=lengths.device, generator=generator)
        source, blocks, count = self._source(batch["candidate_mask"], width, generator)
        draw = torch.rand((len(lengths) * 2, count), device=lengths.device, generator=generator)
        corrupt = (draw < self.noise_probability(time).repeat_interleave(2)[:, None]).gather(1, blocks).reshape_as(clean)
        noised = torch.where(corrupt & valid, source.reshape_as(clean), clean)
        logits = self._joint_denoise(noised, hints, capacity, time, enabled, encoded, batch["candidate_mask"], batch["core_mask"])
        endpoint = F.cross_entropy(logits.flatten(0, 2), clean.masked_fill(~valid, -100).flatten(), reduction="sum")
        length = F.cross_entropy(encoded[-1].flatten(0, 1), lengths.masked_fill(~enabled, -100).flatten(), reduction="sum")
        endpoint = endpoint / valid.sum().clamp_min(1)
        length = length / enabled.sum().clamp_min(1)
        metrics = {"loss": endpoint + length_weight * length, "endpoint": endpoint, "length": length}
        with torch.no_grad():
            predicted = logits.argmax(-1)
            for side, name in enumerate(("front", "rear")):
                occupied = valid[:, side] & (clean[:, side] != self.void_id)
                tail = valid[:, side] & ~occupied
                correct = predicted[:, side] == clean[:, side]
                metrics[f"{name}_material_accuracy"] = (correct & occupied).sum() / occupied.sum().clamp_min(1)
                metrics[f"{name}_false_void_rate"] = (
                    (predicted[:, side] == self.void_id) & occupied
                ).sum() / occupied.sum().clamp_min(1)
                metrics[f"{name}_void_accuracy"] = (correct & tail).sum() / tail.sum().clamp_min(1)
                metrics[f"{name}_hint_mae_bins"] = (
                    (encoded[-1][:, side].argmax(-1) - lengths[:, side]).abs() * enabled[:, side]
                ).sum() / enabled[:, side].sum().clamp_min(1)
        return metrics

    @torch.no_grad()
    def generate(self, batch, *, steps=16, temperature=0.1, generator=None):
        if steps < 1 or not math.isfinite(temperature) or temperature <= 0:
            raise ValueError("Steps and temperature must be positive.")
        encoded = self.conditions(batch)
        enabled, cap = batch["enabled"], batch["cap"]
        priors = encoded[-1].masked_fill(torch.arange(self.depth_bins + 1, device=cap.device) > cap[..., None], -torch.inf)
        hints = torch.multinomial((priors.flatten(0, 1).float() / temperature).softmax(-1), 1,
                                  generator=generator).reshape_as(cap).masked_fill(~enabled, 0)
        capacity = self._capacity(hints, enabled, cap)
        width = max(4, math.ceil(int(capacity.max()) / 4) * 4)
        keep = torch.arange(width, device=cap.device) < capacity[..., None]
        source, blocks, count = self._source(batch["candidate_mask"], width, generator)
        fields = source.reshape(len(hints), 2, width).masked_fill(~keep, self.void_id)
        for step in range(steps):
            time = torch.full((len(hints),), 1 - step / steps, device=cap.device)
            logits = self._joint_denoise(fields, hints, capacity, time, enabled, encoded,
                                         batch["candidate_mask"], batch["core_mask"])
            endpoint = self._sample_endpoint(logits.flatten(0, 1), capacity.flatten(),
                                            final=step + 1 == steps, temperature=temperature, top_k=0,
                                            deterministic=False, generator=generator).reshape_as(fields)
            draw = torch.rand((len(hints) * 2, count), device=cap.device, generator=generator)
            move = (draw < dfm_step_flip_probability(step, steps)).gather(1, blocks).reshape_as(keep)
            fields = torch.where(move & keep, endpoint, fields)
        return fields
