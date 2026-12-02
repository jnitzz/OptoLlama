"""Length-conditioned Patch4 discrete flow on cropped, padded depth prefixes."""

from __future__ import annotations

import math
from collections.abc import Mapping
from time import perf_counter

import torch
from torch import nn

from .depth_field_diffusion import attention_forward
from .open_vocab_depth_field import OpenVocabularyDepthFieldConfig
from .open_vocab_depth_field_dfm import DiscreteFlowConfig, OpenVocabularyDepthFieldDFM, dfm_step_flip_probability

LENGTH_DFM_PROCESS = "length_discrete_flow"
REVISABLE_LENGTH_DFM_PROCESS = "revisable_length_discrete_flow"
LENGTH_DFM_PROCESSES = frozenset((LENGTH_DFM_PROCESS, REVISABLE_LENGTH_DFM_PROCESS))


def active_bins(lengths: torch.Tensor, size: int) -> torch.Tensor:
    """Select the physical prefix in each row."""
    return torch.arange(size, device=lengths.device)[None] < lengths[:, None]


class OpenVocabularyLengthDFM(OpenVocabularyDepthFieldDFM):
    """Predict total occupied bins, then generate materials only at that depth."""

    process = LENGTH_DFM_PROCESS

    def __init__(
        self,
        config: OpenVocabularyDepthFieldConfig,
        flow_config: DiscreteFlowConfig,
        length_config: Mapping | None = None,
    ) -> None:
        super().__init__(config, flow_config)
        if config.depth_patch_size != 4 or not config.candidate_cross_attention or not config.query_spectrum:
            raise ValueError("Length DFM requires Patch4, coordinate queries, and candidate cross-attention.")
        if not self.mask_only_source or flow_config.source_mode != "block" or not flow_config.block_ranges:
            raise ValueError("Length DFM requires the all-MASK multiscale block source.")
        cap = self.depth_bins // self.depth_patch_size
        cfg = length_config or {}
        self.patch_buckets = tuple(int(v) for v in cfg.get("PATCH_BUCKETS", (cap,)))
        if (
            not self.patch_buckets
            or self.patch_buckets[-1] != cap
            or self.patch_buckets[0] <= 0
            or tuple(sorted(set(self.patch_buckets))) != self.patch_buckets
        ):
            raise ValueError("PATCH_BUCKETS must be positive, strictly increasing, and end at the maximum patch count.")
        d = self.d_model
        self.length_head = nn.Sequential(nn.LayerNorm(3 * d), nn.Linear(3 * d, d), nn.SiLU(), nn.Linear(d, self.depth_bins + 1))
        self.length_condition = nn.Sequential(nn.Linear(1, d), nn.SiLU(), nn.Linear(d, d))

    def training_length_hints(self, reference: torch.Tensor) -> torch.Tensor:
        """Define which lengths condition the denoiser during training."""
        return reference

    def depth_capacity(self, hints: torch.Tensor) -> torch.Tensor:
        """Convert each depth hint to the number of bins the denoiser can use."""
        return hints

    def _encode(
        self,
        spectra: torch.Tensor,
        wavelengths_nm: torch.Tensor,
        candidate_nk: torch.Tensor,
        candidate_mask: torch.Tensor,
        incidence_angle_deg: torch.Tensor,
        polarization_id: torch.Tensor,
        denoising_spectra: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        materials = self.encode_materials(wavelengths_nm, candidate_nk, candidate_mask)
        target = self._query_spectrum_tokens(spectra, wavelengths_nm)
        optical = self.optical_condition(self._optical_features(incidence_angle_deg, polarization_id)).to(target.dtype)
        weights = candidate_mask[:, :, None].to(materials.dtype)
        pooled = (materials * weights).sum(1) / weights.sum(1).clamp_min(1)
        lengths = self.length_head(torch.cat((target[:, -1], pooled, optical), dim=-1))
        if denoising_spectra is not None:
            target = self._query_spectrum_tokens(denoising_spectra, wavelengths_nm)
        target = target + optical[:, None]
        candidate = self.candidate_context(pooled)[:, None]
        return torch.cat((target[:, :-1], candidate, target[:, -1:]), dim=1), materials, lengths

    def _denoise(
        self,
        fields: torch.Tensor,
        lengths: torch.Tensor,
        timesteps: torch.Tensor,
        target: torch.Tensor,
        materials: torch.Tensor,
        candidate_mask: torch.Tensor,
    ) -> torch.Tensor:
        batch, bins = fields.shape
        valid = active_bins(self.depth_capacity(lengths), bins)
        patch_mask = valid.reshape(batch, -1, self.depth_patch_size).any(-1)
        # A dummy key keeps fully empty rows finite without exposing a key to other rows.
        padding = ~(patch_mask | ((lengths == 0)[:, None] & (torch.arange(patch_mask.size(1), device=fields.device) == 0)))
        depth = self._material_state(fields, materials).masked_fill(~valid[:, :, None], 0)
        depth = self.depth_patch_input(depth.reshape(batch, bins // self.depth_patch_size, -1))
        depth = depth + self.positional_encoding(depth).to(depth.dtype)
        time = self.time_embedding(timesteps.reshape(-1))[:, None]
        length = self.length_condition(lengths[:, None].float() / self.depth_bins)[:, None]
        time = time + length
        depth = (depth + time.to(depth.dtype)).masked_fill(~patch_mask[:, :, None], 0)
        condition = self._block_condition(target, time).to(depth.dtype)
        time_condition = self.conv_time_condition(condition).to(depth.dtype)
        spectrum_condition = self.conv_spectrum_condition(target[:, -1]).to(depth.dtype)
        for block, conv, norm, attention, gate in zip(
            self.blocks, self.conv_blocks, self.candidate_attn_norms, self.candidate_attn, self.candidate_attn_gates, strict=True
        ):
            depth = block(depth, target, condition, depth_padding_mask=padding)
            update, _ = attention_forward(
                attention,
                norm(depth),
                materials,
                materials,
                fp32=self.open_vocab_config.fp32_attention,
                key_padding_mask=~candidate_mask,
            )
            depth = conv(depth + torch.tanh(gate) * update, time_condition, spectrum_condition, patch_mask)
        depth = self.depth_patch_output(depth).reshape(batch, bins, self.d_model)
        refined = self.depth_patch_refine_norm(depth).masked_fill(~valid[:, :, None], 0)
        local = self.depth_patch_refine(refined.transpose(1, 2).contiguous()).transpose(1, 2)
        features = self.final_depth_norm(depth + self.depth_patch_refine_scale.to(local.dtype) * local)
        query = self.pointer_query(features)
        return self._endpoint_logits(query, materials, candidate_mask)

    def _endpoint_logits(self, query: torch.Tensor, materials: torch.Tensor, candidate_mask: torch.Tensor) -> torch.Tensor:
        keys = self.pointer_key(materials)
        logits = torch.einsum("bld,bmd->blm", query, keys) / math.sqrt(self.d_model)
        return logits.masked_fill(~candidate_mask[:, None, :], torch.finfo(logits.dtype).min)

    def _sample_endpoint(
        self, logits: torch.Tensor, capacity: torch.Tensor, *, final: bool, temperature: float, top_k: int,
        deterministic: bool, generator: torch.Generator | None,
    ) -> torch.Tensor:
        endpoint, _, _ = self._sample_logits(
            logits, temperature=temperature, top_k=min(top_k, self.max_candidates),
            deterministic=deterministic, generator=generator,
        )
        return endpoint

    def forward(
        self,
        spectra: torch.Tensor,
        noised_fields: torch.Tensor,
        timesteps: torch.Tensor,
        *,
        lengths: torch.Tensor,
        wavelengths_nm: torch.Tensor,
        candidate_nk: torch.Tensor,
        candidate_mask: torch.Tensor,
        incidence_angle_deg: torch.Tensor,
        polarization_id: torch.Tensor,
        denoising_spectra: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Predict endpoint logits within capacity and target-only length logits."""
        target, materials, length_logits = self._encode(
            spectra, wavelengths_nm, candidate_nk, candidate_mask, incidence_angle_deg, polarization_id, denoising_spectra
        )
        return self._denoise(noised_fields, lengths, timesteps, target, materials, candidate_mask), length_logits

    def corrupt_prefix(
        self,
        clean: torch.Tensor,
        lengths: torch.Tensor,
        timesteps: torch.Tensor,
        candidate_mask: torch.Tensor,
        generator: torch.Generator | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Share a source/clean decision within each sampled multiscale block."""
        source, ids, count = self._sample_block_source(candidate_mask, generator=generator, depth_bins=clean.size(1))
        draws = torch.rand((clean.size(0), count), device=clean.device, generator=generator)
        from_source = (draws < self.noise_probability(timesteps)[:, None]).gather(1, ids)
        from_source = from_source & active_bins(lengths, clean.size(1))
        return torch.where(from_source, source, clean), from_source

    @torch.no_grad()
    def sample(
        self,
        *,
        spectra: torch.Tensor,
        wavelengths_nm: torch.Tensor,
        candidate_nk: torch.Tensor,
        candidate_mask: torch.Tensor,
        incidence_angle_deg: torch.Tensor,
        polarization_id: torch.Tensor,
        steps: int = 64,
        temperature: float = 1.0,
        top_k: int = 0,
        deterministic: bool = False,
        lengths: torch.Tensor | None = None,
        generator: torch.Generator | None = None,
        timing: list[dict] | None = None,
        length_metadata: dict[str, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        """Bucket sampled prefixes and preserve input candidate order in the returned fields."""
        if steps <= 0 or not math.isfinite(temperature) or temperature <= 0:
            raise ValueError("steps and temperature must be positive.")
        device = spectra.device
        target, materials, length_logits = self._encode(
            spectra, wavelengths_nm, candidate_nk, candidate_mask, incidence_angle_deg, polarization_id
        )
        if lengths is None:
            if deterministic:
                lengths = length_logits.argmax(-1)
            else:
                lengths = torch.multinomial((length_logits.float() / temperature).softmax(-1), 1, generator=generator)[:, 0]
        elif lengths.shape != (spectra.size(0),) or lengths.dtype != torch.long:
            raise ValueError("An int64 length is required for each candidate.")
        host_hints = lengths.cpu()
        if bool(((host_hints < 0) | (host_hints > self.depth_bins)).any()):
            raise ValueError("Length is outside the supported depth grid.")
        host_caps = self.depth_capacity(host_hints)
        if length_metadata is not None:
            length_metadata.update(hint_bins=host_hints, capacity_bins=host_caps)
        longest = int(host_caps.max())
        result = torch.full((len(lengths), longest), self.void_id, dtype=torch.long, device=device)
        lengths = lengths.to(device)
        lower = 0
        for bucket in self.patch_buckets:
            upper = bucket * self.depth_patch_size
            host_rows = ((host_caps > lower) & (host_caps <= upper)).nonzero(as_tuple=True)[0]
            lower = upper
            if host_rows.numel() == 0:
                continue
            # Trim even the bucket to its largest actual prefix (rounded at the last patch).
            occupied = int(host_caps[host_rows].max())
            bins = ((occupied + self.depth_patch_size - 1) // self.depth_patch_size) * self.depth_patch_size
            rows = host_rows.to(device)
            local_lengths = lengths[rows]
            capacity = self.depth_capacity(local_lengths)
            if timing is not None and device.type == "cuda":
                torch.cuda.synchronize(device)
            start = perf_counter()
            keep = active_bins(capacity, bins)
            bank_mask = candidate_mask[rows]
            fields, ids, count = self._sample_block_source(
                bank_mask, deterministic=deterministic, generator=generator, depth_bins=bins
            )
            fields = fields.masked_fill(~keep, self.void_id)
            context, bank = target[rows], materials[rows]
            for step in range(steps):
                time = torch.full((rows.numel(),), 1.0 - step / steps, device=device)
                logits = self._denoise(fields, local_lengths, time, context, bank, bank_mask)
                endpoint = self._sample_endpoint(
                    logits, capacity, final=step + 1 == steps, temperature=temperature, top_k=top_k,
                    deterministic=deterministic, generator=generator,
                )
                prob = dfm_step_flip_probability(step, steps)
                if deterministic:
                    if prob >= 0.5:
                        fields = torch.where(keep, endpoint, fields)
                else:
                    flip = torch.rand((len(rows), count), device=device, generator=generator) < prob
                    fields = torch.where(keep & flip.gather(1, ids), endpoint, fields)
            result[rows, :occupied] = fields[:, :occupied]
            if timing is not None:
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                timing.append(
                    {
                        "bucket_patches": bucket,
                        "processed_patches": bins // self.depth_patch_size,
                        "candidates": len(rows),
                        "denoise_seconds": perf_counter() - start,
                    }
                )
        if timing is not None:
            empty = int((host_caps == 0).sum())
            if empty:
                timing.append({"bucket_patches": 0, "processed_patches": 0, "candidates": empty, "denoise_seconds": 0.0})
        return result


class OpenVocabularyRevisableLengthDFM(OpenVocabularyLengthDFM):
    """Use a thickness hint to allocate capacity, and model a reversible VOID tail."""

    process = REVISABLE_LENGTH_DFM_PROCESS

    def __init__(
        self, config: OpenVocabularyDepthFieldConfig, flow_config: DiscreteFlowConfig, length_config: Mapping | None = None,
    ) -> None:
        super().__init__(config, flow_config, length_config)
        revision = (length_config or {}).get("REVISION") or {}
        self.slack_bins = revision.get("SLACK_BINS", 100)
        self.hint_jitter_bins = revision.get("HINT_JITTER_BINS", self.slack_bins)
        if type(self.slack_bins) is not int or not 1 <= self.slack_bins <= self.depth_bins:
            raise ValueError("REVISION.SLACK_BINS must be a positive integer within the depth grid.")
        if type(self.hint_jitter_bins) is not int or not 0 <= self.hint_jitter_bins <= self.slack_bins:
            raise ValueError("REVISION.HINT_JITTER_BINS must be an integer between zero and SLACK_BINS.")

    def length_revision_config(self) -> dict[str, int]:
        """Record the geometry and jitter policy independently of network weights."""
        return {"slack_bins": self.slack_bins, "hint_jitter_bins": self.hint_jitter_bins}

    def training_length_hints(self, reference: torch.Tensor) -> torch.Tensor:
        """Jitter the hint without ever excluding reference material bins."""
        radius = self.hint_jitter_bins
        if radius == 0:
            return reference
        jitter = torch.randint(-radius, radius + 1, reference.shape, device=reference.device)
        return (reference + jitter).clamp(0, self.depth_bins)

    def depth_capacity(self, hints: torch.Tensor) -> torch.Tensor:
        """Allocate a small margin past the hint, subject to the hard grid cap."""
        return (hints + self.slack_bins).clamp_max(self.depth_bins)

    def _endpoint_logits(self, query: torch.Tensor, materials: torch.Tensor, candidate_mask: torch.Tensor) -> torch.Tensor:
        logits = super()._endpoint_logits(query, materials, candidate_mask)
        void_key = self.pointer_key(self.special_embeddings[0])
        void = (query * void_key).sum(dim=-1, keepdim=True) / math.sqrt(self.d_model)
        return torch.cat((logits, void), dim=-1)

    def _sample_endpoint(
        self, logits: torch.Tensor, capacity: torch.Tensor, *, final: bool, temperature: float, top_k: int,
        deterministic: bool, generator: torch.Generator | None,
    ) -> torch.Tensor:
        if not final:
            endpoint, _, _ = self._sample_logits(
                logits, temperature=temperature, top_k=min(top_k, self.num_materials),
                deterministic=deterministic, generator=generator,
            )
            return endpoint

        # A prefix of length k gains one material-vs-VOID log-odds term per occupied bin.
        scores = torch.nan_to_num(logits.float(), nan=0.0, posinf=1e4, neginf=-1e4) / max(temperature, 1e-6)
        material_scores = scores[..., : self.void_id]
        occupancy = material_scores.max(dim=-1).values if deterministic else material_scores.logsumexp(dim=-1)
        log_odds = occupancy - scores[..., self.void_id]
        stop_scores = torch.nn.functional.pad(log_odds.cumsum(dim=-1), (1, 0))
        stop = stop_scores.masked_fill(~active_bins(capacity + 1, stop_scores.shape[-1]), -torch.inf).argmax(dim=-1)
        material_endpoint = super()._sample_endpoint(
            logits[..., : self.void_id], capacity, final=True, temperature=temperature, top_k=top_k,
            deterministic=deterministic, generator=generator,
        )
        return material_endpoint.masked_fill(~active_bins(stop, logits.shape[1]), self.void_id)
