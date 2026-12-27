"""Joint Patch4 discrete flow over editable gaps between immutable layers."""

from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F

from .anchored_duration import DURATION_MODES, duration_endpoint, structured_step
from .anchored_legality import boundary_loss, structured_loss, training_limits, validate_legality
from .anchored_structure import continuity_loss, corrupt_visible, validate_structure
from .depth_field_diffusion import attention_forward
from .open_vocab_depth_field_dfm import dfm_step_flip_probability
from .open_vocab_depth_field_length import OpenVocabularyRevisableLengthDFM, active_bins


def sampling_temperatures(temperature, depth_temperature=None, material_temperature=None, void_temperature=None):
    """Without an explicit VOID override, retain the joint denoiser temperature."""
    depth = temperature if depth_temperature is None else depth_temperature
    material = temperature if material_temperature is None else material_temperature
    void = material if void_temperature is None else void_temperature
    if not all(math.isfinite(t) and t > 0 for t in (depth, material, void)):
        raise ValueError("Depth, material and VOID temperatures must be positive and finite.")
    return depth, material, void


def temperature_phases(steps, schedule):
    """Assign successive temperatures to equal fractions of the denoising trajectory."""
    if not schedule or len(schedule) > steps or not all(math.isfinite(t) and t > 0 for t in schedule):
        raise ValueError("Provide 1 to steps positive, finite temperatures.")
    return [schedule[step * len(schedule) // steps] for step in range(steps)]


material_temperatures = temperature_phases  # Keep the original public schedule helper.


def split_endpoint_logits(logits, material_temperature, void_temperature):
    """Preserve the VOID marginal at void_temperature; sharpen only P(material | occupied)."""
    scores = torch.nan_to_num(logits.float(), nan=0., posinf=1e4, neginf=-1e4)
    occupancy = scores / max(void_temperature, 1e-6)
    void_log_odds = occupancy[..., -1:] - occupancy[..., :-1].logsumexp(dim=-1, keepdim=True)
    # Material logits now have unit total mass. The existing final prefix decoder
    # thus receives the same occupied-vs-VOID log odds as the intermediate draws.
    conditional = F.log_softmax(scores[..., :-1] / max(material_temperature, 1e-6), dim=-1)
    return torch.cat((conditional, void_log_odds), dim=-1)


def budgeted_capacity(required, opened, budget, slack):
    """Share spare capacity across open gaps without exceeding the global budget."""
    rank = opened.long().cumsum(1) - 1
    count = opened.sum(1, keepdim=True).clamp_min(1)
    spare = (budget - required.sum(1)).clamp_min(0)[:, None]
    extra = (spare // count + (rank < spare % count)).clamp_max(slack)
    return required + torch.where(opened, extra, 0)


def training_allocations(reference, opened, budget, slack, jitter, settings, generator):
    """Draw hints independently of a feasible capacity around the clean field."""
    def rand(*shape):
        return torch.rand(shape, device=reference.device, generator=generator)

    rows, gaps = reference.shape
    nominal, moderate, _ = settings["capacity_mix"]
    mild, wide, _ = settings["hint_mix"]
    spare = budget - reference.sum(1)
    count = opened.sum(1)
    mode, fraction = rand(rows), rand(rows)
    broad = mode >= nominal + moderate
    moderate_limit = spare.minimum(2 * slack * count)
    extra = torch.where(broad, ((.30 + .50 * fraction) * spare).round(),
                        (fraction * moderate_limit).round()).long() * (count > 0)
    weights = rand(rows, gaps).clamp_min(1e-6)
    weights = torch.where(broad[:, None], weights.pow(4), weights) * opened
    share = weights / weights.sum(1, keepdim=True).clamp_min(1e-12) * extra[:, None]
    allocation = share.floor().long()
    remainder = (share - allocation).masked_fill(~opened, -1)
    rank = remainder.argsort(1, descending=True).argsort(1)
    allocation += (rank < (extra - allocation.sum(1))[:, None]) & opened
    capacity = torch.where((mode < nominal)[:, None], budgeted_capacity(reference, opened, budget, slack),
                           reference + allocation)

    hint_mode = rand(rows, gaps)
    delta = (rand(rows, gaps) * (2 * jitter + 1)).floor().long() - jitter
    mild_hint = (reference + delta).clamp_min(0)
    shift = ((.10 + .30 * rand(rows, gaps)) * budget[:, None]).round().long().clamp_min(1)
    wide_hint = (reference + torch.where(rand(rows, gaps) < .5, -shift, shift)).clamp_min(0)
    # -1 is a missing soft hint, distinct from a positive instruction or a zero hint.
    hints = torch.where(hint_mode < mild, mild_hint, torch.where(hint_mode < mild + wide, wide_hint, -1))
    return hints.minimum(budget[:, None]).masked_fill(~opened, 0), capacity


class AnchoredDepthFieldDFM(OpenVocabularyRevisableLengthDFM):
    """Reuse Run 09's Patch4 backbone, endpoint pointer and VOID prefix decoder."""

    process = "anchored_depth_field_dfm"

    def __init__(self, config, flow, revision, context_tokens=12, allocation_training=None, structural_training=None,
                 legality=None):
        super().__init__(config, flow, {"REVISION": revision})
        self.structural_training = structural_training
        if structural_training is not None:
            validate_structure(structural_training)
        d = self.d_model
        if config.spectrum_shape[0] != 2 or context_tokens <= 0:
            raise ValueError("Anchored queries need value and weight channels and positive context token count.")
        # View metadata is carried per goal instead of one angle/polarization per design.
        del self.optical_condition
        self.layer_meta = nn.Linear(7, d)
        self.goal_meta = nn.Linear(15, d)
        self.media_meta = nn.Linear(2 * d, d)
        self.layout_meta = nn.Linear(4, d)
        self.gap_meta = nn.Linear(3, d)
        self.allocation_training = allocation_training
        if allocation_training is not None:
            for name in ("capacity_mix", "hint_mix"):
                mix = allocation_training[name]
                if len(mix) != 3 or any(not math.isfinite(x) or x < 0 for x in mix) or not math.isclose(sum(mix), 1.):
                    raise ValueError(f"{name} must contain three probabilities summing to one.")
        self.layer_condition = nn.MultiheadAttention(d, config.n_heads, batch_first=True)
        self.context_pool = nn.Parameter(torch.randn(context_tokens, d) * .02)
        self.context_attention = nn.MultiheadAttention(d, config.n_heads, batch_first=True)
        self.context_norm = nn.LayerNorm(d)
        self.anchor_head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d), nn.SiLU(), nn.Linear(d, 1))
        self.legality = legality
        if legality is not None:
            validate_legality(legality)
            self.limit_embedding = nn.Linear(2, d, bias=False)
            nn.init.zeros_(self.limit_embedding.weight)
            self.boundary_head = nn.Linear(d, 1)
            nn.init.zeros_(self.boundary_head.weight)
            nn.init.zeros_(self.boundary_head.bias)

    def _attend(self, layer, q, memory, mask=None):
        return attention_forward(layer, q, memory, memory, fp32=self.open_vocab_config.fp32_attention,
                                 key_padding_mask=None if mask is None else ~mask)[0]

    def _encode_queries(self, spectra, wavelengths):
        embed = self.spectrum_embedding
        points = spectra.size(-1)
        padded = max(points, embed.patch_size)
        padding = padded - points + (-(padded - embed.patch_size)) % embed.patch_stride
        coords = self.query_coordinates(wavelengths).transpose(1, 2)
        if padding:
            spectra = F.pad(spectra, (0, padding), mode="replicate")
            coords = F.pad(coords, (0, padding), mode="replicate")
        tokens = embed.projection(spectra).transpose(1, 2).contiguous()
        tokens = embed.output_norm(tokens + embed.mlp(embed.pre_norm(tokens)))
        tokens = tokens + self.query_projection(coords).transpose(1, 2)
        for block in self.spectrum_blocks:
            tokens = block(tokens)
        tokens = self.spectrum_output_norm(tokens)
        return torch.cat((tokens, self.global_spectrum_condition(tokens.mean(1))[:, None]), dim=1)

    def conditions(self, b):
        bsz, goals, channels, points = b["query"].shape
        bank = self.encode_materials(b["wavelengths"], b["nk"], b["material_valid"])

        def select(ids):
            return bank.gather(1, ids.unsqueeze(-1).expand(-1, -1, self.d_model))

        layers = select(b["layer_indices"])
        info = b["layer_info"]
        order = torch.arange(info.size(1), device=info.device).expand(info.size(0), -1)
        gap_total = b["gap_valid"].sum(1, keepdim=True)
        layer_features = torch.cat((torch.log1p(info[..., :3]) / 10, info[..., 3:5],
                                    (info[..., 5] / gap_total)[..., None],
                                    (order / b["layer_valid"].sum(1, keepdim=True).clamp_min(1))[..., None]), -1)
        layers = layers + self.layer_meta(layer_features)
        members = b["goal_members"].to(layers.dtype)
        named = members @ layers / members.sum(2, keepdim=True).clamp_min(1)
        wl = b["wavelengths"][:, None].expand(-1, goals, -1).reshape(bsz * goals, points)
        optical = self._encode_queries(b["query"].reshape(bsz * goals, channels, points), wl)
        optical = optical.reshape(bsz, goals, -1, self.d_model)
        optical = optical + (named + self.goal_meta(b["goal_info"]))[:, :, None]
        materials = select(b["candidate_indices"])
        candidate_weights = b["candidate_valid"][..., None]
        pooled = (materials * candidate_weights).sum(1) / candidate_weights.sum(1).clamp_min(1)
        media = self.media_meta(select(b["media"]).flatten(1))
        ngaps = b["gap_valid"].size(1)
        position = torch.arange(ngaps, device=bank.device)[None, :].expand(bsz, -1)
        budget = b["budget"].float() / self.depth_bins
        layout = self.layout_meta(torch.stack((budget[:, None].expand_as(position),
            position / (gap_total - 1).clamp_min(1), b["gap_open"].float(), gap_total.expand_as(position).float().log()), -1))
        gap = layout + self.candidate_context(pooled)[:, None]
        memory = torch.cat((media[:, None], layers, layout, optical.flatten(1, 2)), dim=1)
        valid = torch.cat((torch.ones_like(b["budget"][:, None], dtype=torch.bool), b["layer_valid"], b["gap_valid"],
                           b["goal_valid"][:, :, None].expand(-1, -1, optical.size(2)).flatten(1)), dim=1)
        queries = torch.cat((self.context_pool.expand(bsz, -1, -1), gap, layers), dim=1)
        context = self.context_norm(queries + self._attend(self.context_attention, queries, memory, valid))
        count = self.context_pool.size(0)
        summary, gap, layers = context[:, :count], context[:, count:count + ngaps], context[:, count + ngaps:]
        gap = gap + self._attend(self.layer_condition, gap, memory, valid)
        shared = summary.mean(1)
        length_logits = self.length_head(torch.cat((gap, shared[:, None].expand_as(gap),
                                                   pooled[:, None].expand_as(gap)), -1))
        supported = torch.arange(self.depth_bins + 1, device=bank.device) <= b["budget"][:, None]
        length_logits = length_logits.masked_fill(~supported[:, None], torch.finfo(length_logits.dtype).min)
        return (summary, shared, gap, materials, b["candidate_valid"], length_logits,
                self.anchor_head(layers).squeeze(-1).sigmoid())

    def denoise(self, fields, capacity, hints, t, conditions, *, limits=None, return_boundaries=False):
        summary, shared, gap, materials, candidate_valid, _, _ = conditions
        bsz, ngaps, width = fields.shape
        flat = bsz * ngaps
        psize = self.depth_patch_size
        n_patches = width // psize
        valid = active_bins(capacity.flatten(), width)
        mask = valid.reshape(flat, n_patches, psize).any(-1)
        patch_mask = mask.reshape(bsz, -1)
        depth = self._material_state(fields.reshape(flat, width), materials.repeat_interleave(ngaps, dim=0))
        depth = self.depth_patch_input(depth.masked_fill(~valid[..., None], 0).reshape(flat, n_patches, -1))
        hint_feature = (hints / self.depth_bins).masked_fill(hints < 0, -1.)
        length = self.length_condition(hint_feature[..., None])
        geom = self.gap_meta(torch.stack((hint_feature, capacity / self.depth_bins,
                                         (capacity - hints.clamp_min(0)) / self.depth_bins), -1))
        if limits is not None:
            geom = geom + self.limit_embedding(limits / 8.)[:, None]
        time = self.time_embedding(t)
        depth = depth + self.positional_encoding(depth).to(depth.dtype)
        depth = depth + (gap + geom + length + time[:, None]).reshape(flat, 1, -1).to(depth.dtype)

        # Pack only allocated patches for global attention; local convolutions never cross gap boundaries.
        # A global token keeps rows with no open capacity finite, including in an all-empty batch.
        count = int(patch_mask.sum(1).max().item())
        order = (~patch_mask).to(torch.int8).argsort(dim=1, stable=True)[:, :count]
        kept = patch_mask.gather(1, order)
        index = order[..., None].expand(-1, -1, self.d_model)
        pad = F.pad(~kept, (1, 0), value=False)

        def pack(x):
            return x.reshape(bsz, -1, self.d_model).gather(1, index).masked_fill(~kept[..., None], 0)

        def unpack(x):
            out = x.new_zeros(bsz, ngaps * n_patches, self.d_model)
            return out.scatter(1, index, x.masked_fill(~kept[..., None], 0)).reshape(flat, n_patches, self.d_model)

        tokens = torch.cat((shared[:, None].to(depth.dtype), pack(depth)), dim=1)
        time_conv = self.conv_time_condition((time[:, None] + length).reshape(flat, -1)).to(depth.dtype)
        spectrum_conv = self.conv_spectrum_condition(gap.reshape(flat, -1)).to(depth.dtype)
        for block, conv, norm, attention, gate in zip(self.blocks, self.conv_blocks, self.candidate_attn_norms,
                                                      self.candidate_attn, self.candidate_attn_gates, strict=True):
            tokens = block(tokens, summary.to(tokens.dtype), time.to(tokens.dtype), depth_padding_mask=pad)
            tokens = tokens + gate.tanh() * self._attend(attention, norm(tokens), materials, candidate_valid)
            local = conv(unpack(tokens[:, 1:]), time_conv, spectrum_conv, mask)
            tokens = torch.cat((tokens[:, :1], pack(local)), dim=1)
        depth = self.depth_patch_output(unpack(tokens[:, 1:])).reshape(flat, width, self.d_model)
        local = self.depth_patch_refine_norm(depth).masked_fill(~valid[..., None], 0)
        local = self.depth_patch_refine(local.transpose(1, 2).contiguous()).transpose(1, 2)
        hidden = self.final_depth_norm(depth + self.depth_patch_refine_scale.to(local.dtype) * local)
        query = self.pointer_query(hidden)
        query = query.reshape(bsz, ngaps * width, self.d_model)
        logits = self._endpoint_logits(query, materials, candidate_valid).reshape(bsz, ngaps, width, self.num_materials)
        if return_boundaries:
            edges = self.boundary_head((hidden[:, 1:] - hidden[:, :-1]).abs())
            return logits, edges.reshape(bsz, ngaps, width - 1)
        return logits

    def _partition(self, b, width, generator=None):
        return self._sample_block_source(b["candidate_valid"].repeat_interleave(b["gap_open"].size(1), dim=0),
                                         depth_bins=width, generator=generator)[1:]

    def _decisions(self, partition, block_count, probabilities, generator=None):
        draws = torch.rand((partition.size(0), block_count), device=partition.device, generator=generator)
        return (draws < probabilities.reshape(-1, 1)).gather(1, partition)

    def _width(self, capacity):
        return max(1, math.ceil(capacity.max().item() / self.depth_patch_size)) * self.depth_patch_size

    def training_loss(self, b, *, generator=None, allocation_generator=None, length_weight=.1, anchor_weight=.1,
                      diagnostics=False, defect_generator=None, limit_generator=None):
        reference = b["lengths"]
        if self.training and self.allocation_training is not None:
            hints, capacity = training_allocations(reference, b["gap_open"], b["budget"], self.slack_bins,
                                                   self.hint_jitter_bins, self.allocation_training, allocation_generator)
        elif self.hint_jitter_bins:
            jitter = torch.randint(-self.hint_jitter_bins, self.hint_jitter_bins + 1, reference.shape,
                                   device=reference.device, generator=generator)
            hints = (reference + jitter).clamp_min(0).minimum(b["budget"][:, None]) * b["gap_open"]
        else:
            hints = reference
        if not (self.training and self.allocation_training is not None):
            capacity = budgeted_capacity(reference, b["gap_open"], b["budget"], self.slack_bins)
        width = self._width(capacity)
        labels = F.pad(b["fields"], (0, width - b["fields"].size(-1)), value=self.void_id)
        t = torch.rand(reference.size(0), device=reference.device, generator=generator)
        partition, blocks = self._partition(b, width, generator)
        valid = active_bins(capacity.flatten(), width).reshape_as(labels)
        corrupt = self._decisions(partition, blocks, self.noise_probability(t).repeat_interleave(reference.size(1)), generator)
        x = labels.masked_fill(corrupt.reshape_as(valid) & valid, self.mask_id)
        structure = self.structural_training
        if structure is not None:
            occupied = valid & (labels != self.void_id)
            if self.training:
                x = corrupt_visible(x, occupied, b["candidate_valid"], t, structure,
                                    defect_generator if defect_generator is not None else generator)
        condition = self.conditions(b)
        if self.legality is None:
            logits = self.denoise(x, capacity, hints, t, condition)
        else:
            occupied = valid & (labels != self.void_id)
            limits = training_limits(labels, occupied, capacity, b["budget"], self.legality, limit_generator)
            logits, edges = self.denoise(x, capacity, hints, t, condition, limits=limits.features, return_boundaries=True)
        token_error = F.cross_entropy(logits.flatten(0, 2).float(), labels.flatten(), reduction="none").reshape_as(labels)
        material = (token_error * valid).sum() / valid.sum().clamp_min(1)
        length_error = F.cross_entropy(condition[-2].flatten(0, 1).float(), reference.flatten(), reduction="none")
        length = (length_error * b["gap_open"].flatten()).sum() / b["gap_open"].sum().clamp_min(1)
        bounded = b["layer_valid"] & (b["layer_info"][..., 2] > b["layer_info"][..., 1])
        anchor = ((condition[-1] - b["anchor_fraction"]).abs() * bounded).sum() / bounded.sum().clamp_min(1)
        losses = {"loss": material + length_weight * length + anchor_weight * anchor,
                  "material_loss": material, "length_loss": length, "anchor_loss": anchor}
        if structure is not None:
            continuity = continuity_loss(logits, labels, occupied)
            losses.update(base_loss=losses["loss"], continuity_loss=continuity)
            losses["loss"] = losses["base_loss"] + structure["continuity_weight"] * continuity
        if self.legality is not None:
            boundary = boundary_loss(edges, labels, occupied)
            mass = structured_loss(logits, capacity, b["candidate_valid"], limits, self.legality)
            selected = limits.eligible[limits.indices]
            losses.update(boundary_loss=boundary, structured_loss=mass,
                          eligible_fraction=limits.eligible.float().mean(),
                          structured_fraction=selected.float().sum() / labels.size(0))
            if None in self.legality["layer_caps"]:
                losses["uncapped_fraction"] = (selected & (limits.caps[limits.indices] == -1)).float().sum() / labels.size(0)
            losses["loss"] = (losses["loss"] + self.legality["boundary_weight"] * boundary
                              + self.legality["structured_weight"] * mass)
        if diagnostics:
            with torch.no_grad():
                correct = logits.argmax(-1) == labels
                occupied = valid & (labels != self.void_id)
                void = valid & ~occupied
                losses.update(occupied_correct=(correct & occupied).sum(), occupied_bins=occupied.sum(),
                              void_correct=(correct & void).sum(), void_bins=void.sum())
        return losses

    @torch.no_grad()
    def sample(self, b, *, steps=16, temperature=1., depth_temperature=None, material_temperature=None,
               void_temperature=None, material_temperature_schedule=None, void_temperature_schedule=None, generator=None,
               depth_hints=None, fixed_capacity=None, capacity_policy=None,
               duration_mode="control", min_layer_bins=4, duration_viterbi=False, max_layers=None):
        if steps < 1:
            raise ValueError("Sampling requires positive steps.")
        if duration_mode not in DURATION_MODES or type(min_layer_bins) is not int or min_layer_bins < 1:
            raise ValueError("Invalid duration mode or minimum layer width.")
        if max_layers is not None and (duration_mode != "final" or type(max_layers) is not int or max_layers < 0):
            raise ValueError("A nonnegative maximum layer count requires final-only decoding.")
        if material_temperature_schedule is not None and material_temperature is not None:
            raise ValueError("Choose either a fixed material temperature or a schedule.")
        if void_temperature_schedule is not None and void_temperature is not None:
            raise ValueError("Choose either a fixed VOID temperature or a schedule.")
        depth_temperature, material_temperature, void_temperature = sampling_temperatures(
            temperature, depth_temperature, material_temperature, void_temperature)
        temperatures = (temperature_phases(steps, material_temperature_schedule)
                        if material_temperature_schedule is not None else [material_temperature] * steps)
        void_temperatures = (temperature_phases(steps, void_temperature_schedule)
                             if void_temperature_schedule is not None else [void_temperature] * steps)
        c = self.conditions(b)
        lengths, anchor_fraction = c[-2:]
        remaining = b["budget"].clone()
        bins = torch.arange(lengths.size(-1), device=remaining.device)
        hints = []
        for j in range(lengths.size(1)):
            logits = lengths[:, j].float() / depth_temperature
            probs = logits.masked_fill(bins > remaining[:, None], -torch.inf).softmax(-1)
            draw = torch.multinomial(probs, 1, generator=generator).squeeze(1)
            draw = draw * b["gap_open"][:, j]
            remaining -= draw
            hints.append(draw)
        hints = torch.stack(hints, dim=1)

        def checked_allocation(values, label):
            if (values.shape != hints.shape or values.dtype != torch.long or values.device != hints.device
                    or bool((values < 0).any()) or bool((values[~b["gap_open"]] != 0).any())
                    or bool((values.sum(1) > b["budget"]).any())):
                raise ValueError(f"{label} must be valid integer allocations over the open gaps.")
            return values

        if depth_hints is not None:
            hints = checked_allocation(depth_hints, "Fixed depth hints")
        if capacity_policy is not None:
            if fixed_capacity is not None:
                raise ValueError("Choose a capacity policy or fixed capacity, not both.")
            fixed_capacity = capacity_policy(hints)
        # A diagnostic can decouple the conditioning hint from the physical capacity.
        capacity = (budgeted_capacity(hints, b["gap_open"], b["budget"], self.slack_bins)
                    if fixed_capacity is None else checked_allocation(fixed_capacity, "Fixed capacity"))
        width = self._width(capacity)
        shape = (*capacity.shape, width)
        valid = active_bins(capacity.flatten(), width).reshape(shape)
        flat_capacity = capacity.flatten()
        x = torch.full(shape, self.void_id, device=capacity.device, dtype=torch.long)
        constraints = {}
        if self.legality is not None and (max_layers is not None or
                                         (duration_mode != "control" and None in self.legality["layer_caps"])):
            limits = capacity.new_tensor([min_layer_bins, -1 if max_layers is None else max_layers], dtype=torch.float32)
            constraints["limits"] = limits.expand(shape[0], -1)
        if bool(valid.any()):
            x.masked_fill_(valid, self.mask_id)
            partition, blocks = self._partition(b, width, generator)
            for step, material_temperature in enumerate(temperatures):
                void_temperature = void_temperatures[step]
                t = torch.full((shape[0],), 1 - step / steps, device=x.device)
                final = step == steps - 1
                logits = self.denoise(x, capacity, hints, t, c, **constraints).reshape(-1, width, self.num_materials)
                endpoint_temperature = material_temperature
                if void_temperature != material_temperature:
                    logits = split_endpoint_logits(logits, material_temperature, void_temperature)
                    endpoint_temperature = 1.
                if structured_step(duration_mode, step, steps):
                    endpoint = duration_endpoint(
                        logits.float() / max(endpoint_temperature, 1e-6), flat_capacity,
                        b["candidate_valid"].repeat_interleave(shape[1], dim=0), min_layer_bins,
                        generator=generator, viterbi=duration_viterbi,
                        max_layers=max_layers, gaps_per_stack=shape[1])
                else:
                    endpoint = self._sample_endpoint(logits, flat_capacity, final=final, temperature=endpoint_temperature,
                                                     top_k=0, deterministic=False, generator=generator)
                endpoint = endpoint.reshape(shape)
                if final:
                    x = torch.where(valid, endpoint, self.void_id)
                else:
                    probability = torch.full_like(flat_capacity, dfm_step_flip_probability(step, steps), dtype=torch.float)
                    jumps = self._decisions(partition, blocks, probability, generator).reshape(shape)
                    x = torch.where(valid & jumps, endpoint, x)
        return dict(fields=x.masked_fill(x == self.void_id, -1), hints=hints, capacity=capacity,
                    anchor_nm=b["layer_info"][..., 1] + anchor_fraction * (b["layer_info"][..., 2] - b["layer_info"][..., 1]))
