"""Bounded-window thickness grouping for sharded depth-field training."""

from __future__ import annotations

import math
from collections.abc import Iterator, Mapping
from itertools import islice

import torch
from torch.utils.data import IterableDataset

from .dataset import ShardedSpectraDataset
from .token import layer_token_parts

StackSample = tuple[torch.Tensor, torch.Tensor, int]


def thickness_token_bins(idx_to_token: Mapping[int, str], dz_nm: float) -> torch.Tensor:
    """Map tokens to exact bin counts, including zero for special tokens."""
    if not math.isfinite(dz_nm) or dz_nm <= 0:
        raise ValueError("Thickness grouping requires a positive depth bin size.")
    lookup = torch.zeros(max(idx_to_token) + 1, dtype=torch.long)
    for token_id, token in idx_to_token.items():
        parts = layer_token_parts(token)
        if parts is None:
            continue
        bins = parts[1] / dz_nm
        if not math.isfinite(bins) or bins <= 0 or not math.isclose(bins, round(bins), rel_tol=0, abs_tol=1e-6):
            raise ValueError(f"Thickness grouping requires positive layer tokens aligned to the depth grid: {token}")
        lookup[token_id] = round(bins)
    return lookup


class ThicknessGroupedSpectraDataset(IterableDataset[StackSample]):
    """Group similar depths within each shuffled rank-local window, then shuffle its batches."""

    def __init__(
        self,
        source: ShardedSpectraDataset,
        *,
        batch_size: int,
        window_batches: int,
        token_bins: torch.Tensor,
        eos_idx: int,
        max_bins: int,
    ) -> None:
        super().__init__()
        if batch_size < 1 or window_batches < 2 or max_bins < 1:
            raise ValueError("Thickness grouping requires positive batch/depth sizes and at least two batches per window.")
        if source.samples_per_rank % batch_size:
            raise ValueError("Thickness grouping requires a whole number of batches on every rank.")
        self.source = source
        self.batch_size = batch_size
        self.window_batches = window_batches
        self.token_bins = token_bins
        self.eos_idx = eos_idx
        self.max_bins = max_bins
        self.paths = source.paths
        self.start_batch = 0
        self._next_batch = 0
        self._replay_batch = 0

    @property
    def policy(self) -> dict[str, int]:
        """Return the parameters that define a grouped epoch's sample order."""
        return {"version": 1, "window_batches": self.window_batches, "seed": self.source.seed}

    def __len__(self) -> int:
        """Count remaining rows without counting the replayed part of the window."""
        return self.source.samples_per_rank - self._next_batch * self.batch_size

    def set_epoch(self, epoch: int, *, start_batch: int = 0) -> None:
        """Start grouping at the first unread raw batch, zero for a fresh epoch."""
        self.source.set_epoch(epoch)
        self.start_batch = start_batch
        self.set_resume_batch(start_batch, self.batch_size)

    def set_resume_batch(self, batch_index: int, batch_size: int) -> None:
        """Seek to the raw window boundary and replay only its unconsumed output."""
        if batch_size != self.batch_size or not 0 <= self.start_batch <= batch_index <= self.source.samples_per_rank // batch_size:
            raise ValueError("Invalid thickness-grouped resume cursor or batch size.")
        self._next_batch = batch_index
        relative = batch_index - self.start_batch
        self._replay_batch = batch_index - relative % self.window_batches
        self.source.set_resume_batch(self._replay_batch, self.batch_size)

    def __iter__(self) -> Iterator[StackSample]:
        """Read at most one window ahead and emit each rank-local row exactly once."""
        if torch.utils.data.get_worker_info() is not None:
            raise RuntimeError("Thickness grouping requires a single reader per rank (NUM_WORKERS=0).")
        source = iter(self.source)
        window_rows = self.window_batches * self.batch_size
        replay = self._replay_batch
        skip = self._next_batch - replay
        for start in range(replay, self.source.samples_per_rank // self.batch_size, self.window_batches):
            rows = list(islice(source, window_rows))
            if not rows or len(rows) % self.batch_size:
                raise RuntimeError("The thickness grouping source did not return whole batches.")
            stacks = torch.stack([row[1] for row in rows])
            before_eos = stacks.eq(self.eos_idx).cumsum(1).eq(0)
            lengths = (self.token_bins[stacks] * before_eos).sum(1).clamp_max(self.max_bins)
            indices = lengths.argsort(stable=True).view(-1, self.batch_size).tolist()
            # Share the rank-independent permutation of length quantiles across ranks.
            generator = torch.Generator().manual_seed(self.source.seed + self.source.epoch * 1_000_003 + start * 97 + 31)
            order = torch.randperm(len(indices), generator=generator).tolist()
            for batch in order[skip:]:
                for index in indices[batch]:
                    yield rows[index]
            skip = 0
