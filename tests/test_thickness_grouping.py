import pytest
import torch
from safetensors.torch import save_file

from optollama.data.dataset import ShardedSpectraDataset
from optollama.data.thickness_grouping import ThicknessGroupedSpectraDataset, thickness_token_bins

TOKENS = {0: "<EOS>", 1: "A_10", 2: "A_100", 3: "B_400", 4: "<PAD>"}
BATCH = 3
WINDOW = 3


@pytest.fixture
def paths(tmp_path):
    """Make unequal shards with a rank boundary passing through one shard."""
    for shard, count in enumerate((19, 29)):
        thin_films = torch.tensor([[i % 4, (i + 2) % 4, 0, 3] for i in range(count)])
        save_file({"spectra": torch.zeros((count, 3, 5)), "thin_films": thin_films}, tmp_path / f"part-{shard}.safetensors")
    return [str(tmp_path)]


def source(paths, rank):
    """Build the same deterministic epoch stream for each test."""
    result = ShardedSpectraDataset(paths, split="train", rank=rank, world_size=2, seed=4)
    result.set_epoch(7)
    return result


def grouped(source_dataset):
    """Group directly on 5 nm rasterized stack lengths."""
    result = ThicknessGroupedSpectraDataset(
        source_dataset,
        batch_size=BATCH,
        window_batches=WINDOW,
        token_bins=thickness_token_bins(TOKENS, 5.0),
        eos_idx=0,
        max_bins=100,
    )
    result.set_epoch(7)
    return result


def ids(rows):
    """Collect sample identities, including order."""
    return [index for _, _, index in rows]


def processed_bins(rows):
    """Sum actual batch widths, ignoring tokens after EOS and respecting the cap."""
    lookup = thickness_token_bins(TOKENS, 5.0)
    stacks = torch.stack([row[1] for row in rows])
    lengths = (lookup[stacks] * stacks.eq(0).cumsum(1).eq(0)).sum(1).clamp_max(100)
    return lengths.view(-1, BATCH).amax(1).sum().item()


def test_thickness_grouping_covers_all_ranks_and_crops_widths(paths):
    """Check shuffled windows, rank disjointness, and a short final window."""
    all_ids = []
    for rank in (0, 1):
        baseline = list(source(paths, rank))
        loader = grouped(source(paths, rank))
        result = list(loader)
        assert len(result) == len(loader) == 24
        assert len(set(ids(result))) == len(result)
        for start in range(0, 24, BATCH * WINDOW):
            stop = start + BATCH * WINDOW
            assert sorted(ids(result[start:stop])) == sorted(ids(baseline[start:stop]))
        assert processed_bins(result) < processed_bins(baseline)
        assert ids(result) == ids(loader)
        all_ids.extend(ids(result))
    assert sorted(all_ids) == list(range(48))


@pytest.mark.parametrize("consumed", [0, 1, 3, 4, 7, 8])
def test_grouped_checkpoint_replays_exact_suffix(paths, consumed):
    """Seeking any batch must reproduce the uninterrupted grouped order."""
    reference = ids(grouped(source(paths, 1)))
    loader = grouped(source(paths, 1))
    loader.set_resume_batch(consumed, BATCH)
    assert len(loader) == len(reference) - consumed * BATCH
    assert ids(loader) == reference[consumed * BATCH :]


def test_switch_from_legacy_cursor_groups_only_unread_suffix(paths):
    """Finish the current epoch with no repeated or skipped training samples."""
    baseline = ids(source(paths, 0))
    loader = grouped(source(paths, 0))
    loader.set_epoch(7, start_batch=2)
    suffix = ids(loader)
    assert sorted(baseline[: 2 * BATCH] + suffix) == sorted(baseline)
    loader.set_resume_batch(4, BATCH)
    assert ids(loader) == suffix[2 * BATCH :]
    loader.set_epoch(8)
    assert len(loader) == 24 and loader.start_batch == 0


def test_grouping_requires_raster_aligned_tokens():
    """Prevent floor/rounding disagreements with the actual depth rasterizer."""
    with pytest.raises(ValueError, match="aligned"):
        thickness_token_bins({0: "<EOS>", 1: "A_12"}, 5.0)
