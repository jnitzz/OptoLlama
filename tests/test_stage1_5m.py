"""Regression checks for the 5M pair without requiring the training corpus."""

import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from jobscripts.stage1 import heldout1000 as benchmark
from jobscripts.stage1 import train5m
from optollama.stage1 import train
from optollama.stage1.settings import settings
from scripts import stage1_5m as pilot
from scripts.stage1_audit_5m import select_rows


@pytest.mark.parametrize("method", ["masked", "uniform"])
def test_fixed_budget(method):
    """Keep the optimization and model settings paired with the 1M control."""
    cfg = pilot.config(method)
    control = settings(
        "24h",
        method,
        [
            "EXPERIMENT.RUN=pilot24h-b64",
            "EXPERIMENT.SEED=3",
            "DATA_LOADING.TRAIN_BATCH_SIZE=64",
            "OPTIMIZATION.ACCUMULATE=1",
            "OPTIMIZATION.STEPS=569489",
        ],
    )
    for key in ("OPTIMIZATION", "SPECTRAL_GRID", "DEPTH_FIELD"):
        assert cfg[key] == control[key]
    assert cfg["DATA_LOADING"] == dict(control["DATA_LOADING"], NUM_SAMPLES_TRAIN=5_000_000)
    assert cfg["NUM_SAMPLES_TRAIN"] == 5_000_000
    assert cfg["SEED"] == 3 and cfg["TRAIN_BATCH_SIZE"] == 64
    assert cfg["EXPERIMENT"]["METHOD"] == method
    assert cfg["OUTPUT_PATH"] == f"runs/stage1/pilot24h-5m-b64-{method}-s3"
    assert cfg["PATHS"]["TEST"] == pilot.SPLIT_PATH.as_posix()


def test_replacements():
    """Keep original positions unless a row collides, skipping unsuitable spares."""
    val, rows = pilot.split_rows(benchmark.ROWS)
    assert len(set(val + rows)) == 1256
    assert val[:4] == list(range(4))
    assert sum(i == j for i, j in enumerate(val)) == 245
    assert sum(i == j for i, j in zip(rows, benchmark.ROWS)) == 991
    assert len(set(rows).intersection(benchmark.ROWS)) == 991
    keys = [(i,) for i in range(261)]
    keys[257] = keys[4]
    keys[258] = keys[3]
    changes, _, selected = select_rows(keys, {3}, [256, 257], 258)
    assert changes == {"3": 259, "257": 260}
    assert selected == [256, 260]


@pytest.mark.parametrize("large", [False, True])
def test_benchmark_ids(large):
    """Preserve original target IDs under both on-disk indexing schemes."""
    rows = pilot.split_rows(benchmark.ROWS)[1] if large else benchmark.ROWS
    offset = 256 if large else benchmark.START
    count = 1000 if large else benchmark.STOP - offset
    fingerprint = pilot.SPLIT["benchmark_sha256"] if large else benchmark.SLICE
    grid = SimpleNamespace(
        cfg={"NUM_SAMPLES_TRAIN": 5_000_000 if large else 1_000_000},
        manifest={"TEST": [["test", offset, count, fingerprint]]},
        subset=Mock(return_value=(torch.arange(count), torch.arange(count))),
    )
    opts = dict(test_rows=rows, constraints={})
    pairs = list(benchmark.held_out(grid, opts, progress=False))
    grid.subset.assert_called_once_with("TEST", count, offset)
    assert [p[0] for p in pairs] == [f"test-{row}" for row in rows]
    assert [p[1].item() for p in pairs] == (list(range(1000)) if large else [i - offset for i in rows])
    grid.manifest["TEST"][0][-1] = "changed"
    with pytest.raises(ValueError):
        next(benchmark.held_out(grid, opts, progress=False))


def test_manifest(monkeypatch):
    """Reject changed training, validation or physical inputs."""
    manifest = dict(
        tokens="tokens",
        materials={},
        TRAIN=[["train", 0, 100000, h] for h in pilot.SPLIT["train_sha256"]],
        TEST=[["test", 0, 256, pilot.SPLIT["validation_sha256"]]],
    )
    monkeypatch.setitem(pilot.SPLIT, "physical_sha256", pilot.physical_digest(manifest))
    pilot.verify_manifest(manifest)
    for split in ("TRAIN", "TEST"):
        entry = manifest[split][-1]
        previous = entry[-1]
        entry[-1] = "changed"
        with pytest.raises(ValueError):
            pilot.verify_manifest(manifest)
        entry[-1] = previous
    manifest["tokens"] = "changed"
    with pytest.raises(ValueError):
        pilot.verify_manifest(manifest)


def test_submission_and_resume(tmp_path, monkeypatch):
    """Check directives and launch modes without submitting a job."""
    header = Path(train5m.__file__).read_text().splitlines()
    assert header[0] == "#!/usr/bin/env python"
    assert all(line.startswith("#SBATCH --") for line in header[1:10])
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "path", sys.path.copy())
    monkeypatch.setattr(pilot, "verify_training", Mock())
    monkeypatch.setattr(pilot, "prepare_split", Mock())
    monkeypatch.setattr(train, "train", Mock())
    cfg = pilot.config("masked")
    run = Path(cfg["OUTPUT_PATH"])

    def invoke(*args):
        monkeypatch.setattr(sys, "argv", ["train5m.py", "masked", *args])
        train5m.main()

    invoke("--check")
    train.train.assert_not_called()
    pilot.verify_training.assert_called_once_with(cfg)
    pilot.prepare_split.assert_called_once_with(cfg, benchmark.ROWS)
    invoke()
    train.train.assert_called_once_with(cfg, resume=False)
    run.mkdir(parents=True)
    with pytest.raises(SystemExit):
        invoke()
    with pytest.raises(SystemExit):
        invoke("--resume")
    (run / "last.pt").touch()
    invoke("--resume")
    train.train.assert_called_with(cfg, resume=True)
    assert train.train.call_count == 2
