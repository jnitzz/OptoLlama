"""Fixed budget and audited inputs for the 5M-row, seed-3 Stage 1 pair."""

import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from safetensors import safe_open
from safetensors.numpy import save_file

from optollama.data.dataset import collect_safetensor_paths
from optollama.stage1.data import Grid
from optollama.stage1.settings import ROOT, settings

RUN = "pilot24h-5m-b64"
SPLIT = json.loads((ROOT / "split5m.json").read_text())
SPLIT_PATH = Path("runs/stage1/splits") / f"5m-{SPLIT['benchmark_sha256'][:12]}.safetensors"


def config(method):
    """Match the 24-hour control, changing only sample count, split path and run name."""
    if method not in ("masked", "uniform"):
        raise ValueError(method)
    return settings(
        "24h",
        method,
        [
            f"EXPERIMENT.RUN={RUN}",
            "EXPERIMENT.SEED=3",
            "DATA_LOADING.NUM_SAMPLES_TRAIN=5000000",
            "DATA_LOADING.TRAIN_BATCH_SIZE=64",
            "OPTIMIZATION.ACCUMULATE=1",
            "OPTIMIZATION.STEPS=569489",
            f"PATHS.TEST={SPLIT_PATH.as_posix()}",
        ],
    )


def digest(spectra, stacks):
    """Match Grid.subset's 2048-row interleaved byte order."""
    h = hashlib.sha256()
    for i in range(0, len(stacks), 2048):
        h.update(spectra[i : i + 2048].tobytes())
        h.update(stacks[i : i + 2048].tobytes())
    return h.hexdigest()


def physical_digest(manifest):
    """Fingerprint the token vocabulary and optical constants."""
    data = {k: manifest[k] for k in ("tokens", "materials")}
    return hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()


def split_rows(pilot_rows):
    """Retain the index and hence sampling seed of every shared target."""
    rows = [SPLIT["replacements"].get(str(i), i) for i in [*range(256), *pilot_rows]]
    if len(set(rows)) != 1256 or len(rows) != 1256:
        raise ValueError("Invalid 5M split")
    return rows[:256], rows[256:]


def verify_split(path):
    """Check both partitions of the derived shard before it is used."""
    with safe_open(path, framework="np") as f:
        x, y = f.get_tensor("spectra"), f.get_tensor("thin_films")
        if (
            len(x) != 1256
            or len(y) != 1256
            or digest(x[:256], y[:256]) != SPLIT["validation_sha256"]
            or digest(x[256:], y[256:]) != SPLIT["benchmark_sha256"]
        ):
            raise ValueError(f"Unexpected validation or benchmark data in {path}")


def prepare_split(cfg, pilot_rows):
    """Publish a small derived test shard once, even if both jobs start together."""
    dest = Path(cfg["PATHS"]["TEST"])
    if not dest.exists():
        source = Path(cfg["DATA_PATH"]) / "realistic_10um_20M_test" / "realistic-00000.safetensors"
        val, targets = split_rows(pilot_rows)
        with safe_open(source, framework="np") as f:
            x, y = [f.get_slice(k)[: SPLIT["source_rows"]] for k in ("spectra", "thin_films")]
        if digest(x, y) != SPLIT["source_sha256"]:
            raise ValueError(f"Test data differs from the 5M audit: {source}")
        dest.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=dest.parent) as tmp:
            candidate = Path(tmp) / dest.name
            save_file({"spectra": x[val + targets], "thin_films": y[val + targets]}, candidate)
            verify_split(candidate)
            # Concurrent jobs publish the same verified data by atomic rename.
            if not dest.exists():
                candidate.replace(dest)
    verify_split(dest)


def verify_training(cfg):
    """Check all bytes before creating a run directory. Bound scratch memory to one shard."""
    if physical_digest(Grid(cfg).manifest) != SPLIT["physical_sha256"]:
        raise ValueError("5M token or optical material mismatch")
    paths = collect_safetensor_paths(cfg["PATHS"]["TRAIN"])
    if len(paths) < 50 or len(SPLIT["train_sha256"]) != 50:
        raise ValueError("5M needs all 50 training shards 00000 through 00049 under train/00")
    for j, (path, expected) in enumerate(zip(paths, SPLIT["train_sha256"])):
        if Path(path).name != f"realistic-{j:05d}.safetensors":
            raise ValueError(f"Incorrect training shard order at {path}")
        with safe_open(path, framework="np") as f:
            x, y = f.get_tensor("spectra"), f.get_tensor("thin_films")
            if (
                x.shape != (100000, 3, 281)
                or y.shape != (100000, 101)
                or x.dtype != "float16"
                or y.dtype != "int64"
                or digest(x, y) != expected
            ):
                raise ValueError(f"Training shard differs from the 5M audit: {path}")
        if (j + 1) % 10 == 0:
            print(f"Verified {j + 1}/50 training shards", flush=True)


def verify_manifest(manifest):
    """Enforce the complete training fingerprint at evaluation without needing the training shards."""
    train = manifest["TRAIN"]
    validation = manifest["TEST"]
    if (
        len(train) != 50
        or any(row[1:3] != [0, 100000] for row in train)
        or [row[3] for row in train] != SPLIT["train_sha256"]
        or len(validation) != 1
        or validation[0][1:] != [0, 256, SPLIT["validation_sha256"]]
        or physical_digest(manifest) != SPLIT["physical_sha256"]
    ):
        raise ValueError("Checkpoint does not match the audited 5M split")
