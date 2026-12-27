"""Reproduce the 5M pilot split audit from the original dataset, on CPU only.

Run python -m scripts.stage1_audit_5m from the repository root. No files are
written unless --output specifies a new manifest. Reads 50 training shards.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open

from jobscripts.stage1.heldout1000 import ROWS, SLICE, START, STOP
from optollama.data.dataset import collect_safetensor_paths
from optollama.stage1.data import Grid
from optollama.stage1.settings import settings
from scripts.stage1_5m import digest, physical_digest


def select_rows(keys, blocked, pilot_rows, reserve):
    """Keep row positions and replace collisions with unused reserve rows."""
    used = set()
    replacements = {}
    # Do not draw replacements that duplicate any original test or validation row.
    original = {key for row in keys[:reserve] for key in row}
    spare = iter(range(reserve, len(keys)))
    selected = []
    for i in [*range(256), *pilot_rows]:
        j = i
        if i in blocked or used.intersection(keys[i]):
            j = next(
                (k for k in spare if k not in blocked and not original.intersection(keys[k]) and not used.intersection(keys[k])),
                None,
            )
            if j is None:
                raise ValueError("Insufficient independent replacement rows")
            replacements[str(i)] = j
        used.update(keys[j])
        selected.append(j)
    return replacements, selected[:256], selected[256:]


def audit():
    """Find exact matches against all training shards and fingerprint the clean split."""
    torch.set_num_threads(2)
    cfg = settings("24h", "masked")
    grid = Grid(cfg)
    paths = collect_safetensor_paths(cfg["PATHS"]["TRAIN"])
    test = collect_safetensor_paths(cfg["PATHS"]["TEST"])[0]
    with safe_open(test, framework="np") as f:
        x = f.get_slice("spectra")[:1536]
        y = f.get_slice("thin_films")[:1536]
    if digest(x[START:STOP], y[START:STOP]) != SLICE:
        raise ValueError("Unexpected 1M test slice")
    fields = grid.raster(torch.from_numpy(y).long()).byte().numpy()
    keys = [(a.tobytes(), b.tobytes(), c.tobytes()) for a, b, c in zip(x, y, fields)]
    lookups = [dict() for _ in range(3)]
    for i, row in enumerate(keys):
        for d, key in zip(lookups, row):
            d.setdefault(key, set()).add(i)

    # A matching raster necessarily has the same first material and total width.
    # Rasterize all candidates passing this cheap filter, including empty stacks.
    widths = grid.widths.numpy()
    labels = grid.labels.numpy()
    possible = np.zeros((256, grid.bins + 1), dtype=bool)
    possible[fields[:, 0], (fields != grid.vocab.void_id).sum(1)] = True
    blocked = set()
    hashes = []
    for j, path in enumerate(paths[:50]):
        if Path(path).name != f"realistic-{j:05d}.safetensors":
            raise ValueError(path)
        with safe_open(path, framework="np") as f:
            a = f.get_tensor("spectra")
            b = f.get_tensor("thin_films")
            if a.shape != (100000, 3, 281) or b.shape != (100000, 101) or a.dtype != x.dtype or b.dtype != y.dtype:
                raise ValueError(path)
            hashes.append(digest(a, b))
            for start in range(0, len(b), 2048):
                tokens = b[start : start + 2048]
                if tokens.min() < 0 or tokens.max() >= len(widths):
                    raise ValueError(path)
                active = (tokens == grid.special["eos"]).cumsum(1) == 0
                total = (widths[tokens] * active).sum(1)
                candidates = possible[labels[tokens[:, 0]], total] | (widths[tokens[:, 0]] == 0)
                raster = grid.raster(torch.from_numpy(tokens[candidates]).long()).byte().numpy()
                for lookup, batch in zip(lookups, (a[start : start + 2048], tokens, raster)):
                    for row in batch:
                        matches = lookup.get(row.tobytes())
                        if matches:
                            blocked.update(matches)
        if (j + 1) % 10 == 0:
            print(f"Audited {j + 1}/50 shards", flush=True)
    if len(hashes) != 50:
        raise ValueError("Expected 50 shards")
    replacements, val, test_ids = select_rows(keys, blocked, ROWS, STOP)
    return dict(
        train_sha256=hashes,
        source_rows=len(x),
        source_sha256=digest(x, y),
        physical_sha256=physical_digest(grid.manifest),
        replacements=replacements,
        validation_sha256=digest(x[val], y[val]),
        benchmark_sha256=digest(x[test_ids], y[test_ids]),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = audit()
    print("Replaced rows", result["replacements"])
    if args.output:
        with args.output.open("x", encoding="utf-8") as f:
            print(json.dumps(result, indent=2), file=f)
    elif result != json.loads(Path("configs/stage1/split5m.json").read_text()):
        raise SystemExit("Local data differs from the committed split")
