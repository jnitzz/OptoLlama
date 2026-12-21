"""Plan one matched horizon from measured calibration histories (standard library)."""

import argparse
import json
import math
from pathlib import Path


def estimate(rows, hours, validate=1000, checkpoint=1000, reserve=900, margin=0.1):
    """Charge startup, warmup, measured I/O, periodic work and final save."""
    if len(rows) < 2 or not rows[-1]["complete"] or min(validate, checkpoint, hours) <= 0 or not 0 <= margin < 1 or reserve < 0:
        raise ValueError("Need a completed calibration and valid budget")
    steady = rows[1:]
    step = sum(r["train_s"] for r in steady) / sum(r["steps"] for r in steady)
    val = max(r["validation_s"] for r in rows)
    save = max(r["checkpoint_s"] for r in rows)
    if min(step, val, save) <= 0:
        raise ValueError("Missing validation, checkpoint or training measurement")
    startup = sum(r["startup_s"] for r in rows) + max(0, rows[0]["train_s"] - rows[0]["steps"] * step)
    uncharged = max(
        0, rows[-1]["seconds"] - sum(r["train_s"] + r["validation_s"] + r["checkpoint_s"] + r["startup_s"] for r in rows)
    )
    step += uncharged / rows[-1]["step"]
    available = (hours * 3600 - reserve - startup) * (1 - margin)
    lo, hi = 0, max(0, int(available / step))
    while lo < hi:
        n = (lo + hi + 1) // 2
        if n * step + math.ceil(n / validate) * val + math.ceil(n / checkpoint) * save <= available:
            lo = n
        else:
            hi = n - 1
    if not lo:
        raise ValueError("No complete update fits")
    return dict(
        steps=lo,
        step_s=step,
        validation_s=val,
        checkpoint_s=save,
        startup_s=startup,
        peak_bytes=max(r.get("peak_bytes") or 0 for r in rows),
    )


def main():
    """Report separate caps and their conservative common step count."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("history", type=Path, nargs="+")
    for option, default in (("validate", 1000), ("checkpoint", 1000), ("reserve", 900), ("margin", 0.1)):
        p.add_argument("--" + option, type=type(default), default=default)
    args = vars(p.parse_args())
    logs = {str(path): json.loads(path.read_text()) for path in args.pop("history")}
    results = {}
    for hours in (24, 48, 72):
        caps = {k: estimate(v, hours, **args) for k, v in logs.items()}
        results[hours] = dict(caps=caps, common_steps=min(v["steps"] for v in caps.values()))
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
