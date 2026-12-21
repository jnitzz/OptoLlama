"""Offline analysis of paired Stage 1 JSON exports. Only NumPy and Matplotlib required."""

import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

METHODS = ("masked", "uniform")
COLORS = ("#156384", "#d26024")


def read(path):
    """Read a JSON export."""
    return json.loads(path.read_text(encoding="utf-8"))


def load(paths):
    """Reject accidental pairing of incompatible experiments."""
    runs = {}
    reference = None
    for path in paths:
        report = read(path)
        root = path.parent
        cfg = read(root / "config.json")
        meta = read(root / "metadata.json")
        key = (report["method"], report["seed"])
        if key in runs or key != (cfg["EXPERIMENT"]["METHOD"], cfg["SEED"]):
            raise ValueError(f"Duplicate or misidentified run {path}")
        signature = [report[k] for k in ("settings", "step", "wl", "nk_sha256")]
        signature += [
            report.get("manifest"),
            meta["source"],
            report["hardware"]["source"],
            *[(info["gpu"], info["packages"]) for info in (meta, report["hardware"])],
            [(t["name"], t["target"], t["rules"]) for t in report["targets"]],
            meta["model_config"],
            meta["manifest"],
            cfg["DATA_LOADING"],
            cfg["DEPTH_FIELD"],
            cfg["OPTIMIZATION"],
        ]
        if reference is not None and reference != signature:
            raise ValueError(f"Unmatched data, training, or evaluation conditions at {path}")
        reference = signature
        history = [r for r in read(root / "history.json") if r["step"] <= report["step"]]
        if not history or history[-1]["step"] != report["step"]:
            raise ValueError(f"Missing history at {path}")
        runs[key] = (history, report)
    seeds = sorted({s for _, s in runs})
    if set(runs) != {(m, s) for m in METHODS for s in seeds}:
        raise ValueError("Provide both methods once for every seed")
    return runs, seeds


def paired(delta):
    """Crossed bootstrap over seeds and targets, preserving method pairs."""
    rng = np.random.default_rng(42)
    a, b = delta.shape
    samples = []
    for _ in range(2000):
        samples.append(delta[rng.integers(a, size=(a, 1)), rng.integers(b, size=b)].mean())
    return dict(mean=float(delta.mean()), ci95=np.quantile(samples, [0.025, 0.975]).tolist(), pairs=a * b)


def frontier(rows):
    """Return indices nondominated on nominal MAE and total thickness."""
    best = np.inf
    ids = []
    for j in sorted(range(len(rows)), key=lambda i: (rows[i]["nm"], rows[i]["mae"])):
        if rows[j]["checks"]["valid"] and rows[j]["mae"] < best:
            ids.append(j)
            best = rows[j]["mae"]
    return ids


def reconstruction(out, label, targets, wl):
    """Show the same target and the best design for each method."""
    fig, axes = plt.subplots(2, 2, figsize=(11, 6), height_ratios=[3, 1], layout="constrained")
    names = sorted({r["material"] for t in targets for r in t["candidates"][t["budgets"][-1]["best_index"]]["runs"]})
    for j, t in enumerate(targets):
        c = t["candidates"][t["budgets"][-1]["best_index"]]
        top, bottom = axes[:, j]
        for k, channel in enumerate("RAT"):
            top.plot(wl, t["target"][k], "--", color=f"C{k}", alpha=0.55)
            top.plot(wl, c["prediction"][k], color=f"C{k}", label=channel)
        top.set(title=f"{METHODS[j]}  ·  MAE {c['mae']:.3f}", xlabel="Wavelength (nm)", ylim=(-0.02, 1.05))
        top.legend(ncol=3, loc="lower right")
        pos = 0
        for r in c["runs"]:
            width = r["thickness_nm"]
            bottom.axvspan(pos, pos + width, color=plt.cm.tab20(names.index(r["material"])), linewidth=0)
            pos += width
        bottom.set(xlim=(0, max(pos, 1)), yticks=[], xlabel=f"Depth (nm)  ·  {c['layers']} layers")
    fig.suptitle(f"{t['name']}  ·  dashed target, solid prediction")
    fig.legend(
        [matplotlib.patches.Patch(color=plt.cm.tab20(i)) for i in range(len(names))],
        names,
        loc="outside lower center",
        ncol=10,
        fontsize=8,
    )
    fig.savefig(out / f"{label}.png", dpi=140)
    plt.close(fig)


def analyze(paths, out):
    """Aggregate paired spectra, cost, constraint and robustness measurements."""
    runs, seeds = load(paths)
    out.mkdir(parents=True, exist_ok=True)
    ref = runs["masked", seeds[0]][1]
    budgets = ref["settings"]["budgets"]
    wl = ref["wl"]
    fig, axes = plt.subplots(3, 3, figsize=(14, 11), layout="constrained")
    cost, ax = plt.subplots(2, 2, figsize=(11, 8), layout="constrained")
    result = dict(seeds=seeds, inputs=list(map(str, paths)), methods={}, uniform_minus_masked={})
    values = {}
    bins = np.histogram_bin_edges([t["candidates"][0]["mae"] for _, r in runs.values() for t in r["targets"]], bins=15)
    for m, color in zip(METHODS, COLORS):
        groups = [runs[m, s][1]["targets"] for s in seeds]
        targets = [t for group in groups for t in group]
        for s in seeds:
            h = runs[m, s][0]
            val = [r for r in h if "val_loss" in r]
            for a, data, x, y in [
                (axes[0, 0], h, "step", "train_loss"),
                (axes[0, 1], val, "step", "val_loss"),
                (axes[0, 2], val, "seconds", "val_mae"),
            ]:
                a.plot([r[x] for r in data], [r[y] for r in data], ".-", color=color, alpha=0.8)
        summary = []
        for i, n in enumerate(budgets):
            b = [t["budgets"][i] for t in targets]
            for metric in ("mae", "success"):
                values[m, n, metric] = np.array([r[metric] for r in b], float).reshape(len(seeds), -1)
            summary.append(
                dict(
                    n=n,
                    **{k: float(np.mean([r[k] for r in b])) for k in ("mae", "success", "duplicate_rate", "evaluations")},
                    diversity=float(np.mean([r["diversity"] for r in b])) if n > 1 else None,
                )
            )
        selected = [t["candidates"][t["budgets"][-1]["best_index"]] for t in targets]
        all_rows = [c for t in targets for c in t["candidates"]]
        checks = {
            k: float(np.mean([r["checks"][k] for r in all_rows if k in r["checks"]]))
            for k in sorted({k for r in all_rows for k in r["checks"]})
        }
        result["methods"][m] = dict(
            budgets=summary,
            checks=checks,
            pareto=[dict(seed=s, name=t["name"], indices=frontier(t["candidates"])) for s, g in zip(seeds, groups) for t in g],
            latency_per_candidate_s=float(np.mean([t["generation_s"] for t in targets]) / max(budgets)),
            single={
                k: float(np.mean([t["candidates"][0][k] for t in targets]))
                for k in ("mae", "rmse", "roi_mae", "layers", "nm", "peak_R_error", "peak_R_shift_nm")
            },
            training=[dict(seed=s, **runs[m, s][0][-1]) for s in seeds],
        )
        axes[1, 0].hist(values[m, 1, "mae"].ravel(), bins=bins, color=color, alpha=0.55, label=m)
        axes[1, 2].plot(budgets, [r["mae"] for r in summary], "o-", color=color)
        axes[2, 0].plot([r["evaluations"] for r in summary], [r["success"] for r in summary], "o-", color=color)
        axes[2, 1].plot(wl, np.mean([c["wavelength_mae"] for c in selected], 0), color=color)
        sigma = [0] + ref["settings"]["sigma_nm"]
        axes[2, 2].plot(sigma, np.mean([[c["mae"]] + [d["mae"] for d in c["robustness"]] for c in selected], 0), "o-", color=color)
        ax[0, 0].plot(budgets, [r["duplicate_rate"] for r in summary], "o-", color=color)
        ax[0, 1].plot(budgets[1:], [r["diversity"] for r in summary[1:]], "o-", color=color)
        dx = -0.2 if m == "masked" else 0.2
        ax[1, 0].bar(np.arange(len(checks)) + dx, list(checks.values()), 0.4, color=color, label=m)
        ax[1, 0].set_xticks(range(len(checks)), checks.keys(), rotation=35, ha="right")
        t = targets[0]
        rows = t["candidates"]
        ax[1, 1].scatter([c["nm"] for c in rows], [c["mae"] for c in rows], color=color, alpha=0.5)
        ids = frontier(rows)
        ax[1, 1].plot([rows[i]["nm"] for i in ids], [rows[i]["mae"] for i in ids], "o-", color=color)
    for n in budgets:
        result["uniform_minus_masked"][n] = {
            k: paired(values["uniform", n, k] - values["masked", n, k]) for k in ("mae", "success")
        }
    a, b = [values[m, max(budgets), "mae"].ravel() for m in METHODS]
    axes[1, 1].scatter(a, b, color="#34465c", s=16)
    limit = max(a.max(), b.max(), 0.001)
    axes[1, 1].plot([0, limit], [0, limit], "k--", alpha=0.4)
    for axis, (x, y) in zip(
        [*axes.flat, *ax.flat],
        [
            ("Update", "Train CE"),
            ("Update", "Validation CE"),
            ("Wall seconds", "Validation sample MAE"),
            ("First-draw MAE", "Targets × seeds"),
            ("Masked best MAE", "Uniform best MAE"),
            ("Candidates", "Best MAE"),
            ("Candidate evaluations", "Success fraction"),
            ("Wavelength (nm)", "Best absolute error"),
            ("Thickness SD (nm)", "Perturbed MAE"),
            ("Candidates", "Duplicate fraction"),
            ("Candidates", "Pairwise spectral MAE"),
            ("Requirement", "Satisfaction fraction"),
            ("First target thickness (nm)", "MAE and Pareto frontier"),
        ],
    ):
        axis.set(xlabel=x, ylabel=y)
        axis.grid(alpha=0.15)
    axes[1, 0].legend()
    ax[1, 0].legend()
    for f, name in [(fig, "comparison"), (cost, "constraints")]:
        f.savefig(out / f"{name}.png", dpi=140)
        plt.close(f)
    order = np.argsort((a + b) / 2)
    examples = [("median", order[len(order) // 2]), ("worst", order[-1])]
    failure = (values["masked", max(budgets), "success"] * values["uniform", max(budgets), "success"]).ravel() == 0
    if failure.any():
        examples.append(("failure", order[failure[order]][0]))
    for label, index in examples:
        seed_idx, target_idx = divmod(int(index), len(ref["targets"]))
        pair = [runs[m, seeds[seed_idx]][1]["targets"][target_idx] for m in METHODS]
        reconstruction(out, label, pair, wl)
        result[label] = dict(seed=seeds[seed_idx], target=pair[0]["name"])
    result["failures"] = [
        dict(method=m, seed=s, target=t["name"])
        for (m, s), (_, r) in runs.items()
        for t in r["targets"]
        if not t["budgets"][-1]["success"]
    ]
    (out / "summary.json").write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reports", type=Path, nargs="+")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    analyze(args.reports, args.out)
