"""Render the Stage 1 duration benchmark from its per-brief raw and refined results."""

import argparse
import csv
import json
from pathlib import Path
from statistics import mean, median

import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages


NAMES = {"control": "Control", "final": "Final only", "early-final": "Early + final", "all": "All steps"}
COLORS = ("#607488", "#3666a3", "#008171", "#ab571d")
INK = "#183348"


def measure(rows, mode):
    arms = [r["arms"][mode] for r in rows]
    raw = [a["raw"] for a in arms]
    refined = [a["refined"] for a in arms]
    draws = [d for a in raw for d in a["draws"]]
    nm = sum(d["total_nm"] for d in draws)
    thin = sum(d["too_thin"] for d in draws)
    return dict(
        briefs=len(rows), draws=len(draws), empty=sum(not d["layers"] for d in draws),
        valid=sum(d["valid"] and d["layers"] > 0 for d in draws),
        over_limit=sum(d["layers"] > r["limit"] for r, a in zip(rows, raw) for d in a["draws"]),
        thin=thin, thin_per_100nm=100 * thin / nm if nm else None,
        mean_nm=nm / len(draws), mean_layers=mean(d["layers"] for d in draws),
        optical=sum(a["draws"][a["optical_index"]]["passed"] for a in raw),
        raw_mae=mean(a["draws"][a["optical_index"]]["target_mae"] for a in raw),
        direct=sum(any(d["layers"] and d["valid"] and d["passed"] for d in a["draws"]) for a in raw),
        cleaned=sum(a["start_best"]["passed"] for a in refined),
        refined=sum(a["winner"]["passed"] for a in refined),
        refined_mae=mean(a["winner"]["target_mae"] for a in refined),
        mean_calls=mean(a["calls"] for a in refined),
        generation_s=median(a["generation_seconds"] for a in refined),
        raw_s=median(a["raw_seconds"] for a in arms), refiner_s=median(a["seconds"] for a in refined))


def render(folder, suite_path=Path("data/anchored_development_v1/suite.json"), *, baseline=None):
    def read(path):
        return json.loads(path.read_text(encoding="utf-8"))

    suite = read(suite_path)
    summary = read(folder / "summary.json")
    protocol = summary["protocol"]
    if protocol["suite_id"] != suite["id"] or len(suite["briefs"]) != 48:
        raise ValueError("Expected the same 48-brief suite as the benchmark.")
    names = NAMES
    title = "Minimum-duration decoding"
    saved_groups = summary["groups"]
    if protocol.get("cap_layers"):
        if baseline is None:
            raise ValueError("Supply --baseline pointing to the original duration benchmark.")
        reference = read(baseline / "summary.json")
        expected = dict(reference["protocol"], modes=["final"], cap_layers=True,
                        maximum="brief.max_layers", decoder="minimum-duration-counted-ffbs-v1")
        if expected != protocol:
            raise ValueError("Layer-cap comparison requires matching checkpoint, suite and sampling settings.")
        names = {"control": "Control", "final": "Final only", "capped": "Final + cap"}
        title = "Final-step layer limits"
        saved_groups = {g: dict(reference["groups"][g], capped=v["final"]) for g, v in saved_groups.items()}
    rows = []
    for brief in suite["briefs"]:
        row = read(folder / "results" / (brief["id"] + ".json"))
        if "capped" in names:
            old = read(baseline / "results" / (brief["id"] + ".json"))
            capped = row["arms"]["final"]
            original = old["arms"]["final"]["raw"]
            if any(original["generation"][k] != capped["raw"]["generation"][k]
                   for k in ("hint_bins", "capacity_bins")):
                raise ValueError(f"Allocation mismatch for {brief['id']}.")
            if not protocol.get("constraint_conditioning"):
                for a, b in zip(original["draws"], capped["raw"]["draws"], strict=True):
                    if a["layers"] <= brief["max_layers"] and a["design"] != b["design"]:
                        raise ValueError(f"Previously legal proposal changed for {brief['id']}.")
            row["arms"] = dict(old["arms"], capped=capped)
        row["limit"] = brief["max_layers"]
        rows.append(row)
    groups = {"all": rows, **{f: [r for r in rows if r["family"] == f] for f in summary["groups"] if f != "all"}}
    stats = {g: {m: measure(items, m) for m in names} for g, items in groups.items()}
    for g, values in stats.items():
        for m, v in values.items():
            saved = saved_groups[g][m]
            if v["direct"] != saved["raw"]["valid_nonempty_passes"] or v["refined"] != saved["refined"]["passes"]:
                raise ValueError(f"Pass counts disagree with saved summary: {g}, {m}")
    with (folder / "comparison.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["group", "mode", *stats["all"]["control"]])
        for g, values in stats.items():
            for mode, metrics in values.items():
                writer.writerow([g, mode, *metrics.values()])
        for row in rows:
            for mode in names:
                writer.writerow([row["id"], mode, *measure([row], mode).values()])

    fig, axes = plt.subplots(2, 3, figsize=(17.5, 11))
    fig.subplots_adjust(left=.095, right=.985, bottom=.427, top=.827, wspace=.46, hspace=.55)
    fig.text(.034, .93, "Anchored depth field    /    " + title, size=22, weight="bold", color=INK)
    fig.text(.034, .878, f"Step {protocol['step']:,}    |    48 paired briefs    |    MC8    |    16 steps    |    "
             "Material T: 1, 0.75, 0.5, 0.15    |    VOID and depth T: 1    |    Up to 32 refinement calls", size=11)
    panels = [
        ("Valid nonempty proposals / 384", "valid", "d"),
        ("Layers below minimum", "thin", "d"),
        ("Over layer limit / 384", "over_limit", "d"),
        ("Direct passes / 48", "direct", "d"),
        ("Refined passes / 48", "refined", "d"),
        ("Refined target-band MAE", "refined_mae", ".5f"),
    ]
    for ax, (title, key, fmt) in zip(axes.flat, panels):
        ax.set_title(title, loc="left", fontsize=12, weight="bold", color=INK, pad=10)
        values = [v[key] for v in stats["all"].values()]
        bars = ax.barh(list(names.values()), values, color=COLORS, height=.57)
        ax.bar_label(bars, labels=[format(v, fmt) for v in values], padding=5, weight="bold", color=INK)
        ax.set_xlim(0, (max(values) or 1) * 1.35)
        ax.invert_yaxis()
        ax.spines[:].set_visible(False)
        ax.set_xticks([])
        ax.tick_params(length=0)

    columns = ["Endpoint", "Mean nm", "Layers", "Empty", "Optical", "Raw MAE", "Cleaned", "Absorber",
               "Filter", "Gen (s)", "Raw (s)", "Refine (s)"]
    table_rows = []
    for mode, name in names.items():
        v = stats["all"][mode]
        families = [next(items[mode] for g, items in stats.items() if g.startswith(k)) for k in ("semi", "protected")]
        table_rows.append([name, f"{v['mean_nm']:.1f}", f"{v['mean_layers']:.2f}", v["empty"],
                           v["optical"], f"{v['raw_mae']:.5f}", v["cleaned"],
                           *[f"{a['refined']}/{a['briefs']}" for a in families],
                           *[f"{v[k]:.3f}" for k in ("generation_s", "raw_s", "refiner_s")]])
    fig.text(.034, .361, "Raw geometry, optical performance and median seconds per brief", size=14, weight="bold", color=INK)
    ax = fig.add_axes([.034, .183, .932, .154])
    ax.axis("off")
    table = ax.table(cellText=table_rows, colLabels=columns, cellLoc="center", bbox=[0, 0, 1, 1])
    table.auto_set_font_size(False)
    table.set_fontsize(10.3)
    for (r, c), cell in table.get_celld().items():
        cell.set_edgecolor("white")
        cell.set_facecolor(INK if not r else "#eaf0f3" if r % 2 else "#f4f7f8")
        if not r or not c:
            cell.set_text_props(color="white" if not r else COLORS[r-1], weight="bold")
    notes = [
        "Final only: step 16. Early + final: steps 1-8 and 16. All steps: 1-16. The decoder enforces minimum run length, not a layer-count limit.",
        "Optical and raw MAE ignore fabrication limits. Direct requires one compliant nonempty optical pass. Cleaned precedes thickness tuning. Family counts are refined.",
        "Generation includes decoding and assembly. Raw MC8 scoring is separate from the 32-call budget. Timings overlap across workers and should not be added.",
    ]
    if "capped" in names:
        notes[0] = ("Both final decoders enforce 20 nm on step 16. Final + cap shares a maximum across all editable gaps: "
                    "5 layers for absorbers, 6 for filters.")
        if protocol.get("constraint_conditioning") == "when-structured":
            notes[0] = ("Both final decoders condition on and enforce 20 nm. Final + cap also conditions on and enforces "
                        "5 layers for absorbers, 6 for filters, across all editable gaps.")
        elif protocol.get("constraint_conditioning"):
            notes[0] = ("Both final decoders enforce 20 nm. Final + cap also conditions the denoiser and enforces "
                        "5 layers for absorbers, 6 for filters, across all editable gaps.")
    for i, note in enumerate(notes):
        fig.text(.034, .124 - i * .041, note, size=10.4, color=INK)
    fig.savefig(folder / "dashboard.png", dpi=105)
    with PdfPages(folder / "dashboard.pdf") as pdf:
        pdf.savefig(fig)
    return fig


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--suite", type=Path, default=Path("data/anchored_development_v1/suite.json"))
    parser.add_argument("--baseline", type=Path, help="Original four-arm duration results for a capped comparison.")
    args = parser.parse_args()
    render(args.folder, args.suite, baseline=args.baseline)
