"""Generate the H100 pipeline figure and three-device component timing table."""

import argparse
import csv
import json
import re
from pathlib import Path

import matplotlib.pyplot as plt

from figscripts.utils import style
from figscripts.utils.calibration_scan import RESULTS, figure_settings, load_points, load_scan
from figscripts.utils.model_names import (
    CKF_TRACKS,
    GNN,
    GRAPH_FILTER,
    GRAPH_MF,
    ROPE_FILTER,
    ROPE_MF,
    VANILLA_FILTER,
    WINDOW_512,
    WINDOW_2048,
    display,
)
from figscripts.utils.report_data import load_snapshot

SCAN_LABELS = {
    "edgegeo_dynknn": "EdgeGeo + dynKNN",
    "acorn": "GNN",
    "edgegeo": "EdgeGeo",
    "flexgeo": "FlexGeo",
    "window2048_continued": "MaskFormer",
}
STAGES = {
    "GNN": ("modulemap", "gnn128", "fastwalk"),
    "EdgeGeo": ("modulemap", "edge_filter", "edgegeo"),
    "EdgeGeo + dynKNN": ("modulemap", "edge_filter", "edgegeo_dynknn"),
    "EdgeGeo, no filter": ("modulemap", "edgegeo_nofilter"),
    "FlexGeo": ("flex_filter", "flexgeo"),
    "FlexGeo, no filter": ("flexgeo_nofilter",),
    "MaskFormer": ("published_filter", "vanilla2048"),
}
# Colours and markers follow the shared paper style (utils/style.py), as in the calibration figure.
C, M = style.COLOURS, style.MARKERS
ROWS = (
    ("GNN", C["acorn"], M["acorn"]),
    ("EdgeGeo", C["edgegeo"], M["edgegeo"]),
    ("EdgeGeo + dynKNN", C["edgegeo_dynknn"], M["edgegeo_dynknn"]),
    ("FlexGeo", C["box"], M["box"]),
    ("FlexGeo, no filter", C["box"], M["box"]),
    ("MaskFormer", C["window_rope"], M["window_rope"]),
    ("CKF", "#222222", "o"),
)
NAMES = {
    "modulemap": "Map",
    "gnn128": "GNN",
    "fastwalk": "Walk",
    "edge_filter": "Filter",
    "flex_filter": "Filter",
    "published_filter": "Filter",
    "edgegeo": "Track-finder",
    "edgegeo_dynknn": "Track-finder",
    "edgegeo_nofilter": "Track-finder",
    "flexgeo": "Track-finder",
    "flexgeo_nofilter": "Track-finder",
    "vanilla2048": "Track-finder",
}


LATENCY_SCRIPT = RESULTS.parent / "benchmark_paper_latency.sh"
# FastWalkthrough CC threshold of the timed GNN call (results/compute-performance/README.md).
TIMED_CC_THRESHOLD = 0.03


def checkpoint_updates(artifact):
    """Training updates of a registered checkpoint, from its filename in models/manifest.json."""
    lock = json.loads((RESULTS.parents[1] / "models/manifest.json").read_text())["artifacts"]
    match = re.search(r"step-?0*(\d+)", lock[artifact]["filename"])
    if not match:
        raise ValueError(f"No update count in {artifact}")
    return int(match[1])


def updates_label(updates):
    return f"{updates / 1e6:g}M" if updates >= 1e6 else f"{updates / 1e3:g}k"


def checkpoint_label(artifacts, name):
    updates = {checkpoint_updates(artifact) for artifact in artifacts}
    if len(updates) != 1:
        raise ValueError(f"{name} checkpoints differ in updates: {sorted(updates)}")
    return updates_label(updates.pop())


def footer():
    """Checkpoints of the efficiency columns (calibration scan) and of the timed components (latency launcher)."""
    models = load_scan("inclusive", load_points())["models"]
    maskformer = [models[key][0] for key in SCAN_LABELS if key != "acorn"]
    points = load_points()
    (gnn,) = [points[p] for p in figure_settings()["chosen"] if points[p]["model"] == "acorn"]
    declared = dict(
        line.split()[1:4:2] for line in LATENCY_SCRIPT.read_text().splitlines() if line.startswith("network ")
    )
    timed = [
        declared[stage]
        for row in ("EdgeGeo", "FlexGeo", "MaskFormer")
        for stage in STAGES[row]
        if stage in declared and declared[stage].startswith("checkpoint.maskformer.")
    ]
    return (
        f"Performance columns: {GRAPH_MF}, {ROPE_MF} and {WINDOW_2048} at "
        f"{checkpoint_label(maskformer, 'MaskFormer')} updates; GNN at {checkpoint_label([models['acorn'][0]], 'GNN')} "
        f"updates, CC threshold {float(gnn['score_cut_cc']):g}. Latency: the same architectures at "
        f"{checkpoint_label(timed, 'timed MaskFormer')} and {checkpoint_label([declared['gnn128']], 'timed GNN')} "
        f"updates, CC threshold {TIMED_CC_THRESHOLD:g}."
    )


def timings(device):
    with (RESULTS / "compute-performance" / f"latency-{device}.csv").open() as stream:
        return {r["component"]: r for r in csv.DictReader(stream) if r["status"] == "ok"}


def scan_metrics(cohort):
    scan = load_scan(cohort, load_points())
    selected = set(figure_settings()["chosen"])
    rows = {
        SCAN_LABELS[row["point"]["model"]]: row["counts"]
        for row in scan["results"]
        if row["point"]["id"] in selected and row["point"]["model"] in SCAN_LABELS
    }
    if "reference" in scan:
        rows["CKF"] = scan["reference"]
    return {
        label: tuple(100 * counts[key][0] / counts[key][1] for key in ("proto@tight/efficiency", "proto/fake_ratio"))
        for label, counts in rows.items()
    }


# Rows of the selection table (tab:selection_metrics, detailed-pu200 snapshot) for the efficiency and fake-rate panels.
TABLE_ROWS = {
    "NewGNN": "GNN",
    "EdgeGeo": "EdgeGeo",
    "DynKnn": "EdgeGeo + dynKNN",
    "FlexGeo": "FlexGeo",
    "MaskFormer": "MaskFormer",
    "Published": "CKF",
}


def table_metrics():
    """Technical tight efficiency and loose fake rate of tab:selection_metrics, on the detailed test events."""
    snapshot = load_snapshot(RESULTS / "pattern-recognition/detailed-pu200.json.zst")
    metrics = {}
    for model in snapshot["models"]:
        if model["tag"] in TABLE_ROWS:
            rates = (
                model["rates"]["proto/technical/tight"]["efficiency"],
                model["rates"]["proto/technical/very_loose"]["fake_rate"],
            )
            metrics[TABLE_ROWS[model["tag"]]] = tuple(100 * r["accepted"] / r["total"] for r in rates)
    if set(metrics) != set(TABLE_ROWS.values()):
        raise ValueError(f"selection-table rows missing: {set(TABLE_ROWS.values()) - set(metrics)}")
    for name, (inclusive, fake_rate, _) in filterless_metrics().items():
        metrics[name] = (inclusive, fake_rate)
    return metrics


# Trackers without a hit filter: not in tab:selection_metrics or the calibration scan, so their
# panels use tab:filter_swap, on the 9,881 test events (the 9,998 without the 117 development events); the pT >= 10 GeV
# panel uses the efficiency_pt_gt10 counts of the same results (trackeff_vs_pT bins from 10 GeV, with overflow).
# Only RopeMF is shown without a hit filter (a single-model pipeline).
FILTERLESS_ROWS = {"FG_nofilter_84k": "FlexGeo, no filter"}


def filterless_metrics():
    rows = json.loads((RESULTS / "filter-swap/filter-swap.json").read_text())["rows"]
    out = {}
    for tag, name in FILTERLESS_ROWS.items():
        c = rows[tag]["counts"]
        out[name] = tuple(
            100 * c[key][0] / c[key][1]
            for key in ("technical/tight/efficiency", "technical/vl/fake_rate", "technical/tight/efficiency_pt_gt10")
        )
    return out


def load_results():
    latency = {key: float(row["median_ms"]) for key, row in timings("h100-nvl").items()}
    return latency, table_metrics()


def highpt_efficiencies():
    values = {label: efficiency for label, (efficiency, _) in scan_metrics("highpt").items()}
    values.update({name: highpt for name, (_, _, highpt) in filterless_metrics().items()})
    return values


# Printed size: the figure is included at \linewidth = iopart 12pt \textwidth, so these font sizes are the printed sizes.
WIDTH, HEIGHT = 6.18, 3.75
TEXT, SMALL, TINY = 8, 7, 6.5
INK, MUTED = "#222831", "#505765"
MS_PER_CHARACTER = (
    8.5  # approximate width of one TINY character on the 0-400 ms latency axis, to keep stage labels apart
)


def draw(panel):
    latency, metrics = load_results()
    highpt = highpt_efficiencies()
    axes = panel.subplots(1, 4, gridspec_kw={"width_ratios": (2.3, 1, 1, 1)})
    panel.subplots_adjust(left=0.19, right=0.985, top=0.775, bottom=0.02, wspace=0.2)
    titles = ["Latency [ms/event]", "Efficiency [%]", "Efficiency [%]", "Fake rate [%]"]
    subtitles = ["Sum of stage medians", "Tight,\ntechnical", "Tight,\n" + r"$p_\mathrm{T}\geq10$ GeV", "Loose DM"]
    for ax, title, subtitle in zip(axes, titles, subtitles, strict=True):
        ax.set_ylim(len(ROWS) - 0.45, -0.6)
        ax.set_yticks([])
        ax.xaxis.tick_top()
        ax.tick_params(length=0, labelsize=SMALL, colors=MUTED, pad=1.5)
        ax.spines[:].set_visible(False)
        ax.grid(axis="x", color="#dde1e5", linewidth=0.6)
        ax.grid(axis="y", visible=False)
        ax.set_axisbelow(True)
        ax.text(0, 1.215, title, transform=ax.transAxes, weight="bold", fontsize=SMALL + 0.5, color=INK)
        ax.text(0, 1.2, subtitle, transform=ax.transAxes, fontsize=SMALL, color=MUTED, va="top", linespacing=1.05)
        ax.axhline(len(ROWS) - 1.45, color="#bcc1c8", lw=0.7)
    time, eff, high, fake = axes
    time.set(xlim=(0, 400), xticks=[0, 100, 200, 300])
    eff.set(xlim=(58, 101), xticks=[60, 80, 100])
    high.set(xlim=(56, 104), xticks=[60, 80, 100])
    fake.set(xlim=(0, 4.3), xticks=[0, 2, 4])
    columns = (eff, high, fake)
    ref_eff, ref_fake = metrics["CKF"]
    references = (ref_eff, highpt["CKF"], ref_fake)
    for ax, reference, end in zip(columns, references, (101, 104, 0), strict=True):
        ax.axvspan(reference, end, color="#edf3ed", zorder=-2)
        ax.axvline(reference, color="#555d65", ls="--", lw=0.8)
    for y, (name, color, _) in enumerate(ROWS):
        marker = "o"  # circles only; the colours distinguish the pipelines
        hollow = "no filter" in name
        label = {"MaskFormer": WINDOW_2048, "CKF": CKF_TRACKS, "EdgeGeo + dynKNN": f"{GRAPH_MF}-kNN"}.get(
            name, display(name)
        )
        time.text(
            -0.075,
            y,
            label,
            transform=time.get_yaxis_transform(),
            ha="right",
            va="center",
            fontsize=TEXT,
            color=INK,
            weight="normal" if hollow else "bold",
            linespacing=1.0,
        )
        time.plot(
            -0.03,
            y,
            marker=marker,
            markeredgecolor=color,
            markerfacecolor="white" if hollow else color,
            transform=time.get_yaxis_transform(),
            clip_on=False,
            ms=5.5,
            mew=1.1,
        )
        if name in STAGES:
            total = cursor = 0
            for key in STAGES[name]:
                value = latency[key]
                if key == "modulemap":  # grey first segment of every pipeline that builds the module-map graph
                    time.barh(
                        y - 0.05, value, left=total, height=0.42, color="#9098a2", edgecolor="white", linewidth=0.6
                    )
                    time.text(1, y - 0.29, NAMES[key], fontsize=TINY, color="#444c57", va="bottom")
                    cursor = 1 + MS_PER_CHARACTER * (len(NAMES[key]) + 1)
                    total += value
                    continue
                time.barh(
                    y - 0.05,
                    value,
                    left=total,
                    height=0.42,
                    color=color,
                    edgecolor="white",
                    linewidth=0.6,
                    alpha=0.55 if key.endswith("_filter") or key == "gnn128" else 1,
                )
                if key != "fastwalk":  # the GNN and walkthrough segments are too short for two labels
                    text = "GNN + Walk" if key == "gnn128" else NAMES[key]
                    start = max(total + 1, cursor)
                    time.text(start, y - 0.29, text, fontsize=TINY, color="#444c57", va="bottom")
                    cursor = start + MS_PER_CHARACTER * (len(text) + 1)
                total += value
            time.text(total + 5, y - 0.05, f"{total:.0f}", va="center", weight="bold", fontsize=SMALL, color=INK)
        else:
            if name != "CKF":  # the CKF tracks are published with the dataset and are not timed here
                time.text(2, y, "No H100 timing", va="center", color=MUTED, fontsize=SMALL)
        inclusive, fake_rate = metrics.get(name, (None, None))
        for ax, value, reference in zip(columns, (inclusive, highpt.get(name), fake_rate), references, strict=True):
            if value is None:
                ax.plot([0.42, 0.58], [y, y], transform=ax.get_yaxis_transform(), color="#9098a2", lw=0.8)
                continue
            ax.plot([reference, value], [y, y], color=color, lw=1.6, ls="--" if hollow else "-")
            ax.plot(value, y, marker=marker, ms=6, mec=color, mfc="white" if hollow else color, mew=1.1)
            # Values sit above the marker so they never collide with the reference line.
            text = f"{value:.2f}" if ax is fake else f"{value:.1f}"
            if name == "CKF":
                ax.annotate(
                    text,
                    (value, y),
                    xytext=(5, 0),
                    textcoords="offset points",
                    ha="left",
                    va="center",
                    fontsize=TINY,
                    color=INK,
                )
                continue
            right = value >= reference
            ax.annotate(
                text,
                (value, y),
                xytext=(2 if right else -2, 4),
                textcoords="offset points",
                ha="left" if right else "right",
                va="bottom",
                fontsize=TINY,
                color=INK,
            )


# (component, device) cells and H100 memory entries that were not measured; any other gap is an error.
UNMEASURED = {("modulemap", "a100-sxm4-80gb")}
UNMEASURED.update(
    {
        ("edgegeo_nofilter", "a100-sxm4-80gb"),
        ("edgegeo_nofilter", "rtx5000-ada"),
        ("flexgeo_nofilter", "a100-sxm4-80gb"),
        ("flexgeo_nofilter", "rtx5000-ada"),
    }
)
NO_MEMORY = set()


def compute_table():
    groups = (
        (("modulemap", "ModuleMap"),),
        (("edge_filter", GRAPH_FILTER), ("flex_filter", ROPE_FILTER), ("published_filter", VANILLA_FILTER)),
        (
            ("gnn128", GNN),
            ("edgegeo", f"{GRAPH_MF} track-finder"),
            ("edgegeo_dynknn", f"{GRAPH_MF}-kNN track-finder"),
            ("flexgeo", f"{ROPE_MF} track-finder"),
            ("flexgeo_nofilter", f"{ROPE_MF} track-finder, no filter"),
            ("vanilla512", WINDOW_512),
            ("vanilla2048", WINDOW_2048),
        ),
        (("cc", "CC"), ("ccjr", r"CC\&JR"), ("fastwalk", "FastWalkthrough")),
    )
    devices = {name: timings(name) for name in ("h100-nvl", "a100-sxm4-80gb", "rtx5000-ada")}
    with (RESULTS / "compute-performance/memory-h100-nvl.csv").open() as stream:
        peaks = {r["component"]: int(r["peak_allocated_bytes"]) for r in csv.DictReader(stream)}
    lines = [
        r"\begin{tabular}{lrrrr}",
        r"\toprule",
        r"Component & H100 NVL & A100 SXM4 & RTX 5000 Ada & Peak [GiB] \\",
        r"\midrule",
    ]
    for index, group in enumerate(groups):
        if index:
            lines.append(r"\addlinespace")
        for key, label in group:
            cells = [label]
            for device, rows in devices.items():
                if (key not in rows) != ((key, device) in UNMEASURED):
                    raise ValueError(
                        f"{key} on {device}: measured {key in rows}, expected {(key, device) not in UNMEASURED}"
                    )
                if key not in rows:
                    cells.append("")
                    continue
                median, low, high = (float(rows[key][k]) for k in ("median_ms", "p16_ms", "p84_ms"))
                cells.append(f"{median:.0f} [{low:.0f}, {high:.0f}]")
            if (key not in peaks) != (key in NO_MEMORY):
                raise ValueError(f"{key}: H100 memory present {key in peaks}, expected {key not in NO_MEMORY}")
            cells.append(f"{peaks[key] / 2**30:.2f}" if key in peaks else "")
            lines.append(" & ".join(cells) + r" \\")
    return "\n".join([*lines, r"\bottomrule", r"\end{tabular}", ""])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    plt.rcParams["pdf.fonttype"] = 42
    args.output.mkdir(parents=True, exist_ok=True)
    fig = plt.figure(figsize=(WIDTH, HEIGHT))
    draw(fig)
    # The checkpoints and cohorts are stated in the caption (sections/compute.tex), not inside the figure.
    print(footer())
    fig.savefig(args.output / "compute_headline_h100.pdf")
    plt.close(fig)
    (args.output / "refresh_compute.tex").write_text(compute_table())


if __name__ == "__main__":
    main()
