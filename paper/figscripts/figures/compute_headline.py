"""Generate the H100 pipeline figure and three-device component timing table."""
import argparse
import csv
import json
import re
from pathlib import Path

import matplotlib.pyplot as plt

from figscripts.utils.calibration_scan import RESULTS, figure_settings, load_points, load_scan
from figscripts.utils.model_names import CKF_TRACKS, GNN, WINDOW_512, WINDOW_2048
from figscripts.utils.report_data import load_snapshot

SCAN_LABELS = {"edgegeo_dynknn": "EdgeGeo + dynKNN", "acorn": "GNN", "edgegeo": "EdgeGeo", "flexgeo": "FlexGeo", "window2048_continued": "MaskFormer"}
STAGES = {
    "GNN": ("modulemap", "gnn128", "fastwalk"),
    "EdgeGeo": ("modulemap", "edge_filter", "edgegeo"),
    "EdgeGeo + dynKNN": ("modulemap", "edge_filter", "edgegeo_dynknn"),
    "EdgeGeo, no filter": ("modulemap", "edgegeo_nofilter"),
    "FlexGeo": ("flex_filter", "flexgeo"),
    "FlexGeo, no filter": ("flexgeo_nofilter",),
    "MaskFormer": ("published_filter", "vanilla2048"),
}
ROWS = (
    ("GNN", "#7955a5", "^"), ("EdgeGeo", "#3974ab", "o"),
    ("EdgeGeo + dynKNN", "#5cc8b5", "v"),
    ("EdgeGeo, no filter", "#3974ab", "o"), ("FlexGeo", "#39835b", "s"),
    ("FlexGeo, no filter", "#39835b", "s"), ("MaskFormer", "#ab5059", "D"),
    ("CKF", "#333333", "P"),
)
NAMES = {"modulemap": "Map", "gnn128": "GNN", "fastwalk": "Walk",
         "edge_filter": "Filter", "flex_filter": "Filter", "published_filter": "Filter",
         "edgegeo": "Tracker", "edgegeo_dynknn": "Tracker", "edgegeo_nofilter": "Tracker",
         "flexgeo": "Tracker", "flexgeo_nofilter": "Tracker", "vanilla2048": "Tracker"}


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
    gnn, = [points[p] for p in figure_settings()["chosen"] if points[p]["model"] == "acorn"]
    declared = dict(line.split()[1:4:2] for line in LATENCY_SCRIPT.read_text().splitlines()
                    if line.startswith("network "))
    timed = [declared[stage] for row in ("EdgeGeo", "FlexGeo", "MaskFormer") for stage in STAGES[row]
             if stage in declared and declared[stage].startswith("checkpoint.maskformer.")]
    return (f"Performance columns: EdgeGeo, FlexGeo and {WINDOW_2048} at "
            f"{checkpoint_label(maskformer, 'MaskFormer')} updates; GNN at {checkpoint_label([models['acorn'][0]], 'GNN')} "
            f"updates, CC threshold {float(gnn['score_cut_cc']):g}. Latency: the same architectures at "
            f"{checkpoint_label(timed, 'timed MaskFormer')} and {checkpoint_label([declared['gnn128']], 'timed GNN')} "
            f"updates, CC threshold {TIMED_CC_THRESHOLD:g}.")


def timings(device):
    with (RESULTS / "compute-performance" / f"latency-{device}.csv").open() as stream:
        return {r["component"]: r for r in csv.DictReader(stream) if r["status"] == "ok"}


def scan_metrics(cohort):
    scan = load_scan(cohort, load_points())
    selected = set(figure_settings()["chosen"])
    rows = {SCAN_LABELS[row["point"]["model"]]: row["counts"] for row in scan["results"]
            if row["point"]["id"] in selected and row["point"]["model"] in SCAN_LABELS}
    if "reference" in scan:
        rows["CKF"] = scan["reference"]
    return {label: tuple(100 * counts[key][0] / counts[key][1]
                         for key in ("proto@tight/efficiency", "proto/fake_ratio"))
            for label, counts in rows.items()}


def load_results():
    latency = {key: float(row["median_ms"]) for key, row in timings("h100-nvl").items()}
    metrics = scan_metrics("inclusive")
    snapshot = load_snapshot(RESULTS / "pattern-recognition/counts.json.zst")
    published = next(model for model in snapshot["models"] if model["family"] == "reference")
    efficiency = published["rates"]["proto/technical/tight"]["efficiency"]
    fake = published["rates"]["proto/technical/very_loose"]["fake_rate"]
    metrics["CKF"] = tuple(100 * rate["accepted"] / rate["total"] for rate in (efficiency, fake))
    return latency, metrics


def highpt_efficiencies():
    return {label: efficiency for label, (efficiency, _) in scan_metrics("highpt").items()}


def draw(panel):
    latency, metrics = load_results()
    highpt = highpt_efficiencies()
    axes = panel.subplots(1, 4, gridspec_kw={"width_ratios": (3, 1, 1, 1)})
    panel.subplots_adjust(left=.17, right=.975, top=.78, bottom=.16, wspace=.18)
    panel.text(.035, .945, "H100 NVL  /  PU200 tracking", fontsize=18, weight="bold")
    titles = ["Component latency [ms/event]", "Efficiency [%]", "Efficiency [%]", "Fake rate [%]"]
    subtitles = ["Sum of stage medians · 32 events", "Tight, technical", "Tight, pT ≥ 10 GeV", "Loose DM"]
    for ax, title, subtitle in zip(axes, titles, subtitles, strict=False):
        ax.set_ylim(len(ROWS) - .45, -.55)
        ax.set_yticks([])
        ax.xaxis.tick_top()
        ax.tick_params(length=0, labelsize=9, colors="#505765")
        ax.spines[:].set_visible(False)
        ax.grid(axis="x", color="#dde1e5", linewidth=.65)
        ax.set_axisbelow(True)
        ax.text(0, 1.15, title, transform=ax.transAxes, weight="bold", fontsize=12)
        ax.text(0, 1.08, subtitle, transform=ax.transAxes, fontsize=9, color="#505765")
        ax.axhline(len(ROWS) - 1.42, color="#bcc1c8", lw=.8)
    time, eff, high, fake = axes
    time.set(xlim=(0, 400), xticks=[0, 100, 200, 300, 400])
    eff.set(xlim=(55, 101), xticks=[60, 80, 100])
    high.set(xlim=(52, 104), xticks=[60, 80, 100])
    fake.set(xlim=(0, 4.2), xticks=[0, 1, 2, 3, 4])
    columns = (eff, high, fake)
    ref_eff, ref_fake = metrics["CKF"]
    references = (ref_eff, highpt["CKF"], ref_fake)
    for ax, reference, end in zip(columns, references, (101, 104, 0), strict=False):
        ax.axvspan(reference, end, color="#edf3ed", zorder=-2)
        ax.axvline(reference, color="#555d65", ls="--", lw=1)
    shared = latency["modulemap"]
    time.barh(.41, shared, height=.32, color="#9098a2")
    time.plot([shared, shared], [-.09, 2.91], color="#68727e", lw=1.1)
    time.text(0, .16, "ModuleMap", fontsize=8, color="#444c57")
    for y, (name, color, marker) in enumerate(ROWS):
        hollow = "no filter" in name
        label = {"MaskFormer": WINDOW_2048.replace(" ", "\n"), "CKF": CKF_TRACKS}.get(name, name)
        time.text(-.06, y, label, transform=time.get_yaxis_transform(), ha="right", va="center",
                  fontsize=10, weight="normal" if hollow else "bold")
        time.plot(-.025, y, marker=marker, markeredgecolor=color, markerfacecolor="white" if hollow else color,
                  transform=time.get_yaxis_transform(), clip_on=False, ms=6)
        if name in STAGES:
            total = 0
            label_y = y-.32
            for key in STAGES[name]:
                value = latency[key]
                if key == "modulemap":
                    total += value
                    continue
                time.barh(y-.09, value, left=total, height=.35, color=color, edgecolor="white",
                          linewidth=.8, alpha=.55 if key.endswith("_filter") or key == "gnn128" else 1)
                time.text(total, label_y, NAMES[key], fontsize=8, color="#444c57")
                total += value
            time.text(total+3, y-.09, f"{total:.1f}", va="center", weight="bold", fontsize=9)
        else:
            time.text(0, y, "CPU reference" if name == "CKF" else "No H100 timing",
                      va="center", color="#68727e", fontsize=9)
        inclusive, fake_rate = metrics.get(name, (None, None))
        for ax, value, reference in zip(columns, (inclusive, highpt.get(name), fake_rate), references, strict=False):
            if value is None:
                ax.text(.5, y, "—", transform=ax.get_yaxis_transform(), ha="center", va="center", color="#68727e")
                continue
            ax.plot([reference, value], [y, y], color=color, lw=2, ls="--" if hollow else "-")
            ax.plot(value, y, marker=marker, ms=7, mec=color, mfc="white" if hollow else color)
            left = value < reference
            if ax is fake and value < 0.9:
                left = False
            label = f"{value:.2f}" if ax is fake else f"{value:.1f}"
            offset_y = 6 if ax is fake and value < 0.9 else 0
            ax.annotate(label, (value, y), xytext=(-6 if left else 6, offset_y),
                        textcoords="offset points", ha="right" if left else "left", va="center", fontsize=9)
    panel.text(.035, .08, footer(), fontsize=9)
    panel.text(.035, .035, "DynKNN and no-filter trackers at 84k. Inclusive efficiency and fake rate use 100 events (1,000 for CKF). "
               "High-pT efficiency uses 400 events. Shading marks improvement over CKF.", fontsize=9)


# (component, device) cells and H100 memory entries that were not measured; any other gap is an error.
UNMEASURED = {("modulemap", "a100-sxm4-80gb"), ("flexgeo_edge", "h100-nvl"), ("flexgeo_edge", "rtx5000-ada")}
UNMEASURED.update({("edgegeo_dynknn", "a100-sxm4-80gb"),
                   ("edgegeo_nofilter", "a100-sxm4-80gb"), ("edgegeo_nofilter", "rtx5000-ada"),
                   ("flexgeo_nofilter", "a100-sxm4-80gb"), ("flexgeo_nofilter", "rtx5000-ada")})
NO_MEMORY = {"flexgeo_edge"}


def compute_table():
    groups = (
        (("modulemap", "ModuleMap"),),
        (("edge_filter", "EdgeGeo filter"), ("flex_filter", "FlexGeo filter"), ("published_filter", "MaskFormer filter")),
        (("gnn128", GNN), ("edgegeo", "EdgeGeo tracker"), ("edgegeo_dynknn", "EdgeGeo tracker + dynKNN"),
         ("edgegeo_nofilter", "EdgeGeo tracker, no filter"), ("flexgeo", "FlexGeo tracker"),
         ("flexgeo_nofilter", "FlexGeo tracker, no filter"),
         ("flexgeo_edge", "FlexGeo tracker, edge-aware filter"),
         ("vanilla512", WINDOW_512), ("vanilla2048", WINDOW_2048)),
        (("cc", "CC"), ("ccjr", "CCJR"), ("fastwalk", "FastWalkthrough")),
    )
    devices = {name: timings(name) for name in ("h100-nvl", "a100-sxm4-80gb", "rtx5000-ada")}
    with (RESULTS / "compute-performance/memory-h100-nvl.csv").open() as stream:
        peaks = {r["component"]: int(r["peak_allocated_bytes"]) for r in csv.DictReader(stream)}
    lines = [r"\begin{tabular}{lrrrr}", r"\toprule",
             r"Component & H100 NVL & A100 SXM4 & RTX 5000 Ada & Peak [GiB] \\", r"\midrule"]
    for index, group in enumerate(groups):
        if index:
            lines.append(r"\addlinespace")
        for key, label in group:
            cells = [label]
            for device, rows in devices.items():
                if (key not in rows) != ((key, device) in UNMEASURED):
                    raise ValueError(f"{key} on {device}: measured {key in rows}, expected {(key, device) not in UNMEASURED}")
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
    fig = plt.figure(figsize=(14.5, 6.6))
    draw(fig)
    fig.savefig(args.output / "compute_headline_h100.pdf")
    plt.close(fig)
    (args.output / "refresh_compute.tex").write_text(compute_table())


if __name__ == "__main__":
    main()
