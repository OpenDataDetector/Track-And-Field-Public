"""Render the PU200 training histories against training updates, or against A100 GPU-hours.

The default x axis is MaskFormer updates. A top axis gives GNN updates, scaled by the ratio of the
mean MaskFormer update time (four A100 GPUs, summed over GPUs) to the GNN update time (one A100), so
equal positions mean roughly equal A100 GPU time. ``--x-axis gpu-hours`` draws the earlier version
against cumulative A100 GPU-hours.
"""

import argparse
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, NullFormatter, NullLocator

from figscripts.utils import style
from figscripts.utils.model_names import GNN, WINDOW_512, WINDOW_2048, display

DATA = Path(__file__).resolve().parents[2] / "results/compute-performance"
BENCHMARK = Path(__file__).resolve().parents[3] / "baselines/acorn/results/training-a100-sxm4-80gb.json"
# (colour, marker, line style, first own update): rows before the first own update belong to the parent run.
STYLE = {
    "EdgeGeo": (style.COLOURS["edgegeo"], style.MARKERS["edgegeo"], "-", 0),
    "FlexGeo": (style.COLOURS["box"], style.MARKERS["box"], "-", 0),
    "EdgeGeo + dynamic kNN (84k)": (style.COLOURS["edgegeo_dynknn"], style.MARKERS["edgegeo_dynknn"], "none", None),
    "MaskFormer window 512": (style.COLOURS["window"], style.MARKERS["window"], "--", 0),
    "MaskFormer window 2048 (from 49k)": (style.COLOURS["window_rope"], style.MARKERS["window_rope"], "-", 49000),
}
GNN_COLOUR = style.COLOURS["acorn"]
METRICS = [
    ("tight_eff_all_pt_pct", "All technical targets"),
    ("tight_eff_pt_ge_10_gev_pct", r"Technical targets with $p_\mathrm{T} \geq 10$ GeV"),
]


def read(name):
    with (DATA / name).open() as stream:
        return list(csv.DictReader(stream))


def update_seconds(times):
    """(A100 GPU-seconds, updates) of each MaskFormer run's own updates, from its first own update (0 or the branch
    point) to its last, using the cumulative times at the segment boundaries (training-time-pu200.csv)."""
    seconds = {}
    for model, (*_, start) in STYLE.items():
        if start is None:
            continue
        bounds = {int(r["global_step"]): float(r["cumulative_a100_gpu_hours"]) for r in times if r["model"] == model}
        last = max(bounds)
        seconds[model] = ((bounds[last] - bounds[start]) * 3600, last - start)
    return seconds


def alignment(times, gnn_seconds):
    """GNN updates per MaskFormer update at equal A100 GPU time, from the update-weighted MaskFormer mean."""
    seconds = update_seconds(times)
    mean = sum(s for s, _ in seconds.values()) / sum(n for _, n in seconds.values())
    return round(mean / gnn_seconds), mean, {model: s / n for model, (s, n) in seconds.items()}


def updates_label(value):
    return f"{value / 1e6:g}M" if value >= 1e6 else f"{value / 1e3:g}k"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--x-axis", choices=("updates", "gpu-hours"), default="updates")
    args = parser.parse_args()
    style.setup()
    attention = read("training-histories-pu200.csv")
    gnn = read("gnn128-training-history.csv")
    (published,) = [row for row in gnn if int(row["global_step"]) == 2424000]
    gnn_seconds = json.loads(BENCHMARK.read_text())["mean_step_ms"] / 1000
    factor, mean_seconds, per_model = alignment(read("training-time-pu200.csv"), gnn_seconds)
    updates = args.x_axis == "updates"
    if updates:
        visible = gnn
    else:
        # Thin nearby checkpoints by update count, independently of either efficiency.
        visible = [gnn[0]]
        for row in gnn[1:]:
            if row in (published, gnn[-1]) or int(row["global_step"]) >= 1.025 * int(visible[-1]["global_step"]):
                visible.append(row)

    def gnn_x(row):
        step = int(row["global_step"])
        return step / factor if updates else step * gnn_seconds / 3600

    fig, axes = plt.subplots(1, 2, figsize=(style.PAGE, 3.9 if updates else 3.5), sharey=True)
    fig.subplots_adjust(left=0.10, right=0.98, bottom=0.36, top=0.75 if updates else 0.91, wspace=0.13)
    labels = {"MaskFormer window 512": WINDOW_512, "MaskFormer window 2048 (from 49k)": f"{WINDOW_2048} (from 49k)"}
    for ax, (metric, title) in zip(axes, METRICS, strict=True):
        for model, (color, marker, line, _) in STYLE.items():
            rows = [row for row in attention if row["model"] == model and (updates or row["cumulative_a100_gpu_hours"])]
            if not rows:
                continue
            x = [float(row["global_step" if updates else "cumulative_a100_gpu_hours"]) for row in rows]
            ax.plot(
                x,
                [float(row[metric]) for row in rows],
                marker=marker,
                linewidth=1.4,
                markersize=3.8,
                color=color,
                linestyle=line,
                label=display(labels.get(model, model)),
            )
        ax.plot(
            [gnn_x(row) for row in visible],
            [float(row[metric]) for row in visible],
            "o" if updates else "o-",
            linewidth=1.4,
            markersize=3.8,
            color=GNN_COLOUR,
            label=f"{GNN} checkpoints (top axis)" if updates else f"{GNN} (estimated time)",
        )
        ax.plot(
            gnn_x(published),
            float(published[metric]),
            "o",
            markersize=8,
            markeredgecolor="#392947",
            markerfacecolor="none",
            label=f"Selected {GNN} checkpoint",
        )
        ax.set(ylim=(0, 102), yticks=[0, 20, 40, 60, 80, 100])
        if updates:
            ax.set(xlim=(0, 88000), xlabel="MaskFormer training updates")
            ticks = range(0, 80001, 20000)
            ax.xaxis.set_major_locator(FixedLocator(ticks))
            ax.set_xticklabels([updates_label(t) if t else "0" for t in ticks])
            top = ax.secondary_xaxis("top", functions=(lambda x: x * factor, lambda x: x / factor))
            top_ticks = [500000, 1000000, 1500000, 2000000, 2500000]
            top.xaxis.set_major_locator(FixedLocator(top_ticks))
            top.set_xticklabels([updates_label(t) for t in top_ticks])
            top.xaxis.set_minor_locator(NullLocator())
            top.tick_params(axis="x", direction="in", colors=GNN_COLOUR)
            top.set_xlabel("GNN training updates", color=GNN_COLOUR)
        else:
            ax.set(xlim=(0, 750), xlabel="Cumulative A100 GPU-hours", title=title)
            ticks = range(0, 701, 100)
            ax.set_xticks(ticks, labels=[str(value) for value in ticks])
            ax.xaxis.set_minor_formatter(NullFormatter())
    if updates:
        axes[1].text(
            0.035, 0.96, r"$p_\mathrm{T} \geq 10$ GeV", transform=axes[1].transAxes, ha="left", va="top", fontsize=9
        )
    axes[0].set_ylabel("Technical tight efficiency [%]")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=2)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output)
    plt.close(fig)
    print(
        f"alignment factor {factor} (MaskFormer mean {mean_seconds:.2f} A100 s/update; "
        + ", ".join(f"{m} {v:.2f}" for m, v in per_model.items())
        + ")"
    )


if __name__ == "__main__":
    main()
