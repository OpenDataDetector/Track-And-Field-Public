"""Render the VanillaMF decay-length comparison (window 2,048, PU200, development events).

One panel at printed size: tight efficiency on the left axis, the learning rate on the right axis.
"""

import argparse
import json
from pathlib import Path

from matplotlib.lines import Line2D

from figscripts.utils import style

DATA = Path(__file__).resolve().parents[2] / "results/appendix/vanilla-decay-length.json"
# Three shades of the VanillaMF colour (all three schedules are VanillaMF). The paper schedule is drawn on top with a
# larger marker, and the linear schedule with hollow circles, so its 84k point (66.63) does not hide the paper
# schedule's diamond (66.64).
STYLE = {
    "decay_63k_69k": ("Decay 63k to 69k", "#7a1f2b", "v"),
    "paper_wsd_78k_84k": ("Decay 78k to 84k (paper schedule)", style.COLOURS["window"], "D"),
    "linear_63k_84k_hold_90k": ("Linear decay 63k to 84k to 0.1x, held to 90k", "#e8909c", "o"),
}
PAPER = "paper_wsd_78k_84k"
HOLLOW = {"linear_63k_84k_hold_90k"}


def compose(data):
    plt = style.setup()
    fig, eff_ax = plt.subplots(figsize=(style.PAGE, 3.0))
    fig.subplots_adjust(left=0.09, right=0.91, bottom=0.15, top=0.78)
    lr_ax = eff_ax.twinx()
    for schedule in data["schedules"]:
        label, color, marker = STYLE[schedule["key"]]
        steps, lrs = zip(*schedule["lr"], strict=True)
        lr_ax.plot(
            [s / 1000 for s in steps],
            [1e5 * v for v in lrs],
            color=color,
            linestyle="--",
            linewidth=1.2,
            alpha=0.45,
            zorder=1,
        )
        val = [v for v in schedule["val128"] if v["tight_efficiency_pct"] is not None]
        eff_ax.plot(
            [v["step"] / 1000 for v in val],
            [v["tight_efficiency_pct"] for v in val],
            color=color,
            linestyle=":",
            linewidth=1.0,
            marker=marker,
            markersize=2.5,
            alpha=0.7,
            zorder=3,
        )
        dev = schedule["dev1000"]
        hollow = schedule["key"] in HOLLOW
        eff_ax.plot(
            [p["step"] / 1000 for p in dev],
            [p["tight_efficiency_pct"] for p in dev],
            color=color,
            linestyle="-",
            linewidth=1.5,
            marker=marker,
            markersize=8 if schedule["key"] == PAPER else 6,
            markerfacecolor="white" if hollow else color,
            markeredgecolor=color if hollow else "white",
            markeredgewidth=1.2 if hollow else 0.6,
            label=label,
            zorder=7 if schedule["key"] == PAPER else 5,
        )
        last = dev[-1]
        eff_ax.annotate(
            f'{last["tight_efficiency_pct"]:.1f}',
            (last["step"] / 1000, last["tight_efficiency_pct"]),
            textcoords="offset points",
            xytext={"paper_wsd_78k_84k": (5, -11), "linear_63k_84k_hold_90k": (-12, 7)}.get(schedule["key"], (5, 4)),
            fontsize=7,
            color=color,
        )
    eff_ax.set(xlabel="Update [thousands]", ylabel="Technical tight efficiency [%]", xlim=(48, 92), ylim=(30, 76))
    lr_ax.set(ylabel=r"Learning rate [$10^{-5}$]", ylim=(0, 11.5))
    lr_ax.grid(False)
    lr_ax.spines["right"].set_visible(True)
    eff_ax.grid(color=".9", linewidth=0.6)
    eff_ax.set_axisbelow(True)
    for ax in (eff_ax, lr_ax):
        ax.tick_params(labelsize=7)
        ax.yaxis.label.set_size(8)
    eff_ax.xaxis.label.set_size(8)
    handles, labels = eff_ax.get_legend_handles_labels()
    key = [
        Line2D([], [], color=".3", linestyle="-", marker="o", markersize=4, label="1,000 development events"),
        Line2D([], [], color=".3", linestyle=":", marker="o", markersize=2.5, label="128-event in-loop validation"),
        Line2D([], [], color=".3", linestyle="--", alpha=0.6, label="learning rate (right axis)"),
    ]
    fig.legend(
        handles + key,
        labels + [k.get_label() for k in key],
        loc="upper center",
        bbox_to_anchor=(0.5, 0.995),
        ncol=3,
        fontsize=6.2,
        frameon=False,
        handlelength=1.8,
        columnspacing=0.8,
    )
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    fig = compose(json.loads(DATA.read_text()))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output)
    style.plt.close(fig)


if __name__ == "__main__":
    main()
