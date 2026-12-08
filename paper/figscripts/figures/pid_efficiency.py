"""Inclusive pre-seed efficiencies on the detailed PU200 cohort, grouped by absolute PDG ID."""
import argparse
import csv
from pathlib import Path

from matplotlib.lines import Line2D

from figscripts.utils import style
from figscripts.utils.model_names import CKF_TRACKS, GNN, GRAPH_FILTER, GRAPH_MF, ROPE_MF, WINDOW_2048

COUNTS = Path(__file__).resolve().parents[2] / "results/appendix/pid_efficiency.csv"
SPECIES = {11: "Electron", 13: "Muon", 211: "Pion", 321: "Kaon", 2212: "Proton",
           3112: r"$\Sigma^-$", 3222: r"$\Sigma^+$", 3312: r"$\Xi^-$"}
MODELS = {"Published tracks": "reference", "GNN FastWalkthrough": "acorn", "MaskFormer": "window_rope",
          "EdgeGeo": "edgegeo", "FlexGeo": "box", "FlexGeo + EdgeGeo filter": "flexgeo_edgefilter"}
# Printed names (utils/model_names.py and the requirements plot labels); "MaskFormer" is the window-2,048 tracker.
LABELS = {"Published tracks": CKF_TRACKS, "GNN FastWalkthrough": GNN, "MaskFormer": WINDOW_2048,
          "EdgeGeo": GRAPH_MF, "FlexGeo": ROPE_MF, "FlexGeo + EdgeGeo filter": f"{ROPE_MF},\n{GRAPH_FILTER}"}


def render(output):
    with COUNTS.open() as stream:
        cells = {(int(row["abs_pdg_id"]), row["model"]): row for row in csv.DictReader(stream)}
    plt = style.setup()
    # Drawn at the printed size (\linewidth); the caption carries the cohort and selection.
    fig, axes = plt.subplots(2, 4, figsize=(style.PAGE, 4.1), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.215, right=0.985, top=0.94, bottom=0.165, wspace=0.1, hspace=0.42)
    for ax, (pdg, label) in zip(axes.flat, SPECIES.items(), strict=True):
        targets = int(cells[pdg, "Published tracks"]["targets"])
        for y, (model, family) in enumerate(MODELS.items()):
            row = cells[pdg, model]
            assert int(row["targets"]) == targets
            color = style.COLOURS[family]
            tight = 100 * int(row["tight_matched"]) / targets
            loose = 100 * int(row["very_loose_matched"]) / targets
            ax.hlines(y, tight, loose, color=color, alpha=0.55, lw=1.4)
            for point, rate, face in (("very_loose", loose, "white"), ("tight", tight, color)):
                ax.errorbar(rate, y, xerr=1.96 * float(row[f"{point}_se_pp"]), color=color,
                            fmt="o", ms=3.6, mfc=face, mew=.9, capsize=1.2, lw=.8)
        ax.set(yticks=range(len(MODELS)), yticklabels=[LABELS[m] for m in MODELS], ylim=(len(MODELS) - 0.5, -0.5),
               xlim=(25, 102), xticks=[40, 60, 80, 100])
        ax.set_title(f"{label}\n$n$ = {targets:,}", fontsize=7.5, linespacing=1.1)
        ax.tick_params(axis="x", labelbottom=True, labelsize=7)
        ax.tick_params(axis="y", labelsize=7)
        ax.grid(axis="y", visible=False)
    fig.supxlabel(r"Pre-fit efficiency [%], truth $p_\mathrm{T} \geq 1$ GeV", y=0.06, fontsize=8.5)
    fig.legend(handles=[Line2D([], [], marker="o", ls="", color=".2", mfc=face, label=label)
                        for face, label in (("white", "Loose DM (50%)"), (".2", "Tight DM (90%)"))],
               loc="lower center", ncol=2, fontsize=7.5, bbox_to_anchor=(.6, 0))
    fig.savefig(output, bbox_inches=None)
    plt.close(fig)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    render(parser.parse_args().output)
