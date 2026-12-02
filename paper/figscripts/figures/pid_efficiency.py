"""Inclusive pre-seed efficiencies on the detailed PU200 cohort, grouped by absolute PDG ID."""
import argparse
import csv
from pathlib import Path

from matplotlib.lines import Line2D

from figscripts.utils import style

COUNTS = Path(__file__).resolve().parents[2] / "results/appendix/pid_efficiency.csv"
SPECIES = {11: "Electron", 13: "Muon", 211: "Pion", 321: "Kaon", 2212: "Proton",
           3112: r"$\Sigma^-$", 3222: r"$\Sigma^+$", 3312: r"$\Xi^-$"}
MODELS = {"Published tracks": "reference", "GNN FastWalkthrough": "acorn", "MaskFormer": "window",
          "EdgeGeo": "edgegeo", "FlexGeo": "box", "FlexGeo + EdgeGeo filter": "flexgeo_edgefilter"}


def render(output):
    with COUNTS.open() as stream:
        cells = {(int(row["abs_pdg_id"]), row["model"]): row for row in csv.DictReader(stream)}
    plt = style.setup()
    fig, axes = plt.subplots(2, 4, figsize=(13, 6.8), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.15, right=0.98, top=0.81, bottom=0.17, wspace=0.12, hspace=0.35)
    fig.text(0.10, 0.975, r"$\bf{ColliderML}$ Internal   ·   $t\bar{t}$, PU200   ·   9,998 events   ·   95% event-cluster intervals",
             va="top")
    fig.text(0.10, 0.925, "Full pileup · prompt charged primaries · pre-seed, ≥7 truth and candidate hits",
             va="top", fontsize=8)
    for ax, (pdg, label) in zip(axes.flat, SPECIES.items(), strict=True):
        targets = int(cells[pdg, "Published tracks"]["targets"])
        for y, (model, family) in enumerate(MODELS.items()):
            row = cells[pdg, model]
            assert int(row["targets"]) == targets
            color = style.COLOURS[family]
            tight = 100 * int(row["tight_matched"]) / targets
            loose = 100 * int(row["very_loose_matched"]) / targets
            ax.hlines(y, tight, loose, color=color, alpha=0.55, lw=2)
            for point, rate, face in (("very_loose", loose, "white"), ("tight", tight, color)):
                ax.errorbar(rate, y, xerr=1.96 * float(row[f"{point}_se_pp"]), color=color,
                            fmt="o", ms=5, mfc=face, capsize=2, lw=1)
        ax.set(yticks=range(len(MODELS)), yticklabels=list(MODELS), ylim=(len(MODELS) - 0.5, -0.5),
               xlim=(25, 102), xticks=[40, 60, 80, 100], title=f"{label}  ($n$ = {targets:,})")
        ax.tick_params(axis="x", labelbottom=True)
        ax.grid(axis="y", visible=False)
    fig.supxlabel(r"Pre-fit efficiency [%], particle + antiparticle, truth $p_\mathrm{T}$ ≥ 1 GeV", y=0.095, fontsize=9.5)
    fig.legend(handles=[Line2D([], [], marker="o", ls="", color=".2", mfc=face, label=label)
                        for face, label in (("white", "Very loose (50%)"), (".2", "Tight (90%)"))],
               loc="lower center", ncol=2, title="Minimum hit purity and completeness", title_fontsize=8)
    fig.savefig(output)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    render(parser.parse_args().output)
