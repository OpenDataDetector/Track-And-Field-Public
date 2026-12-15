"""PU0 technical tight efficiency against pT and |eta| (fig/pu0_differential.pdf).

Not in the paper: the figure was cut on 2026-12-14. The generator and its output are kept.

The four MaskFormer models of lego.tex on the 1,000 PU0 test events, from the pT and |eta| bin counts in
results/pu0-ablation/event_counts.parquet. The pT bins are the standard bins of the paper (pu0_stats.STD_PT_EDGES: 1,
1.23, 2.31, 4.33, 8.11, 15.2, 28.5, 53.4 and 100 GeV, left-closed), drawn at their geometric centres. Models:GraphMF and RopeMF (the ablation defaults, default writer), GraphMF-kNN (the
graph + dynamic kNN configuration, default writer) and VanillaMF (the emulation row with its frozen writer). Points: mean
over the seeds of the efficiency pooled over the events of each seed; bars: standard deviation over the seeds.
Run: python paper/plot.py pu0_differential [--out DIR]
"""

import argparse
import json
import re
from pathlib import Path

import numpy as np
from matplotlib.ticker import FixedLocator, NullFormatter, ScalarFormatter

from figscripts.utils import style
from figscripts.utils.model_names import GRAPH_MF, ROPE_MF, VANILLA_MF
from figscripts.utils.paper_paths import PAPER
from figscripts.utils.pu0_stats import ETA_BINS, RESULTS, STD_PT_EDGES, load_endpoint, std_pt_counts

SPLIT = 'test1000'
# (label, colour key, marker key, endpoint pattern)
MODELS = (
    (f'{GRAPH_MF}-kNN', 'edgegeo_dynknn', r'ab_dyn_knn_eg_s\d+'),
    (GRAPH_MF, 'edgegeo', r'ab_default_eg_s\d+'),
    (ROPE_MF, 'box', r'ab_default_flex_fg_s\d+'),
    (VANILLA_MF, 'window', None),
)


def endpoints(pattern):
    names = json.loads((RESULTS / 'endpoints.json').read_text())['splits'][SPLIT]['endpoints_in_split']
    if pattern is None:  # VanillaMF: the frozen emulation row
        row = json.loads((RESULTS / 'emulations/FREEZE.json').read_text())['rows']['va2411']
        return [row['endpoint'][SPLIT].format(run=run) for run in row['runs'].values()]
    return [n for n in names if re.fullmatch(pattern, n)]


def efficiencies(names, metrics):
    """(seeds, bins) array of pooled efficiencies [%]."""
    out = []
    for name in names:
        ep = load_endpoint(name, SPLIT)
        out.append([100 * ep['metrics'][k][0].sum() / ep['metrics'][k][1].sum() for k in metrics])
    return np.array(out)


def pt_efficiencies(names):
    """(seeds, bins) array of pooled efficiencies [%] in the standard pT bins (pu0_stats.STD_PT_EDGES)."""
    counts = [std_pt_counts(name, SPLIT) for name in names]
    return np.array([100 * accepted / total for accepted, total in counts])


def compose():
    plt = style.setup()
    eta_keys = [f'tight_eta_{lo:.1f}-{hi:.1f}' for lo, hi in ETA_BINS]
    eta_centres = [(lo + hi) / 2 for lo, hi in ETA_BINS]
    edges = np.array(STD_PT_EDGES)
    pt_centres = np.sqrt(edges[:-1] * edges[1:])
    fig, (ax_pt, ax_eta) = plt.subplots(1, 2, figsize=(style.PAGE, 2.6), sharey=True)
    fig.subplots_adjust(left=0.085, right=0.99, bottom=0.19, top=0.84, wspace=0.08)
    n = len(MODELS)
    for i, (label, key, pattern) in enumerate(MODELS):
        names = endpoints(pattern)
        colour, marker = style.COLOURS[key], style.MARKERS[key]
        for ax, e, x in (
            (ax_pt, pt_efficiencies(names), pt_centres * 1.035 ** (i - (n - 1) / 2)),
            (ax_eta, efficiencies(names, eta_keys), np.array(eta_centres) + (i - (n - 1) / 2) * 0.03),
        ):
            ax.errorbar(
                x,
                e.mean(0),
                yerr=e.std(0, ddof=1) if len(e) > 1 else None,
                color=colour,
                marker=marker,
                markersize=4,
                linewidth=1.0,
                capsize=1.5,
                label=f'{label} ({len(names)} seeds)',
            )
    # the bins are those of the PU200 efficiency figures: the selection cut at 1 GeV, then the evaluator's log-pT edges
    ax_pt.set_xscale('log')
    ax_pt.set_xlim(edges[0], edges[-1])
    ax_pt.xaxis.set_major_locator(FixedLocator([1, 2, 5, 10, 20, 50, 100]))
    ax_pt.xaxis.set_major_formatter(ScalarFormatter())
    ax_pt.xaxis.set_minor_formatter(NullFormatter())
    ax_pt.get_xticklabels()[-1].set_horizontalalignment('right')  # keep "100" clear of the eta panel's "0.0"
    for edge in edges[1:-1]:
        ax_pt.axvline(edge, color='0.85', linewidth=0.5, zorder=0)
    ax_pt.set(xlabel=r'Truth $p_\mathrm{T}$ [GeV]', ylabel='Technical tight efficiency [%]')
    ax_eta.set(xlabel=r'Truth $|\eta|$', xlim=(0, 3))
    handles, labels = ax_pt.get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc='upper center',
        ncol=4,
        frameon=False,
        fontsize=7,
        bbox_to_anchor=(0.53, 1.0),
        columnspacing=1.0,
        handlelength=1.6,
    )
    return fig


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out', type=Path, default=PAPER, help='paper root (writes fig/)')
    args = ap.parse_args()
    fig = compose()
    (args.out / 'fig').mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out / 'fig/pu0_differential.pdf')
    style.plt.close(fig)


if __name__ == '__main__':
    main()
