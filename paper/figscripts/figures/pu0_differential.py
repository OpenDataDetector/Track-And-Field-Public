"""PU0 technical tight efficiency against pT and |eta| (fig/pu0_differential.pdf).

The four MaskFormer models of lego.tex on the 1,000 PU0 test events, from the pT and |eta| bin counts in
results/pu0-ablation/event_counts.parquet: GraphMF and RopeMF (the ablation defaults, default writer), GraphMF-kNN (the
graph + dynamic kNN configuration, default writer) and VanillaMF (the emulation row with its frozen writer). Points: mean
over the seeds of the efficiency pooled over the events of each seed; bars: standard deviation over the seeds.
Run: python paper/plot.py pu0_differential [--out DIR]
"""
import argparse
import json
import re
from pathlib import Path

import numpy as np

from figscripts.utils import style
from figscripts.utils.model_names import GRAPH_MF, ROPE_MF, VANILLA_MF
from figscripts.utils.paper_paths import PAPER
from figscripts.utils.pu0_stats import ETA_BINS, PT_BINS, RESULTS, load_endpoint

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


def compose():
    plt = style.setup()
    pt_keys = [f'tight_pt_{lo}-{hi or "inf"}' for lo, hi in PT_BINS]
    eta_keys = [f'tight_eta_{lo:.1f}-{hi:.1f}' for lo, hi in ETA_BINS]
    pt_labels = [f'{lo}-{hi}' if hi else f'>{lo}' for lo, hi in PT_BINS]
    eta_centres = [(lo + hi) / 2 for lo, hi in ETA_BINS]
    fig, (ax_pt, ax_eta) = plt.subplots(1, 2, figsize=(style.PAGE, 2.6), sharey=True)
    fig.subplots_adjust(left=.085, right=.99, bottom=.19, top=.84, wspace=.08)
    n = len(MODELS)
    for i, (label, key, pattern) in enumerate(MODELS):
        names = endpoints(pattern)
        colour, marker = style.COLOURS[key], style.MARKERS[key]
        for ax, keys, x in ((ax_pt, pt_keys, np.arange(len(PT_BINS)) + (i - (n - 1) / 2) * .12),
                            (ax_eta, eta_keys, np.array(eta_centres) + (i - (n - 1) / 2) * .03)):
            e = efficiencies(names, keys)
            ax.errorbar(x, e.mean(0), yerr=e.std(0, ddof=1) if len(e) > 1 else None, color=colour, marker=marker,
                        markersize=4, linewidth=1.0, capsize=1.5, label=f'{label} ({len(names)} seeds)')
    ax_pt.set_xticks(range(len(PT_BINS)), pt_labels)
    ax_pt.set(xlabel=r'Truth $p_\mathrm{T}$ [GeV]', ylabel='Technical tight efficiency [%]')
    ax_eta.set(xlabel=r'Truth $|\eta|$', xlim=(0, 3))
    handles, labels = ax_pt.get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper center', ncol=4, frameon=False, fontsize=7, bbox_to_anchor=(.53, 1.0),
               columnspacing=1.0, handlelength=1.6)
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
