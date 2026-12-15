"""PU0 cluster-size arm against pT (fig/pu0_cluster_shape_pt.pdf).

Port of R/reports/paper-plots/cluster_shape_pt/cluster_shape_pt.py. Technical tight efficiency before the fit in bins
of particle pT for the cluster-size arm (feat_size) and its matched EdgeGeo default on the 1,000 test events, from the
fine pT-bin counts in results/pu0-ablation/event_counts.parquet. Points: mean over the successful seeds. Intervals:
95% percentile bootstrap over events (multinomial weights shared by every seed of both configurations) and seeds
(resampled with replacement within each configuration). Lower panel: paired difference on the shared seeds.
Run: python paper/plot.py pu0_cluster_shape [--out DIR] [--json FILE]
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator  # noqa: E402

from figscripts.utils.paper_paths import PAPER  # noqa: E402
from figscripts.utils.pu0_results import ablation_results  # noqa: E402
from figscripts.utils.pu0_stats import FINE_PT_EDGES, RESULTS, fine_pt_counts  # noqa: E402

EDGES = np.array(FINE_PT_EDGES)
B = 2000
OURS, ARM = '#52514e', '#2a78d6'
INK, INK2, GRID, AXIS = '#0b0b0b', '#52514e', '#e1e0d9', '#c3c2b7'
RC = {
    'font.family': 'DejaVu Sans',
    'font.size': 7,
    'axes.labelsize': 7.5,
    'xtick.labelsize': 6.5,
    'ytick.labelsize': 6.5,
    'legend.fontsize': 6.5,
    'axes.edgecolor': AXIS,
    'axes.linewidth': 0.6,
    'axes.spines.top': False,
    'axes.spines.right': False,
    'pdf.fonttype': 42,
    'xtick.color': INK2,
    'ytick.color': INK2,
}


def compute():
    cond = ablation_results()['splits']['test1000']['conditions']
    data = {}
    for arm in ('default', 'feat_size'):
        data[arm] = {s: fine_pt_counts(f'ab_{arm}_eg_s{s}', 'test1000') for s in cond[arm]['successes']}
    shared = sorted(set(data['default']) & set(data['feat_size']))
    rng = np.random.default_rng(20261125)
    E = next(iter(data['default'].values())).shape[-1]
    W = rng.multinomial(E, np.full(E, 1 / E), size=B).astype(float)  # (B, E)

    def eff(X, w):  # X (S, 2, nb, E), w (B, E) -> (B, S, nb)
        s = np.einsum('be,skne->bskn', w, X)
        with np.errstate(invalid='ignore', divide='ignore'):
            return 100 * s[:, :, 0] / s[:, :, 1]

    out = dict(edges=EDGES.tolist(), events=E, bootstrap=B, shared_seeds=shared, rows={})
    X = {a: np.stack([data[a][s] for s in sorted(data[a])]) for a in data}
    full = {a: 100 * X[a][:, 0].sum(-1) / X[a][:, 1].sum(-1) for a in X}  # (S, nb)
    for a in X:
        e = eff(X[a], W)
        S = e.shape[1]
        pick = rng.integers(0, S, size=(B, S))
        boot = np.take_along_axis(e, pick[:, :, None], 1).mean(1)
        out['rows'][a] = dict(
            seeds=sorted(data[a]),
            mean=full[a].mean(0).tolist(),
            lo=np.nanpercentile(boot, 2.5, 0).tolist(),
            hi=np.nanpercentile(boot, 97.5, 0).tolist(),
            targets_per_seed=X[a][0, 1].sum(-1).tolist(),
        )
    Xa = np.stack([data['feat_size'][s] for s in shared])
    Xd = np.stack([data['default'][s] for s in shared])
    D = eff(Xa, W) - eff(Xd, W)  # (B, S, nb)
    pick = rng.integers(0, len(shared), size=(B, len(shared)))
    Db = np.take_along_axis(D, pick[:, :, None], 1).mean(1)
    Dfull = (100 * Xa[:, 0].sum(-1) / Xa[:, 1].sum(-1) - 100 * Xd[:, 0].sum(-1) / Xd[:, 1].sum(-1)).mean(0)
    out['diff'] = dict(
        mean=Dfull.tolist(), lo=np.nanpercentile(Db, 2.5, 0).tolist(), hi=np.nanpercentile(Db, 97.5, 0).tolist()
    )
    return out


def figure(out, path):
    xc = np.sqrt(EDGES[:-1] * EDGES[1:])
    xw = [xc - EDGES[:-1], EDGES[1:] - xc]
    fig, (ax, axd) = plt.subplots(2, 1, figsize=(3.4, 3.4), sharex=True, gridspec_kw=dict(height_ratios=[2, 1.15]))
    fig.subplots_adjust(left=0.16, right=0.97, top=0.97, bottom=0.12, hspace=0.08)
    lab = {'default': 'GraphMF default', 'feat_size': 'cluster size inputs (non-public)'}
    for a, c, m, dx in (('default', OURS, 's', 0.985), ('feat_size', ARM, 'o', 1.015)):
        r = out['rows'][a]
        mu, lo, hi = map(np.array, (r['mean'], r['lo'], r['hi']))
        ax.errorbar(
            xc * dx,
            mu,
            yerr=[mu - lo, hi - mu],
            fmt=m,
            ms=3.6,
            color=c,
            mfc=c if a == 'feat_size' else 'white',
            mew=0.9,
            elinewidth=0.8,
            capsize=0,
            label=f"{lab[a]}, {len(r['seeds'])} seeds",
        )
    ax.set_ylabel('Technical tight efficiency [%]')
    ax.legend(loc='lower left', frameon=False)
    d = out['diff']
    mu, lo, hi = map(np.array, (d['mean'], d['lo'], d['hi']))
    axd.axhline(0, color=INK2, lw=0.6)
    axd.errorbar(xc, mu, yerr=[mu - lo, hi - mu], xerr=xw, fmt='o', ms=3.2, color=ARM, elinewidth=0.8, capsize=0)
    axd.set_ylabel('Arm − default [pp]')
    axd.set_xlabel(r'Particle $p_\mathrm{T}$ [GeV]')
    axd.set_xscale('log')
    axd.set_xlim(1, 100)
    axd.xaxis.set_major_locator(FixedLocator([1, 2, 5, 10, 20, 50, 100]))
    axd.xaxis.set_minor_locator(NullLocator())
    axd.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f'{v:g}'))
    for a_ in (ax, axd):
        a_.grid(True, color=GRID, lw=0.4)
        a_.set_axisbelow(True)
    path.mkdir(parents=True, exist_ok=True)
    fig.savefig(path / 'pu0_cluster_shape_pt.pdf')
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out', type=Path, default=PAPER, help='paper root (writes fig/)')
    ap.add_argument('--json', type=Path, help='also write the binned values to this file')
    args = ap.parse_args()
    plt.rcParams.update(RC)
    if args.json:
        out = compute()
        args.json.write_text(json.dumps(out, indent=1) + '\n')
    else:
        out = json.loads((RESULTS / 'cluster_shape_intervals.json').read_text())
    figure(out, args.out / 'fig')


if __name__ == '__main__':
    main()
