"""PU0 technical tight efficiency against training updates, one curve per configuration (fig/pu0_histories.pdf).

Curves: for every point of the summary figure (pu0_money.load_points: the two defaults, the variations, the emulations
and the published MaskFormers), the mean over training runs of the in-loop technical tight pre-fit efficiency on 128
development events, every 5,000 updates (results/pu0-histories, collect_pu0_histories.py). The runs of a curve are the
runs behind its point in the summary figure: the successful seeds of the test readout (figscripts.utils.pu0_results).
Colours and labels are those of pu0_money: blue with the module-map graph, orange without it; thick lines are the
defaults, dashed lines the emulations and published architectures, thin lines the variations. The direct labels are
the labelled points of the summary figure.

The in-loop evaluation uses the track writer of the training plan and development events, so a curve does not end at
the tabulated test value. For the configurations of the 60,000-update schedule the last point is 0.1 to 1.7
percentage points below it. No curve (NO_CURVE): configurations that are a second readout of runs drawn under another
name.

The in-loop readout of the two trackers with the Refiner (TABLE_READOUT: AlphaHits-inspired and TrackFormers-inspired)
is not the readout of the table. Their curves are the 15 saved checkpoints of each run, every 4,000 updates to 60,000,
re-read with the readout of the table on the same 128 development events (results/pu0-histories/table_readout.csv).
Their updates are not those of the in-loop series, so they are not part of the rank correlation, which is over the
curves evaluated at UPDATES.

A run without an evaluation at one update (three runs, one update each) takes the linear interpolation of its
neighbouring evaluations before the mean.

Run: python paper/plot.py pu0_histories [--out DIR]
"""

import argparse
import csv
import hashlib
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator  # noqa: E402

from figscripts.figures import pu0_money as pm  # noqa: E402
from figscripts.utils.paper_paths import PAPER  # noqa: E402
from figscripts.utils.pu0_results import AHR_ROW, REF_ROW, ablation_results, emulation_results  # noqa: E402

RESULTS = Path(__file__).resolve().parents[2] / 'results/pu0-histories'
FILES = ('SOURCES.json', 'histories.csv', 'table_readout.csv')
UPDATES = tuple(range(5000, 60001, 5000))
DECAY_START = 48000  # shared recipe: constant learning rate to 48,000 updates, then linear decay to zero at 60,000
NO_CURVE = {
    'own_decoding': 'a second readout of the GraphMF default runs',
    'ocaux': 'a second readout of the runs of the auxiliary object-condensation variation (oc_aux)',
}
# saved checkpoints re-read with the readout of the table (table_readout.csv), instead of the in-loop series
TABLE_READOUT = {row: tuple(range(4000, 60001, 4000)) for row in (AHR_ROW, REF_ROW)}
ZOOM_X, ZOOM_Y = (10000, 60000), (70.0, 96.0)
LABELS = {  # direct labels of pu0_money, broken over two lines where the label column is narrow
    'default': 'GraphMF default',
    'default_flex': 'RopeMF default',
    'edge': 'Edge classification',
    'oc_o2': 'Object condensation',
    'hv2': 'HEPTv2-inspired',
    'egt': 'EGT-inspired',
    AHR_ROW: 'AlphaHits-\ninspired',
    'v62606_tuned': 'Dynamic-query\nMaskFormer',
    'tok': 'TrackFormers-\ninspired',
    REF_ROW: 'TrackFormers-\ninspired,\nwith Refiner',
    'no_edge_features': 'no relative\nedge geometry',
    'no_mask_attention': 'no mask attention',
    'ignore_nontarget': 'ignore\nnon-target hits',
    'no_graph': 'attention to all hits',
    'norope_fg': 'no RoPE',
    'dyn_knn': 'graph + dynamic\nkNN attention',
}


@dataclass
class Curve:
    key: str
    label: str
    kind: str  # 'default' | 'default_flex' | 'arm' | 'emu'
    graph: bool
    runs: tuple
    mean: np.ndarray  # seed mean of the tight efficiency [%] at `updates`
    labelled: bool
    updates: tuple = UPDATES
    sd: np.ndarray = None  # standard deviation over seeds (n - 1) at `updates`; zero for one seed


def verify(folder=RESULTS):
    expected = dict(reversed(line.split()) for line in (folder / 'SHA256SUMS').read_text().splitlines())
    if sorted(expected) != sorted(FILES):
        raise ValueError(f'{folder}/SHA256SUMS lists {sorted(expected)}')
    for name, digest in expected.items():
        if hashlib.sha256((folder / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f'{folder}/{name}: sha256 differs from SHA256SUMS')


def histories(folder=RESULTS, name='histories.csv'):
    """{run: {update: tight efficiency [%]}} from the matched and target counts of histories.csv (in-loop series) or
    table_readout.csv (saved checkpoints re-read with the readout of the table)."""
    verify(folder)
    out = {}
    with open(folder / name, newline='') as stream:
        for r in csv.DictReader(stream):
            out.setdefault(r['run'], {})[int(r['update'])] = 100 * int(r['tight_matched']) / int(r['targets'])
    return out


def point_runs():
    """{point key of the summary figure: runs behind the point}: the successful seeds of the test readout."""
    te = ablation_results()['splits']['test1000']
    emu = emulation_results('test1000')
    out = {}
    for p in pm.load_points():
        if p.kind == 'emu':
            row = next(n for n in pm.EMU[p.key][2] if n in emu['rows'])
            ok = {str(s) for s in emu['rows'][row]['seeds_ok']}
            runs = [
                name.split('@')[0]
                for k, name in emu['sources'].items()
                if k.rsplit(':', 1)[0] == row and k.rsplit(':', 1)[1] in ok
            ]
        else:
            condition = p.key if p.kind != 'arm' else pm._hyp(te, p.key)['arm']
            ok = set(te['conditions'][condition]['successes'])
            runs = [run for run in te['sources'] if pm._arm_of(run) == p.key and int(run.rsplit('_s', 1)[1]) in ok]
        if len(runs) != p.n:
            raise ValueError(f'{p.key}: {len(runs)} runs for a point of {p.n} seeds')
        out[p.key] = tuple(runs)
    return out


def run_series(points, run):
    """Efficiency of a run at UPDATES; a missing interior evaluation is interpolated linearly in the update."""
    have = sorted(u for u in points if u in UPDATES)
    if not have or have[0] != UPDATES[0] or have[-1] != UPDATES[-1] or len(UPDATES) - len(have) > 1:
        raise ValueError(f'{run}: 128-event evaluations at {sorted(points)}')
    return np.interp(UPDATES, have, [points[u] for u in have])


def labelled_keys(pts):
    """The labelled points of the summary figure: the defaults, the emulations and published architectures, the
    variations outside the box of its panel (b), and the variations on the frontier inside the box."""

    def inbox(p):
        return pm.PAPER_ZX[0] <= p.fake <= pm.PAPER_ZX[1] and pm.PAPER_ZY[0] <= p.eff <= pm.PAPER_ZY[1]

    front = pm.frontier(pts)
    return {p.key for p in pts if p.kind != 'arm' or not inbox(p) or p in front}


def curves(folder=RESULTS):
    hist, runs, pts = histories(folder), point_runs(), pm.load_points()
    reread = histories(folder, 'table_readout.csv')
    named = labelled_keys(pts)
    out = []
    for p in pts:
        if p.key in NO_CURVE:
            continue
        if p.key in TABLE_READOUT:  # every saved checkpoint of every run, no interpolation
            updates = TABLE_READOUT[p.key]
            series = np.array([[reread[run][u] for u in updates] for run in runs[p.key]])
        else:
            updates = UPDATES
            series = np.stack([run_series(hist[run], run) for run in runs[p.key]])
        sd = series.std(0, ddof=1) if len(series) > 1 else np.zeros(series.shape[1])
        out.append(
            Curve(
                p.key,
                LABELS.get(p.key, p.label),
                p.kind,
                p.graph,
                runs[p.key],
                series.mean(0),
                p.key in named,
                updates,
                sd,
            )
        )
    return out


# ---------------------------------------------------------------- drawing
GREY = '#c4c4c4'


def line_style(c):
    colour = pm.OURS if c.graph else pm.PUB
    if c.kind in ('default', 'default_flex'):
        return dict(color=colour, lw=2.3, ls='-', zorder=6, solid_capstyle='round')
    if c.kind == 'emu':
        return dict(color=colour, lw=1.15, ls=(0, (3.2, 1.3)), zorder=5)
    if not c.labelled:  # context only: grey, behind everything that carries a label
        return dict(color=GREY, lw=0.5, ls='-', zorder=2)
    return dict(color=colour, lw=1.05, ls='-', zorder=4)


def spread(y, heights, lo, hi):
    """Label centres in the order of y, stacked without overlap inside [lo, hi]: overlapping neighbours are merged
    into a block that is centred on the mean of its wanted positions."""
    order = [int(i) for i in np.argsort(y)]
    blocks = []  # [indices, bottom edge]
    for i in order:
        blocks.append([[i], y[i] - heights[i] / 2])
        while True:
            members, bottom = blocks[-1]
            offsets = np.cumsum([0.0] + [heights[j] for j in members[:-1]]) + np.array(
                [heights[j] / 2 for j in members]
            )
            bottom = float(np.mean([y[j] for j in members] - offsets))
            bottom = min(max(bottom, lo), hi - sum(heights[j] for j in members))
            blocks[-1][1] = bottom
            if len(blocks) > 1 and blocks[-2][1] + sum(heights[j] for j in blocks[-2][0]) > bottom:
                blocks[-2][0] += blocks.pop()[0]
            else:
                break
    out = np.empty(len(y))
    for members, bottom in blocks:
        for j in members:
            out[j] = bottom + heights[j] / 2
            bottom += heights[j]
    return out


def end_labels(fig, ax, items, fontsize, lo, hi):
    """Direct labels right of the axes, joined to the line ends by leader lines. items: [(curve, y at the end)]."""
    if not items:
        return
    fig.canvas.draw()
    per_point = (ax.get_ylim()[1] - ax.get_ylim()[0]) / (
        ax.get_window_extent().height * 72 / fig.dpi
    )  # data units per pt
    heights = [((1 + c.label.count('\n')) * 0.92 + 0.38) * fontsize * per_point for c, _ in items]
    pos = spread([float(y) for _, y in items], heights, lo, hi)
    for (c, y), yl in zip(items, pos, strict=True):
        colour = pm.OURS if c.graph else pm.PUB
        bold = c.kind != 'arm'
        ax.annotate(
            c.label,
            xy=(c.updates[-1], y),
            xytext=(1.08, yl),
            textcoords=ax.get_yaxis_transform(),
            ha='left',
            va='center',
            fontsize=fontsize,
            color=pm.INK,
            weight='bold' if bold else 'normal',
            linespacing=1.0,
            annotation_clip=False,
            arrowprops=dict(arrowstyle='-', color=colour, lw=0.5, shrinkA=1.5, shrinkB=0.5, relpos=(0, 0.5)),
        )


def updates_axis(ax, lo, hi, ticks):
    ax.set_xscale('log')
    ax.set_xlim(lo, hi)
    ax.xaxis.set_major_locator(FixedLocator(ticks))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f'{v / 1000:g}k'))
    ax.set_xlabel('Training updates')


BANDS = ('labelled', 'defaults', 'none')  # which curves get a band of one standard deviation over seeds


def banded(c, bands):
    if bands == 'labelled':
        return c.labelled
    return bands == 'defaults' and c.kind in ('default', 'default_flex')


def figure(cs, out, bands='labelled'):
    """(a) all curves; (b) the dashed box of (a). Drawn at the printed width (\\textwidth), text at about 8 pt."""
    width, height = 6.18, 4.2
    fig = plt.figure(figsize=(width, height))
    bottom, top = 1.08 / height, 1 - 0.25 / height
    ax1 = fig.add_axes([0.47 / width, bottom, 1.40 / width, top - bottom])
    ax2 = fig.add_axes([3.17 / width, bottom, 1.62 / width, top - bottom])
    last = UPDATES[-1]
    if any(c.updates[-1] != last for c in cs):
        raise ValueError(f'curves that do not end at {last} updates: {[c.key for c in cs if c.updates[-1] != last]}')
    for ax in (ax1, ax2):
        pm.style_ax(ax)
        ax.axvspan(DECAY_START, UPDATES[-1], facecolor=pm.INK, alpha=0.06, lw=0, zorder=1)
        for c in cs:
            style = line_style(c)
            if banded(c, bands):
                ax.fill_between(
                    np.array(c.updates),
                    c.mean - c.sd,
                    c.mean + c.sd,
                    color=style['color'],
                    alpha=0.16,
                    lw=0,
                    zorder=style['zorder'] - 0.5,
                )
            ax.plot(np.array(c.updates), c.mean, **style)
    updates_axis(ax1, 4700, last, [5000, 10000, 20000, 40000, 60000])
    ax1.set_ylim(0, 100)
    ax1.set_ylabel(pm.YLAB)
    ax1.text(
        (DECAY_START * UPDATES[-1]) ** 0.5,
        2.0,
        'learning-rate decay',
        rotation=90,
        ha='center',
        va='bottom',
        fontsize=6.4,
        color=pm.INK2,
    )
    updates_axis(ax2, *ZOOM_X, [10000, 20000, 30000, 40000, 60000])
    ax2.set_ylim(*ZOOM_Y)
    ax2.yaxis.set_major_locator(FixedLocator(range(70, 97, 5)))
    box = (0, (3, 1.5))
    ax1.add_patch(
        plt.Rectangle(
            (ZOOM_X[0], ZOOM_Y[0]),
            ZOOM_X[1] - ZOOM_X[0],
            ZOOM_Y[1] - ZOOM_Y[0],
            fill=False,
            ls=box,
            lw=0.7,
            ec=pm.INK2,
            zorder=7,
            clip_on=False,
        )
    )
    ax1.text(ZOOM_X[0], ZOOM_Y[1] + 0.8, '(b)', fontsize=8.0, color=pm.INK2, va='bottom', ha='left')
    for sp in ax2.spines.values():
        sp.set_visible(True)
        sp.set_linestyle(box)
        sp.set_color(pm.INK2)
        sp.set_linewidth(0.7)
    ax1.set_title('(a) all configurations', loc='left', color=pm.INK)
    ax2.set_title('(b) dashed box of (a)', loc='left', color=pm.INK)
    named = [c for c in cs if c.labelled]

    def zoomed(c):  # the end of the curve is inside panel (b)
        return c.updates[-1] <= ZOOM_X[1] and c.mean[-1] >= ZOOM_Y[0]

    end_labels(fig, ax1, [(c, c.mean[-1]) for c in named if not zoomed(c)], 7.4, 0, 100)
    end_labels(fig, ax2, [(c, c.mean[-1]) for c in named if zoomed(c)], 7.4, ZOOM_Y[0], ZOOM_Y[1] + 0.8)
    emu = (0, (3.2, 1.3))
    handles = [
        Line2D([], [], color=pm.OURS, lw=2.3, label='GraphMF default'),
        Line2D([], [], color=pm.PUB, lw=2.3, label='RopeMF default'),
        Line2D([], [], color=GREY, lw=0.8, label='other configurations'),
        Line2D([], [], color=pm.OURS, lw=1.05, label='one change, graph'),
        Line2D([], [], color=pm.PUB, lw=1.05, label='one change, no module-map graph'),
        Line2D([], [], color=pm.OURS, lw=1.15, ls=emu, label='emulation, graph'),
        Line2D([], [], color=pm.PUB, lw=1.15, ls=emu, label='emulation, no module-map graph'),
    ]
    fig.legend(
        handles=handles,
        loc='lower center',
        ncol=3,
        frameon=False,
        bbox_to_anchor=(0.5, 0.0),
        handletextpad=0.5,
        columnspacing=1.2,
        handlelength=2.4,
        fontsize=7.2,
    )
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / 'pu0_histories.pdf')
    plt.close(fig)


def rank_correlation(cs, update):
    """Spearman rank correlation, over the curves of the 60,000-update schedule, of the efficiencies at `update` and
    at the last update."""
    means = np.stack([c.mean for c in cs if c.updates == UPDATES])
    ranks = [np.argsort(np.argsort(means[:, j])) for j in (UPDATES.index(update), len(UPDATES) - 1)]
    return float(np.corrcoef(*ranks)[0, 1])


def macros(cs):
    values = {'PuZeroHistoryCurves': str(len(cs)), 'PuZeroHistoryRankTenK': f'{rank_correlation(cs, 10000):.2f}'}
    lines = ['% Generated by pu0_histories.py; do not edit.']
    lines += [rf'\newcommand{{\{name}}}{{{value}}}' for name, value in values.items()]
    return '\n'.join(lines) + '\n'


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--out', type=Path, default=PAPER, help='paper root (writes fig/ and macros/)')
    parser.add_argument(
        '--bands',
        choices=BANDS,
        default='labelled',
        help='curves with a band of one standard deviation over seeds (paper: labelled)',
    )
    args = parser.parse_args()
    plt.rcParams.update(pm.RC)
    cs = curves()
    figure(cs, args.out / 'fig', args.bands)
    (args.out / 'macros').mkdir(parents=True, exist_ok=True)
    (args.out / 'macros/pu0_histories.tex').write_text(macros(cs))
    print(f'{len(cs)} curves; no curve: {sorted(NO_CURVE)}')


if __name__ == '__main__':
    main()
