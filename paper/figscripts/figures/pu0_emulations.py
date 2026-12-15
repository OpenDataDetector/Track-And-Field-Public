"""PU0 emulations of published track finders: tables/litemu_final.tex and fig/pu0_litemu_forest.pdf.

Port of R/reports/paper-plots/final_litemu_2026-11-24/table.py and plot.py (forest, test1000). The statistics are
regenerated from results/pu0-ablation/ by figscripts.utils.pu0_results.emulation_results() (= litemu3/analyze3.py
results_<split>.json); the rows are results/pu0-ablation/emulations/FREEZE.json.
Run: python paper/plot.py pu0_emulations [--out DIR]
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

from figscripts.utils.model_names import DEFAULT_MASKFORMER  # noqa: E402
from figscripts.utils.paper_paths import PAPER  # noqa: E402
from figscripts.utils.pu0_results import AHR_ROW, REF_ROW, emulation_results  # noqa: E402
from figscripts.utils.pu0_stats import RESULTS  # noqa: E402

GRAPH, FREE = '#3b7dd8', '#c8691c'
INK, MUTED, GRIDC = '#1f1f1f', '#6b6b6b', '#e4e4e4'
RC = {
    'font.family': 'DejaVu Sans',
    'font.size': 9,
    'axes.edgecolor': MUTED,
    'axes.labelcolor': INK,
    'xtick.color': MUTED,
    'ytick.color': MUTED,
    'axes.spines.top': False,
    'axes.spines.right': False,
}
# table names (table.py)
NAME = {
    'eg_default': 'GraphMF default',
    'edge': 'Edge classification',
    'oc': 'Object condensation, untuned configuration',
    'oc_o2': 'Object condensation',
    'ocaux': 'Condensation readout, auxiliary head',
    'fg_default': 'RopeMF default',
    'hv2': 'HEPTv2-inspired',
    'lsh': 'HEPTv2-inspired, LSH attention',
    'egt': 'EGT-inspired',
    'va2411': DEFAULT_MASKFORMER,
    'v62606': 'Dynamic-query MaskFormer, published configuration',
    'v62606_tuned': 'Dynamic-query MaskFormer',
    'no_graph': 'GraphMF without graph',
    'tok': 'TrackFormers-inspired',
    REF_ROW: 'TrackFormers-inspired, with Refiner',
    AHR_ROW: 'AlphaHits-inspired, with Refiner',
}
BLOCKS = [
    ('Module-map graph', ['eg_default', 'edge', 'oc', 'oc_o2', 'ocaux']),
    (
        'No module-map graph',
        ['fg_default', 'hv2', 'lsh', 'egt', 'va2411', 'v62606', 'v62606_tuned', 'no_graph', 'tok', REF_ROW, AHR_ROW],
    ),
]
# forest labels (plot.py)
LABEL = {
    'eg_default': 'GraphMF default',
    'fg_default': 'RopeMF default',
    'edge': 'Edge classification',
    'oc': 'Object condensation, registered',
    'oc_o2': 'Object condensation',
    'ocaux': 'Condensation readout, auxiliary head',
    'no_graph': 'GraphMF without graph (all hits)',
    'va2411': DEFAULT_MASKFORMER,
    'v62606': 'Dynamic-query MaskFormer, published',
    'v62606_tuned': 'Dynamic-query MaskFormer',
    'hv2': 'HEPTv2-inspired',
    'lsh': 'HEPTv2-inspired, LSH attention',
    'egt': 'EGT-inspired',
    'tok': 'TrackFormers-inspired',
    REF_ROW: 'TrackFormers-inspired, with Refiner',
    AHR_ROW: 'AlphaHits-inspired, with Refiner',
}
GRAPH_ROWS = ['edge', 'oc_o2', 'ocaux']  # 2026-11-27: tuned rows only; untuned rows in the table
FREE_ROWS = ['fg_default', 'hv2', 'lsh', 'egt', 'va2411', 'v62606_tuned', 'no_graph', 'tok', REF_ROW, AHR_ROW]


def freeze():
    """Frozen emulation rows plus the rows added after the freeze (emulations/ADDED.json, DEVIATIONS 26)."""
    f = json.loads((RESULTS / 'emulations/FREEZE.json').read_text())
    f['rows'] = {**f['rows'], **json.loads((RESULTS / 'emulations/ADDED.json').read_text())['rows']}
    return f


def table(test, rows):
    def f(x, nd=2):
        return f'{x:.{nd}f}'

    def sgn(x):
        return f'${x:+.2f}$'

    lines = [
        r'\begin{tabular}{lrrl}',
        r'\toprule',
        r'Configuration & \multicolumn{2}{c}{Test} & Difference to GraphMF default [pp] \\',
        r' & tight [\%] & fake [\%] & 95\% interval \\',
        r'\midrule',
    ]
    for title, keys in BLOCKS:
        lines.append(rf'\multicolumn{{4}}{{l}}{{\textit{{{title}}}}} \\')
        for k in keys:
            if k not in rows:
                continue
            rt = test['rows'][k]
            p = test['paired'].get(f'{k} - eg_default')
            diff = ''
            if p:
                t = p['tight']
                diff = f"{sgn(t['D'])} [{sgn(t['ci95'][0])}, {sgn(t['ci95'][1])}]"
            lines.append(f"{NAME[k]} & {f(rt['tight']['mean'])} & {f(rt['fake_vl']['mean'])} & {diff} \\\\")
        lines.append(r'\midrule')
    lines[-1] = r'\bottomrule'
    lines.append(r'\end{tabular}')
    return '\n'.join(lines) + '\n'


def forest(res, rows, out):
    layout, y = [], 0
    for title, keys in (('Module-map graph', GRAPH_ROWS), ('No module-map graph', FREE_ROWS)):
        keys = [k for k in keys if k in rows]
        keys.sort(key=lambda k: -res['paired'][f'{k} - eg_default']['tight']['D'])
        layout.append((y, 'header', title))
        y += 1
        for k in keys:
            layout.append((y, 'row', k))
            y += 1
        y += 0.4
    XMIN, XMAX = -8.0, 3.5
    fig = plt.figure(figsize=(9.0, 0.30 * y + 1.6), dpi=200)
    ax = fig.add_axes([0.30, 0.16, 0.36, 0.80])
    ax.axvspan(-1, 1, color=GRIDC, alpha=0.5, lw=0, zorder=0)
    ax.axvline(0, color=MUTED, lw=0.8, zorder=1)
    ax.grid(True, axis='x', color=GRIDC, lw=0.6)
    ax.set_axisbelow(True)
    tr = ax.get_yaxis_transform()
    RX = 1.03
    ax.text(
        RX,
        -0.7,
        'difference [95% interval]',
        transform=tr,
        ha='left',
        va='center',
        fontsize=7.4,
        weight='bold',
        color=INK,
        clip_on=False,
    )
    ax.text(
        RX + 0.56,
        -0.7,
        'pairs',
        transform=tr,
        ha='left',
        va='center',
        fontsize=7.4,
        weight='bold',
        color=INK,
        clip_on=False,
    )
    ticks, labels = [], []
    for yy, kind, k in layout:
        if kind == 'header':
            ax.text(
                -0.75,
                yy,
                k,
                transform=tr,
                ha='left',
                va='center',
                fontsize=8.4,
                weight='bold',
                color=INK,
                clip_on=False,
            )
            continue
        ticks.append(yy)
        labels.append(LABEL[k])
        p = res['paired'][f'{k} - eg_default']['tight']
        D, (lo, hi) = p['D'], p['ci95']
        c = GRAPH if rows[k]['graph'] else FREE
        mk = 'o' if rows[k]['graph'] else 's'
        if D < XMIN:
            ax.annotate('', (XMIN, yy), (XMIN + 1.1, yy), arrowprops=dict(arrowstyle='->', color=c, lw=1.4))
            ax.text(XMIN + 1.25, yy, 'off scale', va='center', ha='left', fontsize=7.0, color=MUTED, style='italic')
        else:
            ax.plot([max(lo, XMIN), min(hi, XMAX)], [yy, yy], color=c, lw=1.8, zorder=3, solid_capstyle='round')
            ax.scatter(D, yy, s=38, marker=mk, color=c, edgecolors='white', linewidths=1.0, zorder=4)
            for edge, outside in ((XMIN, lo < XMIN), (XMAX, hi > XMAX)):
                if outside:
                    ax.annotate(
                        '',
                        (edge, yy),
                        (edge + (0.5 if edge < 0 else -0.5), yy),
                        arrowprops=dict(arrowstyle='->', color=c, lw=1.2),
                    )
        ax.text(
            RX,
            yy,
            f"{D:+.2f} [{lo:+.2f}, {hi:+.2f}]",
            transform=tr,
            va='center',
            ha='left',
            fontsize=7.4,
            color=INK,
            clip_on=False,
        )
        ax.text(
            RX + 0.56, yy, f"{p['n']}", transform=tr, va='center', ha='left', fontsize=7.4, color=INK, clip_on=False
        )
    ax.set_yticks(ticks)
    ax.set_yticklabels(labels, fontsize=7.8, color=INK)
    ax.tick_params(axis='y', length=0)
    ax.set_ylim(y - 0.3, -1.2)
    ax.set_xlim(XMIN, XMAX)
    ax.spines['left'].set_visible(False)
    ax.set_xlabel('Difference in technical tight efficiency to the GraphMF default [percentage points]')
    handles = [
        Line2D([], [], marker='o', ls='-', color=GRAPH, mec='white', ms=6, label='module-map graph'),
        Line2D([], [], marker='s', ls='-', color=FREE, mec='white', ms=6, label='no module-map graph'),
    ]
    fig.legend(handles=handles, loc='lower left', bbox_to_anchor=(0.01, 0.0), ncol=2, fontsize=7.4, frameon=False)
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / 'pu0_litemu_forest.pdf')
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out', type=Path, default=PAPER, help='paper root (writes fig/ and tables/)')
    args = ap.parse_args()
    plt.rcParams.update(RC)
    rows = freeze()['rows']
    test = emulation_results('test1000')
    (args.out / 'tables').mkdir(parents=True, exist_ok=True)
    (args.out / 'tables/litemu_final.tex').write_text(table(test, rows))
    forest(test, rows, args.out / 'fig')


if __name__ == '__main__':
    main()
