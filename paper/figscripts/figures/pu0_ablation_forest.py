"""PU0 ablation forest (fig/ablation_forest.pdf) and final ablation table (tables/ablation_table.tex).

Port of R/reports/paper-plots/final_ablation_2026-11-24/plot.py (forest() and table()); the statistics are
regenerated from results/pu0-ablation/ by figscripts.utils.pu0_results.ablation_results() (= results-final/results.json
of analyze_final.py). Run: python paper/plot.py pu0_ablation_forest [--out DIR]
"""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

from figscripts.utils.paper_paths import PAPER  # noqa: E402
from figscripts.utils.pu0_results import ablation_results  # noqa: E402

GRAPH, FREE = '#3b7dd8', '#c8691c'
INK, MUTED, GRIDC = '#1f1f1f', '#6b6b6b', '#e4e4e4'
RC = {'font.family': 'DejaVu Sans', 'font.size': 9, 'axes.edgecolor': MUTED, 'axes.labelcolor': INK,
      'xtick.color': MUTED, 'ytick.color': MUTED, 'axes.spines.top': False, 'axes.spines.right': False}

LABEL = {
    'no_edge_features': 'no edge features', 'no_mask_attention': 'no mask attention', 'no_hit_update': 'no hit update',
    'feat_size': 'cluster size inputs$^\\dagger$', 'pt_weight': '$p_\\mathrm{T}$-weighted mask loss',
    'no_dice': 'no Dice loss', 'no_matched_focal': 'no matched focal loss', 'final_only': 'final-layer loss only',
    'ce_loss_only': 'per-hit CE loss only', 'ignore_nontarget': 'ignore non-target hits',
    'shared_cost': 'cost = loss (Hungarian)', 'sinkhorn': 'Sinkhorn matching', 'sinkhorn_ts': 'Sinkhorn, scaled cost',
    'denoise': 'denoising queries', 'dec4': '4 decoder layers', 'own_decoding': 'ownership decoding',
    'infonce': 'InfoNCE', 'hinge': 'pairwise hinge', 'oc_aux': 'object condensation (auxiliary)',
    'influencer_aux': 'influencer loss', 'dyn_knn': 'graph + dynamic kNN attention',
    'head_windows': 'per-head windows', 'lr_half': 'halved LR (0.5$\\times$ default)',
    'feat_d1nc': 'cluster size + meas. model$^\\dagger$', 'softmax_full': 'softmax + ownership',
    'no_graph': 'attention to all hits', 'knn_only': 'dynamic kNN attention',
    'denoise_fg': 'denoising queries', 'hinge_fg': 'pairwise hinge', 'shared_cost_fg': 'cost = loss (Hungarian)',
    'knn_fg': 'window + dynamic kNN attention',
    'softmax_full - ce_loss_only': 'softmax + ownership $-$ CE only', 'infonce - hinge': 'InfoNCE $-$ hinge',
    'composite - feat_d1nc': 'cluster inputs + denoising $-$ cluster inputs$^\\dagger$',
    'composite - denoise': 'cluster inputs + denoising $-$ denoising$^\\dagger$',
    'no_graph - no_edge_features': 'attention to all hits $-$ no edge features',
    'knn_only - dyn_knn': 'dynamic kNN attention $-$ graph + dynamic kNN',
    'composite - default': 'cluster inputs + denoising$^\\dagger$', 'default_repeat - default': 'same-seed rerun',
}
GRAPH_ARMS = ['no_edge_features', 'no_mask_attention', 'no_hit_update', 'feat_size', 'pt_weight', 'no_dice',
              'no_matched_focal', 'final_only', 'ce_loss_only', 'ignore_nontarget', 'shared_cost', 'sinkhorn',
              'sinkhorn_ts', 'denoise', 'dec4', 'own_decoding', 'infonce', 'hinge', 'oc_aux', 'influencer_aux',
              'dyn_knn', 'lr_half', 'feat_d1nc', 'softmax_full']
FREE_EG = ['no_graph', 'knn_only']
FREE_FG = ['head_windows', 'denoise_fg', 'hinge_fg', 'shared_cost_fg', 'knn_fg']
FAM_TITLE = [('F0', 'Default components'), ('F1', 'Hit input features'), ('F2', 'High-$p_\\mathrm{T}$ weighting'),
             ('F3', 'Mask loss form'), ('F3T', 'Training targets'), ('F4', 'Matching'),
             ('F5', 'Decoder and queries'), ('F6', 'Encoder objectives'), ('F7E', 'Encoder attention (EdgeGeo)'),
             ('F8', 'Training recipe'), ('B', 'Bundles'), ('C', 'Contrasts between arms'),
             ('L', 'Two-block composite (contrasts)'),
             ('G', 'No module-map graph (EdgeGeo encoder, against the EdgeGeo default)'),
             ('GC', 'No module-map graph (contrasts)'), ('F7F', 'Window attention (FlexGeo default)'),
             ('FT', 'Arms on FlexGeo (FlexGeo default)')]


def t_of(split, h):
    return split['hypotheses'][h]['endpoints']['tight']


def uni(s):
    return s.replace('$^\\dagger$', '†').replace('$p_\\mathrm{T}$', 'pT').replace('$\\times$', '×') \
        .replace('$-$', '−')


def n_collapsed(TE, h):
    return sum(1 for s in TE['conditions'][h['arm']]['per_seed'].values() if s['state'] == 'collapsed')


def forest(TE, out):
    XMIN, XMAX = -9.0, 5.0
    layout, y = [], 0
    blocks = [('Module-map graph: arms against the EdgeGeo default', GRAPH_ARMS, GRAPH, 'o'),
              ('No module-map graph: EdgeGeo encoder, against the EdgeGeo default', FREE_EG, FREE, 's'),
              ('No module-map graph: FlexGeo windows, against the FlexGeo default', FREE_FG, FREE, 's')]
    for title, keys, c, mk in blocks:
        layout.append((y, 'header', title, c, mk))
        y += 1
        est = [k for k in keys if TE['hypotheses'][k]['estimable']]
        est.sort(key=lambda k: -t_of(TE, k)['D'])
        for k in est:
            layout.append((y, 'row', k, c, mk))
            y += 1
        for k in keys:
            if k not in est:
                layout.append((y, 'na', k, c, mk))
                y += 1
        y += 0.5
    fig = plt.figure(figsize=(10.4, 0.27 * y + 1.5), dpi=200)
    ax = fig.add_axes([0.25, 0.10, 0.37, 0.86])
    ax.axvspan(-1, 1, color=GRIDC, alpha=0.5, lw=0, zorder=0)
    ax.axvline(0, color=MUTED, lw=0.8, zorder=1)
    ax.grid(True, axis='x', color=GRIDC, lw=0.6)
    ax.set_axisbelow(True)
    tr = ax.get_yaxis_transform()
    RX = 1.03
    ax.text(RX, -0.8, 'test difference [95% interval]', transform=tr, ha='left', va='center', fontsize=7.2,
            weight='bold', color=INK, clip_on=False)
    ticks, labels = [], []
    for yy, kind, k, c, mk in layout:
        if kind == 'header':
            ax.text(-0.66, yy, k, transform=tr, ha='left', va='center', fontsize=8.0, weight='bold', color=INK,
                    clip_on=False)
            continue
        h = TE['hypotheses'][k]
        ticks.append(yy)
        labels.append(uni(LABEL[k]))
        if kind == 'na':
            fa = h['endpoint_F']['arm_failures']
            cond = TE['conditions'][h['arm']]
            ncol = n_collapsed(TE, h)
            txt = (f"collapsed in {ncol} of {len(cond['seeds'])} seeds" if ncol
                   else f"not estimable: {fa} of {len(cond['seeds'])} seeds failed")
            ax.text(XMIN + 0.2, yy, txt, va='center', ha='left', fontsize=7.0, color=MUTED, style='italic')
            continue
        t = t_of(TE, k)
        D, (lo, hi) = t['D'], t['ci95']
        sig = h.get('holm_family_p', 1) < 0.05
        if D < XMIN:
            ax.annotate('', (XMIN, yy), (XMIN + 1.0, yy), arrowprops=dict(arrowstyle='->', color=c, lw=1.4))
        else:
            ax.plot([max(lo, XMIN), min(hi, XMAX)], [yy, yy], color=c, lw=1.8, zorder=3, solid_capstyle='round')
            ax.scatter(D, yy, s=34, marker=mk, color=c if sig else 'white', edgecolors=c, linewidths=1.3, zorder=4)
            for edge, outside in ((XMIN, lo < XMIN), (XMAX, hi > XMAX)):
                if outside:
                    ax.annotate('', (edge, yy), (edge + (0.5 if edge < 0 else -0.5), yy),
                                arrowprops=dict(arrowstyle='->', color=c, lw=1.2))
        ncol = n_collapsed(TE, h)
        ax.text(RX, yy, f"{D:+.2f} [{lo:+.2f}, {hi:+.2f}]".replace('-', '−')
                + (f"  ({ncol} of {len(TE['conditions'][h['arm']]['seeds'])} seeds collapsed)" if ncol else ''),
                transform=tr, va='center', ha='left', fontsize=7.2, color=INK, clip_on=False)
    ax.set_yticks(ticks)
    ax.set_yticklabels(labels, fontsize=7.6, color=INK)
    ax.tick_params(axis='y', length=0)
    ax.set_ylim(y - 0.3, -1.3)
    ax.set_xlim(XMIN, XMAX)
    ax.spines['left'].set_visible(False)
    ax.set_xlabel('Difference in technical tight efficiency to the matched default [percentage points]')
    handles = [Line2D([], [], marker='o', ls='-', color=GRAPH, mec=GRAPH, ms=6, label='module-map graph'),
               Line2D([], [], marker='s', ls='-', color=FREE, mec=FREE, ms=6, label='no module-map graph'),
               Line2D([], [], marker='o', ls='', color='white', mec=INK, ms=6, label='Holm p ≥ 0.05 (family)')]
    fig.legend(handles=handles, loc='lower left', bbox_to_anchor=(0.01, 0.0), ncol=3, fontsize=7.2, frameon=False)
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / 'ablation_forest.pdf')
    plt.close(fig)


def sg(x):
    return f'${x:+.2f}$'


def ci(t):
    return f"{sg(t['D'])} [{sg(t['ci95'][0])}, {sg(t['ci95'][1])}]"


def fk(h):
    f = h['endpoints']['fake_vl']
    return f"${f['D']:+.3f}$" if 'D' in f else ''


def hp(p):
    return '$<10^{-4}$' if p < 1e-4 else f'{p:.4f}'


def table(TE, DE):
    L = [r'\begin{tabular}{@{}lcrrrrrl@{}}', r'\toprule',
         r'Arm & Pairs & $\Delta$ tight, dev. [pt] & $\Delta$ tight, test [pt] & $\Delta$ perfect, test [pt] & '
         r'$\Delta$ loose DM fake rate, test [pt] & Holm $p$ & Note \\', r'\midrule']
    for fam, title in FAM_TITLE:
        ids = [k for k, h in TE['hypotheses'].items() if h['family'] == fam]
        L.append(rf'\multicolumn{{8}}{{@{{}}l}}{{\textit{{{title}}}}} \\')
        for k in ids:
            h = TE['hypotheses'][k]
            t, d = t_of(TE, k), t_of(DE, k)
            pairs = f"{h['n_prime']}/{h['planned_pairs']}"
            ncol = n_collapsed(TE, h)
            nfail = h['endpoint_F']['arm_failures']
            note = []
            if ncol:
                note.append(f'{ncol} collapsed')
            if nfail - ncol:
                note.append(f'{nfail - ncol} failed')
            if not h['estimable']:
                if 'D' in t:
                    row = f"{LABEL[k]} & {pairs} & {sg(d['D'])} & {sg(t['D'])} (n.e.) & & & -- & {', '.join(note)} \\\\"
                else:
                    row = (f"{LABEL[k]} & {pairs} & \\multicolumn{{4}}{{c}}{{no successful seed}} & -- & "
                           f"{', '.join(note)} \\\\")
                L.append(row)
                continue
            star = r'\,$^\ast$' if h.get('holm_family_p', 1) < 0.05 else ''
            pf = h['endpoints'].get('perfect')
            perf = ci(pf) if pf else ''
            sign = '' if (d['D'] > 0) == (t['D'] > 0) else 'sign differs from dev.'
            if sign:
                note.append(sign)
            L.append(f"{LABEL[k]} & {pairs} & {sg(d['D'])} & {ci(t)}{star} & {perf} & {fk(h)} & "
                     f"{hp(h.get('holm_family_p', 1))} & {', '.join(note)} \\\\")
        L.append(r'\midrule')
    L.append(r'\multicolumn{8}{@{}l}{\textit{Descriptive (not registered), against the EdgeGeo default}} \\')
    for k, v in TE['descriptive'].items():
        t, d = v['endpoints']['tight'], DE['descriptive'][k]['endpoints']['tight']
        pf = v['endpoints'].get('perfect')
        L.append(f"{LABEL[k]} & {v['n_prime']} & {sg(d['D'])} & {ci(t)} & {ci(pf) if pf else ''} & {fk(v)} & -- & \\\\")
    L += [r'\bottomrule', r'\end{tabular}']
    return '\n'.join(L) + '\n'


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out', type=Path, default=PAPER, help='paper root (writes fig/ and tables/)')
    args = ap.parse_args()
    plt.rcParams.update(RC)
    res = ablation_results()
    TE, DE = res['splits']['test1000'], res['splits']['eval1000']
    forest(TE, args.out / 'fig')
    (args.out / 'tables').mkdir(parents=True, exist_ok=True)
    (args.out / 'tables/ablation_table.tex').write_text(table(TE, DE))


if __name__ == '__main__':
    main()
