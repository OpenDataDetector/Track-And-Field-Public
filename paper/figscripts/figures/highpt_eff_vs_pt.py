"""High-pT appendix figure (fig/highpt_eff_vs_pt.pdf): technical tight efficiency against truth pT.

Port of reports/highpt-appendix/heldout/scripts/plot_combined.py with KNN84=1 (pilot run root), reading the committed
counts in paper/results/highpt: 9,883 PU200 events (the 1,000 diagnostic events and 8,883 held-out test
events), shared hits. Top: pooled pre-fit technical efficiency at tight DM per trackeff_vs_LogPt bin, with binomial
bands. Bottom: each extension minus its own base, mean of the per-group differences with a 95% t interval over the
79 paired groups. Writes highpt_eff_vs_pt.{pdf,png,json} into --out. One change from plot_combined.py: the
EG_dynknn_ft84k legend reads '84k updates' instead of 'fine-tune 63k to 84k updates', because that run has the kNN
from the first update and the schedule of the EdgeGeo paper run (restart of pl_eg_pu200_dynknn_s42 at 63,000).
"""

import argparse
import json
from pathlib import Path

import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, NullFormatter, ScalarFormatter

from figscripts.utils import diffeff, style
from figscripts.utils import highpt_results as hr
from figscripts.utils.model_names import CKF_TRACKS
from figscripts.utils.report_data import rebin_counts

# (legend label, model, colour, marker, line style, line width): EdgeGeo-based curves solid, FlexGeo-based dashed.
# Base models take the paper palette (style.COLOURS); each extension takes a shade of its base colour.
KNN_CLUSTER = '#1d7fc4'  # darker GraphMF-kNN sky blue
ROPE_CLUSTER = '#7fc97f'  # lighter RopeMF green
ROPE_OVERLAY = '#0f5130'  # darker RopeMF green
SERIES = [
    ('Published CKF tracks', 'CKF', style.COLOURS['reference'], 'x', '-', 1.3),
    ('GNN + FastWalkthrough,\n2,424k updates', 'GNN', style.COLOURS['acorn'], 'P', ':', 1.5),
    ('GraphMF, 84k updates', 'EG_ext84k', style.COLOURS['edgegeo'], 'o', '-', 1.3),
    ('GraphMF-kNN,\n84k updates', 'EG_dynknn_ft84k', style.COLOURS['edgegeo_dynknn'], 'D', '-', 1.3),
    ('GraphMF-kNN + cluster features,\nfine-tune 63k to 84k updates', 'EG_dynknn_cf_ft84k', KNN_CLUSTER, 'X', '-', 1.3),
    ('RopeMF, 84k updates', 'FG_ext84k', style.COLOURS['box'], 'v', '--', 1.0),
    ('RopeMF + cluster features,\nfine-tune 63k to 84k updates', 'FG_cf_84k', ROPE_CLUSTER, 's', '--', 1.3),
    ('RopeMF + hard-scatter overlay,\n84k updates', 'OVC_ext_84k', ROPE_OVERLAY, '^', '--', 1.3),
]
# lower panel: (new, base, colour, marker, line style)
DIFFS = [
    ('FG_cf_84k', 'FG_ext84k', ROPE_CLUSTER, 's', '--'),
    ('OVC_ext_84k', 'FG_ext84k', ROPE_OVERLAY, '^', '--'),
    ('EG_dynknn_ft84k', 'EG_ext84k', style.COLOURS['edgegeo_dynknn'], 'D', '-'),
    # 2026-12-07: the cluster-feature fine-tune minus GraphMF-kNN, its own base (was GraphMF), as in the text
    ('EG_dynknn_cf_ft84k', 'EG_dynknn_ft84k', KNN_CLUSTER, 'X', '-'),
]


def bins_of(results, label):
    p = hr.pooled(results, label)
    e = results['edges']
    return rebin_counts(
        {
            'lo': e[:-1],
            'hi': e[1:],
            'accepted': np.asarray(p['accepted'], dtype=float),
            'total': np.asarray(p['total'], dtype=float),
        },
        factor=1,
    )


def build(results, out, label_events=None):
    """label_events: the event count printed on the figure, if it differs from the cohort (the paper prints 10,000)."""
    events = {hr.pooled(results, label)['events'] for _, label, *_ in SERIES}
    if len(events) != 1:
        raise ValueError('models are on different events')
    events = events.pop()
    meta = results['meta']
    plt = style.setup()
    fig, (ax, axd) = plt.subplots(2, 1, figsize=(style.PAGE, 6.2), sharex=True, gridspec_kw={'height_ratios': [2.3, 1]})
    handles = []
    record = {'sets': list(meta['cohort']['sets']), 'events': events, 'groups': len(results['groups'])}
    for label, tag, colour, marker, line, width in SERIES:
        bins = bins_of(results, tag)
        diffeff.draw_efficiency(
            ax, bins, 'trackeff_vs_LogPt', color=colour, marker=marker, ms=4, mfc=colour, mec=colour, mew=0.9, ls=line
        )
        ax.lines[-1].set_linewidth(width)
        handles.append(
            Line2D([], [], color=colour, marker=marker, lw=width, ls=line, label=CKF_TRACKS if tag == 'CKF' else label)
        )
        _, b = diffeff.points(bins, 'trackeff_vs_LogPt')
        summary = hr.model_summary(results, tag)
        record[label] = {
            'tag': tag,
            'bins': [
                {
                    'lo': float(lo),
                    'hi': float(hi),
                    'accepted': float(a),
                    'total': float(n),
                    'eff': float(e),
                    'err': float(r),
                }
                for lo, hi, a, n, e, r in zip(
                    b['lo'], b['hi'], b['accepted'], b['total'], b['eff'], b['err'], strict=True
                )
            ],
            'tight_8_100': summary['tight_8_100'],
            'tight_8_100_counts': summary['tight_8_100_counts'],
        }
    ax.set_ylabel('Technical efficiency, tight [%]')
    style.percent_axis(ax)
    for k, (new, ref, colour, marker, line) in enumerate(DIFFS):
        _, bin_diffs = hr.paired(results, ref, new)
        rows = [r for r in bin_diffs if r['hi'] > diffeff.PT_MIN]
        lo = np.array([max(r['lo'], diffeff.PT_MIN) for r in rows])
        hi = np.array([r['hi'] for r in rows])
        x = np.sqrt(lo * hi) * (1 + 0.045 * (k - (len(DIFFS) - 1) / 2))
        y = np.array([r['mean'] for r in rows])
        ci = np.array([r['ci95'] for r in rows])
        bars = axd.errorbar(
            x, y, yerr=[y - ci[:, 0], ci[:, 1] - y], fmt=marker, color=colour, ms=4, lw=1.0, capsize=0, elinewidth=1.0
        )
        for b in bars[2]:
            b.set_linestyle(line)
        record[f'diff {new} - {ref}'] = rows
    axd.axhline(0, color='0.3', lw=0.8)
    axd.set_ylabel('Difference to\nown base [pp]')
    axd.set_xscale('log')
    axd.set_xlim(diffeff.PT_MIN, 100)
    axd.xaxis.set_major_locator(FixedLocator([1, 2, 5, 10, 20, 50, 100]))
    axd.xaxis.set_major_formatter(ScalarFormatter())
    axd.xaxis.set_minor_formatter(NullFormatter())
    axd.set_xlabel(r'Particle $p_\mathrm{T}$ [GeV]')
    fig.text(0.12, 0.99, style.pu200_label(label_events or events), va='top')
    fig.legend(handles=handles, loc='lower center', ncol=2)
    fig.tight_layout(rect=(0, 0.17, 1, 0.93), h_pad=0.6)
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / 'highpt_eff_vs_pt.pdf')
    fig.savefig(out / 'highpt_eff_vs_pt.png', dpi=200)
    plt.close(fig)
    (out / 'highpt_eff_vs_pt.json').write_text(json.dumps(record, indent=1))
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results', type=Path, default=hr.RESULTS)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    build(hr.load(args.results), args.out)


if __name__ == '__main__':
    main()
