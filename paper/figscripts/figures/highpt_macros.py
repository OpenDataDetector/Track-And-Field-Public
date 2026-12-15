"""High-pT appendix macros (macros/highpt.tex) and the tab:highpt tabular (tables/highpt.tex).

Reads paper/results/highpt: shared-hit ACTS counts on 9,883 PU200 events (the 1,000 diagnostic events and
8,883 held-out test events), 79 groups of about 125 events. Every number of the high-pT appendix that comes from
these events is a macro here, rounded once from the counts. Paired differences use the interval of
figscripts/utils/highpt_results.py. The qualitative statements of the text about the per-bin differences are checked
here, so that the generator fails when they no longer hold. Every MaskFormer checkpoint quoted must be registered in
models/manifest.json (matched by sha256).
"""

import argparse
import json
import math
from pathlib import Path

from figscripts.utils import highpt_results as hr

PAPER_ROOT = Path(__file__).resolve().parents[2]
# model -> macro stem
MODELS = {
    'CKF': 'Ckf',
    'GNN': 'Gnn',
    'EG_ext84k': 'Edge',
    'EG_dynknn_ft84k': 'EdgeKnn',
    'EG_dynknn_cf_ft84k': 'EdgeKnnCluster',
    'EG_69k': 'EdgeShort',
    'EG_dynknn_69k': 'EdgeKnnShort',
    'EG_br25k': 'EdgeBranch',
    'EG_dynknn_br25k': 'EdgeKnnBranch',
    'FG_ext84k': 'Flex',
    'FG_cf_84k': 'FlexCluster',
    'OVC_ext_84k': 'FlexOverlay',
}
# macro stem -> (new, base): paired difference new - base
PAIRS = {
    'ClusterGain': ('FG_cf_84k', 'FG_ext84k'),
    'OverlayGain': ('OVC_ext_84k', 'FG_ext84k'),
    'KnnGain': ('EG_dynknn_ft84k', 'EG_ext84k'),
    'KnnClusterGain': ('EG_dynknn_cf_ft84k', 'EG_ext84k'),
    'KnnClusterOverKnn': ('EG_dynknn_cf_ft84k', 'EG_dynknn_ft84k'),
    'KnnShortGain': ('EG_dynknn_69k', 'EG_69k'),
    'KnnBranchGain': ('EG_dynknn_br25k', 'EG_br25k'),
    'CkfOverEdge': ('CKF', 'EG_ext84k'),
    'CkfOverFlexCluster': ('CKF', 'FG_cf_84k'),
    'CkfOverKnn': ('CKF', 'EG_dynknn_ft84k'),
    'CkfOverKnnCluster': ('CKF', 'EG_dynknn_cf_ft84k'),
}
# pairs also given on the 1,000 diagnostic events alone (8 groups), to tie to results quoted only there
PAPER_PAIRS = {'OverlayGainPaper': ('OVC_ext_84k', 'FG_ext84k')}
# models whose checkpoint must be registered: every MaskFormer model quoted in the appendix
REGISTERED = tuple(label for label in MODELS if label not in ('CKF', 'GNN'))
GNN_CHECKPOINT = 'checkpoint.acorn.9n4w1opj.step2424000'
# tab:highpt: groups of (model, name, training, needs)
TABLE = [
    [
        ('CKF', 'CKF tracks', 'n/a', 'cluster shapes, calibrated uncertainties'),
        ('GNN', 'GNN + FastWalkthrough', '2{,}424{,}000', ''),
    ],
    [
        ('EG_ext84k', 'GraphMF', '84{,}000', ''),
        (
            'EG_dynknn_ft84k',
            'GraphMF-kNN',
            '84{,}000',
            r'\DynKnnStepIncreaseDefaultPercent{} to \DynKnnStepIncreaseContiguousPercent\% longer updates, '
            r'\DynKnnTrackerLatencyRatio{} times the track-finder latency',
        ),
        (
            'EG_dynknn_cf_ft84k',
            'GraphMF-kNN + cluster features',
            'fine-tune 63{,}000 to 84{,}000',
            'kNN cost, cluster inputs',
        ),
    ],
    [
        ('FG_ext84k', 'RopeMF', '84{,}000', ''),
        (
            'FG_cf_84k',
            'RopeMF + cluster features',
            'fine-tune 63{,}000 to 84{,}000',
            'cluster inputs, not in the public release',
        ),
        ('OVC_ext_84k', 'RopeMF + hard-scatter overlay', '84{,}000', '280{,}000 donor hard scatters'),
    ],
]
# the per-bin cluster-feature gain (mean over the groups, as drawn) is quoted up to and above this bin edge [GeV]
CLUSTER_SPLIT_GEV = 15.2


def thousands(value):
    return f'{value:,}'.replace(',', '{,}')


def low_edge(results):
    e = results['edges'][:-1]
    return float(e[e >= hr.HIGH_PT_MIN][0])


def check_registry(results, registry):
    by_sha = {r['sha256']: name for name, r in registry['artifacts'].items() if 'sha256' in r}
    found = {}
    for label in REGISTERED:
        sha = results['meta']['models'][label]['inference']['checkpoint_sha256']
        if sha not in by_sha:
            raise ValueError(f'{label}: checkpoint {sha} is not in the model manifest')
        found[label] = by_sha[sha]
    gnn = results['meta']['models']['GNN']['inference']['checkpoint_sha256']
    if registry['artifacts'][GNN_CHECKPOINT]['sha256'] != gnn:
        raise ValueError(f'GNN: edge scores from checkpoint {gnn}, not {GNN_CHECKPOINT}')
    found['GNN'] = GNN_CHECKPOINT
    return found


def pair_lines(stem, diff):
    lines = []
    for suffix, key in (('All', 'technical_tight'), ('HighPt', 'tight_8_100')):
        d = diff[key]
        lines += [
            rf'\newcommand{{\Highpt{stem}{suffix}}}{{{d["diff"]:+.2f}}}',
            rf'\newcommand{{\Highpt{stem}{suffix}Size}}{{{abs(d["diff"]):.2f}}}',
            rf'\newcommand{{\Highpt{stem}{suffix}Low}}{{{d["low"]:+.2f}}}',
            rf'\newcommand{{\Highpt{stem}{suffix}High}}{{{d["high"]:+.2f}}}',
        ]
    floor = math.floor(diff['technical_tight']['group_min'] * 100) / 100  # rounded down: the text says 'at least'
    lines.append(rf'\newcommand{{\Highpt{stem}AllGroupMin}}{{{floor:.2f}}}')
    return lines


def bins_above_one(results, new, base):
    """Per-bin differences of the bins drawn in the figure; every drawn bin must be present."""
    e = results['edges']
    drawn = [(float(lo), float(hi)) for lo, hi in zip(e[:-1], e[1:], strict=True) if hi > 1.0]
    rows = [r for r in hr.paired(results, base, new)[1] if r['hi'] > 1.0]
    if [(r['lo'], r['hi']) for r in rows] != drawn:
        raise ValueError(f'{new} - {base}: a drawn pT bin has no paired difference')
    return rows


def check_statements(results):
    """The per-bin statements of the appendix text; raises when one no longer holds."""

    def positive(rows):
        return all(r['ci95'][0] > 0 for r in rows)

    cluster = bins_above_one(results, *PAIRS['ClusterGain'])
    split = [abs(r['lo'] - CLUSTER_SPLIT_GEV) < 0.05 for r in cluster]
    if sum(split) != 1:
        raise ValueError(f'no bin edge at {CLUSTER_SPLIT_GEV} GeV')
    k = split.index(True)
    width = [r['ci95'][1] - r['ci95'][0] for r in cluster]
    if not positive(cluster) or min(width[k:]) <= max(width[:k]):
        raise ValueError(
            'cluster features: gain not significant in every bin, or the intervals above the split '
            'are not wider than below'
        )
    overlay = bins_above_one(results, *PAIRS['OverlayGain'])
    if min(range(len(overlay)), key=lambda i: overlay[i]['mean']) != 0 or overlay[0]['ci95'][1] >= 0:
        raise ValueError('overlay: the largest drop is not in the lowest pT bin')
    for stem in ('KnnGain', 'KnnClusterGain'):
        if not positive(bins_above_one(results, *PAIRS[stem])):
            raise ValueError(f'{stem}: an interval includes zero')
    return cluster[:k], cluster[k:]


def macros(results, registered):
    meta = results['meta']
    cohort = meta['cohort']
    if cohort['events'] != 9883 or cohort['groups'] != 79 or cohort['sets']['paper']['events'] != 1000:
        raise ValueError('expected 9,883 events in 79 groups, 1,000 of them diagnostic')
    targets = {int(hr.model_summary(results, label)['tight_8_100_counts'][1]) for label in MODELS}
    if len(targets) != 1:
        raise ValueError('models have different high-pT targets')
    lines = [
        '% Generated by paper/figscripts/figures/highpt_macros.py from paper/results/highpt;',
        '% do not edit. Shared hits, pre-fit, technical selection, on 9,883 PU200 events: the 1,000 diagnostic',
        '% events and 8,883 held-out test events; intervals over 79 paired groups of about 125 events',
        '% (*Paper*: the 8 groups of the diagnostic events). Signed differences: new minus base; *Size: magnitude.',
        '% Registered checkpoints: ' + ', '.join(f'{k} = {v}' for k, v in registered.items()) + '.',
        rf'\newcommand{{\HighptEvents}}{{{thousands(cohort["events"])}}}',
        rf'\newcommand{{\HighptHeldoutEvents}}{{{thousands(cohort["events"] - cohort["sets"]["paper"]["events"])}}}',
        rf'\newcommand{{\HighptGroups}}{{{cohort["groups"]}}}',
        rf'\newcommand{{\HighptGroupsDof}}{{{cohort["groups"] - 1}}}',
        rf'\newcommand{{\HighptPtMin}}{{{low_edge(results):.1f}}}',
        rf'\newcommand{{\HighptTargets}}{{{thousands(targets.pop())}}}',
    ]
    for label, stem in MODELS.items():
        r = hr.rates(results, label)
        lines += [
            rf'\newcommand{{\Highpt{stem}TechTight}}{{{r["technical_tight"]:.2f}}}',
            rf'\newcommand{{\Highpt{stem}HighPt}}{{{r["tight_8_100"]:.2f}}}',
            rf'\newcommand{{\Highpt{stem}VLFake}}{{{r["vl_fake"]:.2f}}}',
        ]
    for stem, (new, base) in PAIRS.items():
        lines += pair_lines(stem, hr.paired_unrounded(results, base, new))
    paper = hr.subset(results, 'paper/')
    for stem, (new, base) in PAPER_PAIRS.items():
        lines += pair_lines(stem, hr.paired_unrounded(paper, base, new))
    below, above = check_statements(results)
    lines += [
        rf'\newcommand{{\HighptClusterBinSplit}}{{{CLUSTER_SPLIT_GEV:.1f}}}',
        rf'\newcommand{{\HighptClusterBinBelowMin}}{{{min(r["mean"] for r in below):.1f}}}',
        rf'\newcommand{{\HighptClusterBinBelowMax}}{{{max(r["mean"] for r in below):.1f}}}',
        rf'\newcommand{{\HighptClusterBinAboveMin}}{{{min(r["mean"] for r in above):.1f}}}',
        rf'\newcommand{{\HighptClusterBinAboveMax}}{{{max(r["mean"] for r in above):.1f}}}',
    ]
    return '\n'.join(lines) + '\n'


def table(results):
    lines = [
        '% Generated by highpt_macros.py from paper/results/highpt (9,883 PU200 events: 1,000 diagnostic',
        '% and 8,883 held-out test events); do not edit.',
        r'\begin{tabular}{lllrrr}',
        r'\toprule',
        r'& & & \multicolumn{2}{c}{Tight efficiency} & Fake rate \\',
        r'\cmidrule(lr){4-5}\cmidrule(lr){6-6}',
        rf'Model & Training [updates] & Needs & All \pT & {low_edge(results):.1f} to 100~GeV & Loose DM \\',
    ]
    for group in TABLE:
        lines.append(r'\midrule')
        for label, name, training, needs in group:
            r = hr.rates(results, label)
            values = [f'{r[k]:.2f}' for k in ('technical_tight', 'tight_8_100', 'vl_fake')]
            lines.append(' & '.join([name, training, needs, *values]) + r' \\')
    lines += [r'\bottomrule', r'\end{tabular}']
    return '\n'.join(lines) + '\n'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results', type=Path, default=hr.RESULTS)
    parser.add_argument('--registry', type=Path, default=PAPER_ROOT.parents[0] / 'models/manifest.json')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    results = hr.load(args.results)
    registered = check_registry(results, json.loads(args.registry.read_text()))
    for sub in ('macros', 'tables'):
        (args.out / sub).mkdir(parents=True, exist_ok=True)
    (args.out / 'macros/highpt.tex').write_text(macros(results, registered))
    (args.out / 'tables/highpt.tex').write_text(table(results))


if __name__ == '__main__':
    main()
