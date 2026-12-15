"""PU200 filter-swap macros (macros/pu200_final.tex) and the tab:filter_swap tabular (filter_swap.tex).

Reads paper/results/filter-swap: shared-hit ACTS counts on the 9,881 PU200 test events (the 9,998 test
events without the 117 development events), the cluster-feature group statistics and the sampled update times of the two EdgeGeo
fine-tunes. Registered checkpoints are checked against models/manifest.json (sha256, schedule and branch point).
"""

import argparse
import csv
import json
import statistics
from pathlib import Path

from figscripts.utils.main_table import main_rates
from figscripts.utils.model_names import GRAPH_MF, ROPE_MF, VANILLA_MF, WINDOW_2048, WINDOW_4096

PAPER_ROOT = Path(__file__).resolve().parents[2]
RESULTS = PAPER_ROOT / 'results/filter-swap'
BRANCH_STEP, DECAY_START, FINAL_STEP = 63000, 78000, 84000
TIMING_EVERY = 50  # metrics.jsonl samples step_seconds every 50 updates
# macro stem -> result tag
ROWS = {
    'SwapVanillaPublished': 'A_va_w2048_published',
    'SwapVanillaFilterTwoK': 'E_va_w2048_filter2048',
    'SwapVanillaFlex': 'C_va_w2048_flexfilter',
    'SwapVanillaEdge': 'B_va_w2048_edgefilter',
    'SwapVanillaNone': 'VA_nofilter_84k',
    'SwapWideVanillaPublished': 'VA_w4096_pub_84k',
    'SwapWideVanillaEdge': 'VA_w4096_edge_84k',
    'SwapFlexFlex': 'FG_ext84k',
    'SwapFlexNone': 'FG_nofilter_84k',
    'SwapFlexEdge': 'F_fg_edgefilter',
    'SwapEdgeEdge': 'EG_ext84k',
    'SwapEdgeNone': 'EG_nofilter_84k',
    'ClusterFlex': 'FG_cf_84k',
    'ClusterFlexShuffled': 'FG_cf_84k_shuffle',
    'ClusterFlexAdapterOff': 'FG_cf_84k_zerofeat',
}
KEYS = {
    'TechTight': 'technical/tight/efficiency',
    'TechVL': 'technical/vl/efficiency',
    'PhysTight': 'physics/tight/efficiency',
    'TightFake': 'technical/tight/fake_rate',
    'VLFake': 'technical/vl/fake_rate',
    'TechTightPtGeTen': 'technical/tight/efficiency_pt_gt10',
}
# TechTightPtGeTen: truth pT >= 10 GeV with no upper limit, the second threshold of Sec. 4. It is not the high pT of
# the paper (8.1 to 100 GeV), and the text writes it as "pT >= 10 GeV".
# tab:filter_swap: groups of (tracker, hit filter, tag); a hit filter is named after the model it was trained with.
# "VanillaMF, window 2048" is the VanillaMF filter retrained with a 2,048-hit window (published: 1,024), App. E.2.
TABLE = [
    [
        (WINDOW_2048, VANILLA_MF, 'A_va_w2048_published'),
        (WINDOW_2048, f'{VANILLA_MF}, window 2048', 'E_va_w2048_filter2048'),
        (WINDOW_2048, ROPE_MF, 'C_va_w2048_flexfilter'),
        (WINDOW_2048, GRAPH_MF, 'B_va_w2048_edgefilter'),
    ],
    [(WINDOW_4096, VANILLA_MF, 'VA_w4096_pub_84k'), (WINDOW_4096, GRAPH_MF, 'VA_w4096_edge_84k')],
    [(ROPE_MF, ROPE_MF, 'FG_ext84k'), (ROPE_MF, GRAPH_MF, 'F_fg_edgefilter'), (ROPE_MF, 'none', 'FG_nofilter_84k')],
    [(GRAPH_MF, GRAPH_MF, 'EG_ext84k')],
]
# rows that are the models of the main comparison with their own hit filter print the main-table values
# (figscripts.utils.main_table): technical tight and loose efficiency and the loose fake rate
MAIN = {'A_va_w2048_published': 'MaskFormer', 'FG_ext84k': 'FlexGeo', 'EG_ext84k': 'EdgeGeo'}
# Gain of a track-finder behind the GraphMF filter over the same track-finder behind its own filter: technical tight
# efficiency, difference of the two printed values, in percentage points (Sec. 7.1)
GAINS = {
    'SwapFlexEdgeGain': ('F_fg_edgefilter', 'FG_ext84k'),
    'SwapVanillaEdgeGain': ('B_va_w2048_edgefilter', 'A_va_w2048_published'),
}
# tab:filter_swap: (key, higher is better); the best printed value of each column is bold within a group of rows
TABLE_COLUMNS = [
    ('technical/tight/efficiency', True),
    ('technical/vl/efficiency', True),
    ('technical/vl/fake_rate', False),
]
MAIN_KEYS = {
    'technical/tight/efficiency': 'tight',
    'technical/vl/efficiency': 'loose',
    'technical/vl/fake_rate': 'fake',
}


def cell(row_tag, key, rows, main):
    if row_tag in MAIN and key in MAIN_KEYS:
        return main[MAIN[row_tag]][MAIN_KEYS[key]]
    return percent(rows[row_tag]['counts'][key])


COHORT_NOTE = 'the 9,881 PU200 test events (the 9,998 test events without the 117 development events)'


def percent(pair):
    accepted, total = pair
    return 100 * accepted / total


def fmt(x, digits=2):
    return f'{x:.{digits}f}'


def thousands(value):
    return f'{value:,}'.replace(',', '{,}')


def load(results=RESULTS):
    swap = json.loads((results / 'filter-swap.json').read_text())
    controls = json.loads((results / 'cluster-controls.json').read_text())
    steps, times = {}, {}
    with open(results / 'update-times.csv', newline='') as stream:
        for row in csv.DictReader(stream):
            steps.setdefault(row['pipeline'], []).append(int(row['step']))
            times.setdefault(row['pipeline'], []).append(float(row['step_seconds']))
    expected = list(range(BRANCH_STEP + TIMING_EVERY, FINAL_STEP + 1, TIMING_EVERY))
    for pipeline in ('filtered', 'unfiltered'):
        if steps.get(pipeline) != expected:
            raise ValueError(
                f'{pipeline} update times: expected one sample every {TIMING_EVERY} updates '
                f'from {BRANCH_STEP + TIMING_EVERY} to {FINAL_STEP}'
            )
    return swap, controls, times


def check_registry(swap, registry):
    artifacts = registry['artifacts']
    for tag, row in swap['rows'].items():
        if row['checkpoint_step'] != FINAL_STEP:
            raise ValueError(f'{tag}: checkpoint step {row["checkpoint_step"]}, expected {FINAL_STEP}')
        if not row['checkpoint_artifact']:
            continue
        record = artifacts[row['checkpoint_artifact']]
        if record['sha256'] != row['checkpoint_sha256']:
            raise ValueError(f'{tag}: checkpoint sha256 differs from {row["checkpoint_artifact"]}')
        training = record['training']
        if (
            f'linear decay to 0 from {DECAY_START} to {FINAL_STEP}' not in training['schedule']
            or f'step-0{BRANCH_STEP // 1000}000' not in training['lineage']
        ):
            raise ValueError(f'{tag}: registry schedule or branch point differs')


def macros(swap, controls, times, main=None):
    main = main_rates() if main is None else main
    rows = swap['rows']
    if swap['cohort']['events'] != 9881:
        raise ValueError('filter-swap results are expected on the 9,881-event test cohort')
    lines = [
        '% Generated by paper/figscripts/figures/pu200_swap_macros.py from',
        '% paper/results/filter-swap (shared hits, object 0.2, mask 0.5) on',
        f'% {COHORT_NOTE}; do not edit.',
        rf'\newcommand{{\PUTwoHundredBranchStep}}{{{thousands(BRANCH_STEP)}}}',
        rf'\newcommand{{\PUTwoHundredFinalStep}}{{{thousands(FINAL_STEP)}}}',
        rf'\newcommand{{\PUTwoHundredDecayUpdates}}{{{thousands(FINAL_STEP - DECAY_START)}}}',
    ]
    # hits per PU200 test event without a hit filter (the tracker input of the no-filter rows), rounded to 1,000
    nofilter = {rows[t]['kept_hits_per_event'] for t in ('VA_nofilter_84k', 'FG_nofilter_84k', 'EG_nofilter_84k')}
    if len(nofilter) != 1:
        raise ValueError('the no-filter rows read different hit inputs')
    lines.append(rf'\newcommand{{\PUTwoHundredHitsPerEvent}}{{{thousands(1000 * round(nofilter.pop() / 1000))}}}')
    for stem, tag in ROWS.items():
        if rows[tag]['assignment'] != 'shared':
            raise ValueError(f'{tag}: expected the shared-hit result')
        for suffix, key in KEYS.items():
            v = cell(tag, key, rows, main)
            lines.append(rf'\newcommand{{\{stem}{suffix}}}{{{fmt(v, 1 if suffix == "TechTightPtGeTen" else 2)}}}')
    for name, (swapped, own) in GAINS.items():
        a, b = (float(fmt(cell(t, 'technical/tight/efficiency', rows, main))) for t in (swapped, own))
        if a <= b:
            raise ValueError(f'{name}: {swapped} is not above {own}')
        lines.append(rf'\newcommand{{\{name}}}{{{fmt(a - b, 1)}}}')
    # EdgeGeo update time, median of the sampled updates (every 50th) of each fine-tune from 63,000 to 84,000.
    unfiltered, filtered = statistics.median(times['unfiltered']), statistics.median(times['filtered'])
    lines += [
        '% EdgeGeo update time on four A100 GPUs: median of the sampled updates (every 50th) from '
        f'{thousands(BRANCH_STEP)} to {thousands(FINAL_STEP)}.',
        rf'\newcommand{{\EdgeNoFilterUpdateSeconds}}{{{fmt(unfiltered)}}}',
        rf'\newcommand{{\EdgeFilterUpdateSeconds}}{{{fmt(filtered)}}}',
        rf'\newcommand{{\EdgeNoFilterUpdateRatio}}{{{unfiltered / filtered:.1f}}}',
    ]
    shared, exclusive = rows['EG_ext84k']['counts'], rows['EG_ext84k_exclusive']['counts']
    if rows['EG_ext84k_exclusive']['checkpoint_sha256'] != rows['EG_ext84k']['checkpoint_sha256']:
        raise ValueError('EdgeGeo exclusive and shared results come from different checkpoints')
    if (
        rows['EG_ext84k_exclusive']['assignment'] != 'exclusive'
        or rows['EG_ext84k_exclusive']['predictions'] == rows['EG_ext84k']['predictions']
        or shared == exclusive
    ):
        raise ValueError('EdgeGeo exclusive row must score the exclusive predictions, not the shared ones')
    for name, key in (
        ('EdgeSharedMinusExclusiveTechTight', 'technical/tight/efficiency'),
        ('EdgeSharedMinusExclusiveTightFake', 'technical/tight/fake_rate'),
        ('EdgeSharedMinusExclusiveVLFake', 'technical/vl/fake_rate'),
    ):
        lines.append(rf'\newcommand{{\{name}}}{{{fmt(percent(shared[key]) - percent(exclusive[key]))}}}')
    labels = controls['labels']
    for pair, name in (('FG_cf_84k - FG_ext84k', 'ClusterGain'), ('FG_cf_84k_shuffle - FG_ext84k', 'ShuffleGain')):
        stats = controls['diffs'][pair]['technical_tight_eff']
        a, b = (labels[t]['technical_tight_eff'] for t in pair.split(' - '))
        from_counts = 100 * (a['accepted'] / a['total'] - b['accepted'] / b['total'])
        if abs(from_counts - stats['diff']) > 0.001:
            raise ValueError(f'{pair}: stored difference disagrees with the counts')
        groups = [x - y for x, y in zip(a['groups'], b['groups'], strict=True)]
        if abs(min(groups) - stats['group_min']) > 0.002 or abs(max(groups) - stats['group_max']) > 0.002:
            raise ValueError(f'{pair}: stored group range disagrees with the groups')
        low, high = stats['ci95_groups']
        for suffix, value in (
            ('', stats['diff']),
            ('Low', low),
            ('High', high),
            ('GroupMin', stats['group_min']),
            ('GroupMax', stats['group_max']),
        ):
            lines.append(rf'\newcommand{{\{name}{suffix}}}{{{fmt(value, 1)}}}')
    return '\n'.join(lines) + '\n'


def table(swap, main=None):
    main = main_rates() if main is None else main
    rows = swap['rows']
    lines = [
        f'% Generated by pu200_swap_macros.py from paper/results/filter-swap on {COHORT_NOTE}.',
        r'\begin{tabular}{lllrrr}',
        r'\toprule',
        r'Track-finder & Hit filter & Kept hits & \multicolumn{2}{c}{Technical efficiency [\%]} & Fake rate [\%] \\',
        r' & & per event & Tight DM & Loose DM & Loose DM \\',
    ]
    for group in TABLE:
        lines.append(r'\midrule')
        printed = [[fmt(cell(tag, key, rows, main)) for key, _ in TABLE_COLUMNS] for _, _, tag in group]
        best = [
            (max if higher else min)((r[i] for r in printed), key=float) for i, (_, higher) in enumerate(TABLE_COLUMNS)
        ]
        for (tracker, hit_filter, tag), values in zip(group, printed, strict=True):
            kept = f'{int(rows[tag]["kept_hits_per_event"] / 1000 + 0.5)}k'
            if len(group) > 1:  # a group of one row has no bold
                values = [rf'\textbf{{{v}}}' if v == top else v for v, top in zip(values, best, strict=True)]
            lines.append(' & '.join([tracker, hit_filter, kept, *values]) + r' \\')
    lines += [r'\bottomrule', r'\end{tabular}']
    return '\n'.join(lines) + '\n'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results', type=Path, default=RESULTS)
    parser.add_argument('--registry', type=Path, default=PAPER_ROOT.parents[0] / 'models/manifest.json')
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    swap, controls, times = load(args.results)
    check_registry(swap, json.loads(args.registry.read_text()))
    (args.output_dir / 'macros').mkdir(parents=True, exist_ok=True)
    (args.output_dir / 'macros/pu200_final.tex').write_text(macros(swap, controls, times))
    (args.output_dir / 'filter_swap.tex').write_text(table(swap))


if __name__ == '__main__':
    main()
