"""Macros for the PU0 ablation and emulation numbers of Sec. 5, the ablation appendix, the high-pT appendix and the
conclusion (macros/pu0_ablation.tex), and the wave-1 table (tables/ablation_wave1.tex).

Every value is read from the regenerated readout statistics (figscripts.utils.pu0_results: test1000 and dev1000 of
the ablation, test1000 and dev1000 of the emulations) or from the design inputs in results/pu0-ablation/design/.
Differences are written as magnitudes in the paper ("3.5 points higher", "34.7 points lower"), so each macro stores
the magnitude and the generator checks the sign that the sentence requires. Counts written as words in the paper are
written as words.
Run: python paper/plot.py pu0_macros [--out DIR]
"""

import argparse
import json
import math
from pathlib import Path

from figscripts.utils.paper_paths import PAPER
from figscripts.utils.pu0_results import (
    AHR_ROW,
    NOT_SHOWN,
    REF_ROW,
    ablation_results,
    configuration_counts,
    emulation_results,
)
from figscripts.utils.pu0_stats import RESULTS

WORDS = {1: 'one', 2: 'two', 3: 'three', 4: 'four', 5: 'five', 6: 'six', 7: 'seven', 8: 'eight', 9: 'nine', 10: 'ten'}
# single-change arms on the EdgeGeo default: registered study-scope hypotheses, without the bundles (B), the contrasts
# (C, L) and the wave-3 families (G, GC, FT)
SINGLE_CHANGE_FAMILIES = {'F0', 'F1', 'F2', 'F3', 'F3T', 'F4', 'F5', 'F6', 'F7E', 'F8'}
NON_PUBLIC = {'feat_size', 'feat_d1nc', 'composite'}  # cluster-shape inputs, not in the public release
# points of fig/pu0_money.pdf: the arms (pu0_money.ARMS) and the emulation row of each emulation point (pu0_money.EMU)
MONEY_ARMS = (
    'no_edge_features',
    'no_mask_attention',
    'no_hit_update',
    'feat_size',
    'feat_d1nc',
    'pt_weight',
    'no_dice',
    'no_matched_focal',
    'final_only',
    'ce_loss_only',
    'ignore_nontarget',
    'shared_cost',
    'sinkhorn',
    'sinkhorn_ts',
    'denoise',
    'dec4',
    'own_decoding',
    'softmax_full',
    'infonce',
    'hinge',
    'oc_aux',
    'influencer_aux',
    'dyn_knn',
    'lr_half',
    'no_graph',
    'knn_only',
    'head_windows',
    'denoise_fg',
    'hinge_fg',
    'shared_cost_fg',
    'knn_fg',
    'norope_fg',
)
MONEY_EMU_ROWS = (
    'edge',
    'oc_o2',
    'hv2_common',
    'egt_common',
    'va2411',
    'v62606_tuned_common',
    'ocaux',
    'tok',
    AHR_ROW,
    REF_ROW,
)
WAVE1 = (
    'no_hit_update',
    'feat_size',
    'feat_d1nc',
    'no_dice',
    'no_matched_focal',
    'final_only',
    'ce_loss_only',
    'denoise',
    'composite',
)


def tex_number(x, nd):
    s = f'{x:,.{nd}f}'
    return s.replace(',', '{,}')


def signed(x, nd):
    return f'{x:+.{nd}f}'


def magnitude(x, nd, sign):
    """|x| formatted, after checking that x has the required sign (+1 gain/above, -1 loss/below)."""
    assert math.isfinite(x) and x != 0 and (x > 0) == (sign > 0), (x, sign)
    return f'{abs(x):.{nd}f}'


def word(n):
    return WORDS[n]


def count(n):
    """A count as the paper writes it: words up to ten, digits above."""
    return WORDS[n] if n in WORDS else str(n)


# configuration counts of lego.tex, introduction.tex and conclusion.tex, from the registry (configurations.json):
# macro name -> kind ('total' = every configuration)
COUNT_MACROS = {
    'AblConfigurations': 'total',
    'AblVariations': 'variation',
    'AblComposites': 'composite',
    'AblEmulations': 'emulation',
    'AblPublishedModels': 'published',
}


def count_macros(registered_only=False):
    c = configuration_counts(registered_only)
    return {name: count(c[kind]) for name, kind in COUNT_MACROS.items()}


def collect():
    res = ablation_results()
    TE, DE = res['splits']['test1000'], res['splits']['eval1000']
    emu = {s: emulation_results(s) for s in ('test1000', 'eval1000')}
    ET, ED = emu['test1000'], emu['eval1000']
    seed_sd = json.loads((RESULTS / 'design/seed_sd.json').read_text())['models']

    def D(k, split=TE, metric='tight'):
        return split['hypotheses'][k]['endpoints'][metric]['D']

    def E(k, metric='tight'):
        return ET['paired'][k][metric]

    m = {}
    # ---- configuration counts (lego.tex, introduction.tex, conclusion.tex): the registry is the single source
    m.update(count_macros())
    # ---- protocol and design (appendix_ablation Protocol, lego.tex 5.2): the registered conditions
    registered = {k: c for k, c in TE['conditions'].items() if k not in TE['added']}
    nseeds = [len(c['seeds']) for c in registered.values()]
    m['AblSeedsMin'], m['AblSeedsMax'] = word(min(nseeds)), word(max(nseeds))
    m['AblFirstSeed'] = str(min(s for c in registered.values() for s in c['seeds']))
    m['AblTestEvents'] = tex_number(TE['events'], 0)
    m['AblDevEvents'] = tex_number(DE['events'], 0)
    m['AblSeedSdEdgeGeo'] = f"{seed_sd['eg']['sd']:.2f}"
    m['AblSeedSdFlexGeo'] = f"{seed_sd['fg']['sd']:.2f}"
    m['AblSeedSdMax'] = f"{max(seed_sd['eg']['sd'], seed_sd['fg']['sd']):.1f}"
    m['AblSeedSdSeeds'] = word(seed_sd['eg']['n'])
    # ---- significant single-change gains on EdgeGeo (lego.tex 5.2)
    gains = [
        k
        for k, h in TE['hypotheses'].items()
        if h['family'] in SINGLE_CHANGE_FAMILIES and h['reference'] == 'default' and h['decision'] == 'gain'
    ]
    m['AblSignificantSingleGains'] = word(len(gains))
    m['AblSignificantSingleGainsPublic'] = word(len([k for k in gains if k not in NON_PUBLIC]))
    # ---- arm differences on the test events, magnitudes (lego.tex 5.2, appendix_ablation, conclusion)
    gain1 = {
        'DynKnn': 'dyn_knn',
        'Denoise': 'denoise',
        'Hinge': 'hinge',
        'SinkhornScaled': 'sinkhorn_ts',
        'ClusterSize': 'feat_size',
        'HeadWindows': 'head_windows',
        'DenoiseFlex': 'denoise_fg',
        'HingeFlex': 'hinge_fg',
    }
    for name, k in gain1.items():
        m[f'Abl{name}Gain'] = magnitude(D(k), 1, +1)
    m['AblClusterSizeGainPrecise'] = magnitude(D('feat_size'), 2, +1)
    # high pT (Sec. 4): truth pT from 8.1 to 100 GeV, the tight_highpt endpoint (pu0_stats.HIGH_PT_RANGE)
    high = TE['hypotheses']['feat_size']['endpoints']['tight_highpt']
    assert high['ci95'][0] < 0 < high['ci95'][1]  # "with an interval that includes zero"
    m['AblClusterSizeGainHighPt'] = magnitude(high['D'], 1, +1)
    loss1 = {
        'NoEdgeFeatures': 'no_edge_features',
        'NoMaskAttention': 'no_mask_attention',
        'IgnoreNontarget': 'ignore_nontarget',
        'CeLossOnly': 'ce_loss_only',
        'NoDice': 'no_dice',
        'DecFour': 'dec4',
        'NoGraph': 'no_graph',
        'KnnOnly': 'knn_only',
    }
    for name, k in loss1.items():
        m[f'Abl{name}Loss'] = magnitude(D(k), 1, -1)
    m['AblKnnOnlyBelowDynKnn'] = magnitude(D('knn_only - dyn_knn'), 1, -1)
    for k in ('knn_fg', 'shared_cost_fg', 'infonce', 'oc_aux', 'influencer_aux', 'shared_cost'):
        assert TE['hypotheses'][k]['holm_family_p'] >= 0.05, k  # "no significant difference"
    m['AblHingeHolmP'] = f"{TE['hypotheses']['hinge']['holm_family_p']:.3f}"
    rep = TE['descriptive']['default_repeat - default']['endpoints']['tight']
    m['AblRepeatDiff'] = signed(rep['D'], 2)
    m['AblRepeatLow'], m['AblRepeatHigh'] = signed(rep['ci95'][0], 2), signed(rep['ci95'][1], 2)
    signs = [k for k, h in TE['hypotheses'].items() if 'D' in h['endpoints']['tight'] and (D(k) > 0) != (D(k, DE) > 0)]
    assert not signs, signs  # "the same sign as on the development events"
    m['AblEdgeGeoLooseEfficiency'] = f"{TE['conditions']['default']['dm']['mean']:.1f}"
    m['AblFlexGeoBelowEdgeGeo'] = word(round(-TE['vs_eg_default']['default_flex']['endpoints']['tight']['D']))
    sink = TE['conditions']['sinkhorn']
    assert not sink['successes']
    m['AblSinkhornCollapsedSeeds'] = word(len(sink['seeds']))

    # lego.tex 5.1: the one sentence on collapses and failures (the tables and Fig. 6 give no collapse counts)
    def states(arm):
        seeds = TE['conditions'][arm]['per_seed'].values()
        return sum(x['state'] == 'collapsed' for x in seeds)

    for name, k in (('FinalOnly', 'final_only'), ('Sinkhorn', 'sinkhorn'), ('NoMatchedFocal', 'no_matched_focal')):
        col, n = states(TE['hypotheses'][k]['arm']), TE['hypotheses'][k]['planned_pairs']  # of the planned seeds
        m[f'Abl{name}SeedsTest'] = word(n)
        if name == 'NoMatchedFocal':  # fails without collapsing
            m[f'Abl{name}FailedTest'] = word(TE['hypotheses'][k]['endpoint_F']['arm_failures'] - col)
        else:  # collapses
            m[f'Abl{name}CollapsedTest'] = word(col)
    # ---- no-RoPE variation of RopeMF (DEVIATIONS 43, six seeds), test events: signed difference and 95% interval
    nr = TE['added']['norope_fg']
    t = nr['endpoints']['tight']
    m['AblNoRopeSeeds'] = word(nr['n_prime'])
    m['AblNoRopeLoss'] = magnitude(t['D'], 1, -1)
    m['AblNoRopeDiff'] = signed(t['D'], 2)
    m['AblNoRopeLow'], m['AblNoRopeHigh'] = signed(t['ci95'][0], 2), signed(t['ci95'][1], 2)
    m['AblNoRopeTight'] = f"{TE['conditions']['norope_fg']['tight']['mean']:.1f}"
    m['AblNoRopeHighPtLoss'] = magnitude(nr['endpoints']['tight_highpt']['D'], 1, -1)
    m['AblNoRopeFakeIncrease'] = magnitude(nr['endpoints']['fake_vl']['D'], 1, +1)
    # where the lost tight matches go (results/pu0-ablation/norope_loss_split.json, norope/loss_split.py): of the
    # targets RopeMF matches tightly and no RoPE does not, the share still matched very-loose, and the split of the
    # lost targets by the failed tight requirement (completeness, purity, both); seed means, inclusive and high pT
    split = json.loads((RESULTS / 'norope_loss_split.json').read_text())
    assert split['seeds'] == nr['seeds_present'] == list(range(1001, 1007))
    for sel, tag in (('inclusive', ''), ('highpt', 'HighPt')):
        sh = split['selections'][sel]['seed_mean_shares_of_lost_pct']
        assert sh['other'] == 0 and abs(sh['completeness_only'] + sh['purity_only'] + sh['both'] - 100) < 1e-9
        m[f'AblNoRope{tag}LooseKeptShare'] = f"{sh['lost_vl_kept']:.0f}"
        m[f'AblNoRope{tag}LostCompletenessShare'] = f"{sh['completeness_only']:.0f}"
        m[f'AblNoRope{tag}LostPurityShare'] = f"{sh['purity_only']:.0f}"
        m[f'AblNoRope{tag}LostBothShare'] = f"{sh['both']:.0f}"
    # ---- fig:ablation_pareto caption: successful seeds of the plotted points
    from figscripts.figures.pu0_money import load_points  # the points drawn in fig/pu0_money.pdf

    drawn = load_points()
    arm_ok = [p.n for p in drawn if p.kind == 'arm']
    assert sorted(p.key for p in drawn if p.kind == 'arm') == sorted(k for k in MONEY_ARMS if k not in NOT_SHOWN)
    m['AblMoneyArmSeedsMin'], m['AblMoneyArmSeedsMax'] = word(min(arm_ok)), word(max(arm_ok))
    emu_ok = [p.n for p in drawn if p.kind == 'emu']
    assert sorted(emu_ok) == sorted(ET['rows'][k]['tight']['n'] for k in MONEY_EMU_ROWS)
    m['AblMoneyEmuSeedsMin'], m['AblMoneyEmuSeedsMax'] = word(min(emu_ok)), word(max(emu_ok))
    # ---- wave 1 (appendix_ablation): interim numbers = the final readout on the development events
    m['AblWaveOneRuns'] = str(
        sum(len(DE['conditions'][a]['seeds']) for a in ('default', 'default_repeat', 'default_flex') + WAVE1)
    )
    m['AblCompositeOverClusterDev'] = signed(D('composite - feat_d1nc', DE), 2)
    m['AblCompositeOverDenoiseDev'] = signed(D('composite - denoise', DE), 2)
    nmf = DE['hypotheses']['no_matched_focal']
    m['AblNoMatchedFocalFailed'] = word(nmf['endpoint_F']['arm_failures'])
    m['AblNoMatchedFocalInclusiveDev'] = signed(nmf['inclusive_tight_descriptive']['D'], 1)
    fo = DE['conditions']['final_only']['per_seed'].values()
    m['AblFinalOnlyCollapsedDev'] = word(sum(s['state'] == 'collapsed' for s in fo))
    # ---- emulations (lego.tex 5.2, appendix_ablation, conclusion)
    edge = E('edge - eg_default')
    assert edge['ci95'][0] > 0
    rows = [
        k
        for k in (
            'edge',
            'oc',
            'oc_o2',
            'ocaux',
            'hv2',
            'egt',
            'va2411',
            'v62606',
            'v62606_tuned',
            'tok',
            AHR_ROW,
            REF_ROW,
        )
    ]
    above = [f'{k} - eg_default' for k in rows if ET['paired'][f'{k} - eg_default']['tight']['ci95'][0] > 0]
    assert above == ['edge - eg_default'], above  # "the only emulation ... above ... excludes zero"
    # appendix: "edge classification and the two HEPTv2-inspired models have a higher tight efficiency than the
    # GraphMF default"; of these, only the gain of edge classification has an interval that excludes zero
    higher = [k for k in [*rows, 'lsh'] if E(f'{k} - eg_default')['D'] > 0]
    assert higher == ['edge', 'hv2', 'lsh'], higher
    assert E('lsh - eg_default')['ci95'][0] < 0
    m['EmuEdgeGain'] = magnitude(edge['D'], 2, +1)
    m['EmuEdgeGainShort'] = magnitude(edge['D'], 1, +1)
    # lego.tex 5.2 lists both emulations above the GraphMF default with their paired 95% intervals
    m['EmuEdgeGainLo'] = signed(edge['ci95'][0], 2)
    m['EmuEdgeGainHi'] = signed(edge['ci95'][1], 2)
    hg = E('hv2 - eg_default')
    assert hg['D'] > 0 and hg['ci95'][0] < 0 < hg['ci95'][1]
    m['EmuHeptGraphDiff'] = signed(hg['D'], 2)
    m['EmuHeptGraphLo'] = signed(hg['ci95'][0], 2)
    m['EmuHeptGraphHi'] = signed(hg['ci95'][1], 2)
    # PU0 test tight efficiency of the three MaskFormer models of lego.tex 5.1 and of the HEPTv2-inspired emulation
    # (rows of tables/litemu_final.tex)
    for name, k in (
        ('GraphMF', 'eg_default'),
        ('RopeMF', 'fg_default'),
        ('VanillaMF', 'va2411'),
        ('HeptInspired', 'hv2'),
    ):
        m[f'PuZero{name}TightEfficiency'] = f"{ET['rows'][k]['tight']['mean']:.2f}"
    m['EmuEdgeFakeRatio'] = f"{ET['rows']['edge']['fake_vl']['mean'] / ET['rows']['eg_default']['fake_vl']['mean']:.1f}"
    m['EmuEdgeLooseLoss'] = magnitude(E('edge - eg_default', 'dm')['D'], 1, -1)
    m['EmuOcLoss'] = magnitude(E('oc_o2 - eg_default')['D'], 0, -1)
    m['EmuOcAuxLoss'] = magnitude(E('ocaux - eg_default')['D'], 0, -1)
    m['EmuOcTunedGain'] = magnitude(E('oc_o2 - oc')['D'], 2, +1)
    m['EmuTrackFormersBelowNoGraph'] = magnitude(E('tok - no_graph')['D'], 1, -1)
    m['EmuNoGraphLoss'] = magnitude(E('no_graph - eg_default')['D'], 1, -1)
    m['EmuHeptFlexGain'] = magnitude(E('hv2 - fg_default')['D'], 2, +1)
    # HEPTv2-inspired with LSH attention (emulations/ADDED.json, DEVIATIONS 26), paired with the box-attention row of
    # tab:litemu_final on seeds 1001-1005; the text claims no difference while the interval includes zero
    lsh = E('lsh - hv2')
    assert lsh['n'] == 5 and lsh['ci95'][0] < 0 < lsh['ci95'][1]
    m['EmuLshSeeds'] = word(lsh['n'])
    m['EmuLshTight'] = f"{ET['rows']['lsh']['tight']['mean']:.2f}"
    m['EmuHeptTight'] = f"{ET['rows']['hv2']['tight']['mean']:.2f}"
    m['EmuLshHeptDiff'] = signed(lsh['D'], 2)
    m['EmuLshHeptLo'] = signed(lsh['ci95'][0], 2)
    m['EmuLshHeptHi'] = signed(lsh['ci95'][1], 2)
    for k in ('hv2', 'egt'):
        ci = E(f'{k} - eg_default')['ci95']
        assert ci[0] < 0 < ci[1], k  # "within the uncertainty of the EdgeGeo default"
    m['EmuEgtSeeds'] = word(ET['rows']['egt']['tight']['n'])
    # appendix: every MaskFormer row (the tuned dynamic-query row uses a first-hit threshold of 0.1, not 0.3)
    mf = [E(f'{k} - eg_default')['D'] for k in ('va2411', 'v62606', 'v62606_tuned')]
    m['EmuMaskFormerLossMin'] = magnitude(max(mf), 0, -1)
    m['EmuMaskFormerLossMax'] = magnitude(min(mf), 0, -1)
    # conclusion ("with their published architectures and settings"): the two published configurations only
    pub = [E(f'{k} - eg_default')['D'] for k in ('va2411', 'v62606')]
    m['EmuPublishedMaskFormerLossMin'] = magnitude(max(pub), 0, -1)
    m['EmuPublishedMaskFormerLossMax'] = magnitude(min(pub), 0, -1)
    m['EmuDynQueryPublishedSeedsOk'] = word(ET['rows']['v62606']['tight']['n'])
    for k, name in (('v62606', 'Published'), ('v62606_tuned', 'Tuned')):
        r = ET['rows'][k]
        m[f'EmuDynQuery{name}Failed'] = word(len(r['seeds_failed']))
        m[f'EmuDynQuery{name}Seeds'] = word(len(r['seeds_failed']) + len(r['seeds_ok']))
        m[f'EmuDynQuery{name}Inclusive'] = signed(ET['paired'][f'{k} - eg_default']['tight_inclusive']['D'], 1)
    # trackers with the Refiner (emulations/ADDED.json): TrackFormers-inspired and
    # AlphaHits-inspired (rows of tab:litemu_final)
    m['EmuRefTight'] = f"{ET['rows'][REF_ROW]['tight']['mean']:.1f}"
    m['EmuAhrTight'] = f"{ET['rows'][AHR_ROW]['tight']['mean']:.1f}"
    keys = [k for k in ET['rows'] if not k.endswith('_common')]
    # an upper bound ("at most"): rounded up to two decimals
    diff = max(abs(ET['rows'][k]['tight']['mean'] - ED['rows'][k]['tight']['mean']) for k in keys)
    m['EmuTestDevMaxDiff'] = f'{math.ceil(diff * 100) / 100:.2f}'
    m['EmuOcAuxRuns'] = word(ET['rows']['ocaux']['tight']['n'])
    return m, TE, DE


def wave1_table(DE):
    """Rows of tab:ablation_wave1: dev1000 seed means and paired differences of the wave-1 conditions."""

    def fmt(x, nd):
        return f'${x:+.{nd}f}$'

    def row(name, a, diff=None, ci=True, cell=''):
        c = DE['conditions'][a]
        if diff is not None:
            nd = 1 if abs(diff['D']) >= 10 else 2
            cell = fmt(diff['D'], nd)
            if ci and 'ci95' in diff:
                cell += f" [{fmt(diff['ci95'][0], nd)}, {fmt(diff['ci95'][1], nd)}]"
        parts = [name, f"{len(c['seeds'])} ({len(c['failures'])})", f"{c['tight']['mean']:.2f}", cell]
        return ' & '.join(parts).rstrip() + ' \\\\'

    H, X = DE['hypotheses'], DE['descriptive']
    L = [
        r'\begin{tabular}{lcrr}',
        r'\toprule',
        r'Condition & Seeds (failed) & Tight efficiency [\%] & Difference to default [pp], 95\% interval \\',
        r'\midrule',
        row('default', 'default'),
        row('default, repeat', 'default_repeat', X['default_repeat - default']['endpoints']['tight'], ci=False),
        row('default, RopeMF', 'default_flex'),
        r'\midrule',
    ]
    order = sorted((a for a in WAVE1 if a != 'composite'), key=lambda a: -H[a]['endpoints']['tight']['D'])
    order.insert(3, 'composite')
    for a in order:
        name = a.replace('_', r'\_')
        if a == 'composite':
            L.append(row(name, a, X['composite - default']['endpoints']['tight'], ci=False))
        elif not H[a]['estimable']:
            L.append(row(name, a, cell='not estimable'))
        else:
            L.append(row(name, a, H[a]['endpoints']['tight']))
    L += [r'\bottomrule', r'\end{tabular}']
    return '\n'.join(L) + '\n'


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out', type=Path, default=PAPER, help='paper root (writes macros/ and tables/)')
    args = ap.parse_args()
    m, _, DE = collect()
    lines = [
        '% Generated by paper/figscripts/figures/pu0_macros.py from paper/results/pu0-ablation;',
        '% do not edit. Abl*: PU0 ablation arms; Emu*: emulations of published track finders.',
    ]
    lines += [rf'\newcommand{{\{k}}}{{{v}}}' for k, v in m.items()]
    (args.out / 'macros').mkdir(parents=True, exist_ok=True)
    (args.out / 'macros/pu0_ablation.tex').write_text('\n'.join(lines) + '\n')
    (args.out / 'tables').mkdir(parents=True, exist_ok=True)
    (args.out / 'tables/ablation_wave1.tex').write_text(wave1_table(DE))


if __name__ == '__main__':
    main()
