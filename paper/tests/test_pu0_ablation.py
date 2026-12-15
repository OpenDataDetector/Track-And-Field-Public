"""PU0 ablation and emulation readouts regenerate the paper's numbers from results/pu0-ablation/."""

import hashlib

import pytest

pytest.importorskip('scipy')
pytest.importorskip('polars')

from figscripts.figures import pu0_emulations, pu0_macros  # noqa: E402
from figscripts.utils import pu0_results  # noqa: E402
from figscripts.utils.pu0_results import AHR_ROW, REF_ROW  # noqa: E402
from figscripts.utils.pu0_stats import RESULTS  # noqa: E402

# AlphaHits-inspired tracker with the Refiner (AHR_ROW): the values of the run-root
# alphahits/results_rlion60_test1000.json (rows and paired, test1000)
AHR = dict(
    tight=72.45867041857194,
    fake_vl=0.6774685914592263,
    D=-19.133935201469498,
    ci95=[-21.638668498573587, -16.62920190436541],
    macro='72.5',
    table_row=r'AlphaHits-inspired, with Refiner & 72.46 & 0.68 & $-19.13$ [$-21.64$, $-16.63$] \\',
)


def test_checksums():
    for line in (RESULTS / 'SHA256SUMS').read_text().splitlines():
        digest, name = line.split(maxsplit=1)
        assert hashlib.sha256((RESULTS / name).read_bytes()).hexdigest() == digest, name


def test_readout_numbers(monkeypatch):
    def unexpected_bootstrap(*args):
        pytest.fail('Rendering should use the precomputed readouts')

    monkeypatch.setattr(pu0_results.an, 'Boot', unexpected_bootstrap)
    te = pu0_results.ablation_results()['splits']['test1000']
    assert te['events'] == 1000
    assert len(te['hypotheses']) == 37
    t = te['hypotheses']['dyn_knn']['endpoints']['tight']
    assert t['D'] == pytest.approx(3.4967, abs=1e-4)
    assert te['hypotheses']['hinge']['holm_family_p'] == pytest.approx(0.0187, abs=1e-4)
    emu = pu0_results.emulation_results('test1000')
    assert emu['paired']['edge - eg_default']['tight']['D'] == pytest.approx(0.837, abs=1e-3)


def test_macros_match_text():
    m, _, de = pu0_macros.collect()
    typed = {
        'AblDynKnnGain': '3.5',
        'AblDenoiseGain': '1.3',
        'AblHingeGain': '1.0',
        'AblSinkhornScaledGain': '0.6',
        'AblNoEdgeFeaturesLoss': '34.7',
        'AblNoMaskAttentionLoss': '12.6',
        'AblIgnoreNontargetLoss': '24.9',
        'AblCeLossOnlyLoss': '7.4',
        'AblDecFourLoss': '2.3',
        'AblNoGraphLoss': '19.0',
        'AblKnnOnlyLoss': '3.3',
        'AblHingeHolmP': '0.019',
        'AblRepeatDiff': '+0.17',
        'AblEdgeGeoLooseEfficiency': '99.1',
        'AblSignificantSingleGains': 'five',
        'AblSeedSdEdgeGeo': '0.49',
        'AblSeedSdFlexGeo': '0.32',
        'EmuEdgeGain': '0.84',
        'EmuEdgeLooseLoss': '0.9',
        'EmuHeptFlexGain': '2.95',
        'EmuMaskFormerLossMin': '17',
        'EmuMaskFormerLossMax': '26',
        'EmuRefTight': '77.1',
        'EmuAhrTight': AHR['macro'],
        'EmuDynQueryPublishedInclusive': '-47.5',
        'EmuDynQueryTunedInclusive': '-31.9',
        'EmuPublishedMaskFormerLossMin': '19',
        'EmuTestDevMaxDiff': '0.41',
        'AblMoneyEmuSeedsMin': 'three',
    }
    assert {k: m[k] for k in typed} == typed
    assert not [k for k in m if 'EncCla' in k] and 'EmuTrackFormersLoss' not in m
    table = pu0_macros.wave1_table(de)
    assert r'final\_only & 8 (2) & 22.75 & $-69.0$ [$-81.0$, $-57.0$] \\' in table
    assert r'no\_matched\_focal & 8 (4) & 78.30 & not estimable \\' in table


REF_TABLE_ROW = r'TrackFormers-inspired, with Refiner & 77.12 & 1.23 & $-14.47$ [$-16.07$, $-12.87$] \\'


def test_emulation_table_rows():
    rows = pu0_emulations.freeze()['rows']
    tex = pu0_emulations.table(pu0_results.emulation_results('test1000'), rows)
    assert r'Edge classification & 92.68 & 0.53 & $+0.84$ [$+0.33$, $+1.35$] \\' in tex
    assert AHR['table_row'] in tex
    lines = tex.splitlines()
    first = lines.index(next(x for x in lines if x.startswith('TrackFormers-inspired &')))
    # the last three rows of the block without the module-map graph: the tracker, with its Refiner, AlphaHits-inspired
    assert lines[first + 1] == REF_TABLE_ROW and lines[first + 2] == AHR['table_row']
    assert lines[first + 3] == r'\bottomrule'
    assert 'Development' not in tex and 'EncCla' not in tex and r'\begin{tabular}{lrrl}' in tex


def test_added_alphahits_rows():
    """The rows with the Refiner (emulations/ADDED.json) equal the run-root alphahits/results_rlion60_test1000.json
    (AHR_ROW) and alphahits/results_lion60_test1000.json (REF_ROW)."""
    emu = pu0_results.emulation_results('test1000')
    ahr, ref = emu['rows'][AHR_ROW], emu['rows'][REF_ROW]
    assert (AHR_ROW, REF_ROW) == ('ahr_rlion60', 'ref_lion60')
    assert ahr['tight']['mean'] == pytest.approx(AHR['tight'], abs=1e-9)
    assert ahr['fake_vl']['mean'] == pytest.approx(AHR['fake_vl'], abs=1e-9)
    assert ref['tight']['mean'] == pytest.approx(77.12353929729942, abs=1e-9)
    assert ref['fake_vl']['mean'] == pytest.approx(1.2288590538436648, abs=1e-9)
    q = emu['paired'][f'{REF_ROW} - eg_default']['tight']
    assert q['n'] == 3 and q['D'] == pytest.approx(-14.469066322742018, abs=1e-9)
    assert q['ci95'] == pytest.approx([-16.071636302276996, -12.86649634320704], abs=1e-9)
    p = emu['paired'][f'{AHR_ROW} - eg_default']['tight']
    assert p['n'] == 3 and p['D'] == pytest.approx(AHR['D'], abs=1e-9)
    assert p['ci95'] == pytest.approx(AHR['ci95'], abs=1e-9)
    assert list(emu['paired'])[-2:] == [f'{AHR_ROW} - eg_default', f'{REF_ROW} - eg_default']


def test_configuration_counts_match_registry():
    # the paper's breakdown before the added no-RoPE arm (DEVIATIONS 43), and with it
    assert pu0_results.configuration_counts(registered_only=True) == dict(
        total=36, variation=28, composite=1, emulation=5, published=2
    )
    assert pu0_results.configuration_counts() == dict(total=37, variation=29, composite=1, emulation=5, published=2)
    assert pu0_macros.count_macros() == {
        'AblConfigurations': '37',
        'AblVariations': '29',
        'AblComposites': 'one',
        'AblEmulations': 'five',
        'AblPublishedModels': 'two',
    }
    m, _, _ = pu0_macros.collect()
    assert {k: m[k] for k in pu0_macros.COUNT_MACROS} == pu0_macros.count_macros()


def test_registry_lists_every_configuration():
    from figscripts.figures import pu0_ablation_forest, pu0_money

    ids = pu0_results.configuration_ids
    te = pu0_results.ablation_results()['splits']['test1000']
    single = {k for k, h in te['hypotheses'].items() if h['reference'] in ('default', 'default_flex')}
    assert single >= pu0_results.NOT_SHOWN  # failed or collapsed seeds: not in the paper
    assert set(ids('variation', registered=True)) == single - pu0_results.NOT_SHOWN
    assert set(ids('variation', registered=False)) == set(te['added']) == {'norope_fg'}
    variations = set(ids('variation'))
    forest = pu0_ablation_forest.GRAPH_ARMS + pu0_ablation_forest.FREE_EG + pu0_ablation_forest.FREE_FG
    assert sorted(forest) == sorted(variations)
    shown = set(pu0_money.ARMS) - pu0_results.NOT_SHOWN
    assert shown == variations == set(pu0_macros.MONEY_ARMS) - pu0_results.NOT_SHOWN
    assert all(k in pu0_ablation_forest.LABEL for k in variations)
    assert ids('composite') == ['composite'] and 'composite - default' in te['descriptive']
    rows = pu0_results.emulation_results('test1000')['rows']
    for c in pu0_results.configurations():
        if c['kind'] in ('emulation', 'published'):
            assert c['emulation_rows'] and all(r in rows for r in c['emulation_rows']), c['id']


def test_norope_six_seed_readout():
    te = pu0_results.ablation_results()['splits']['test1000']
    assert len(te['hypotheses']) == 37  # the registered hypotheses and their Holm families
    nr = te['added']['norope_fg']
    assert (nr['reference'], nr['n_prime'], nr['min_pairs'], nr['scope']) == ('default_flex', 6, 5, 'added')
    assert nr['seeds_present'] == list(range(1001, 1007)) and nr['estimable']
    assert 'holm_family_p' not in nr  # not in a Holm family until decided
    t = nr['endpoints']['tight']
    assert t['D'] == pytest.approx(-24.350, abs=1e-3)
    assert t['ci95'] == pytest.approx([-25.908, -22.792], abs=1e-3)
    m, _, _ = pu0_macros.collect()
    assert (m['AblNoRopeSeeds'], m['AblNoRopeLooseKeptShare'], m['AblNoRopeHighPtLooseKeptShare']) == (
        'six',
        '93',
        '93',
    )
    assert not [k for k in m if 'AboveTen' in k]  # one high-pT range in the paper: 8.1 to 100 GeV


def test_high_pt_is_the_top_four_evaluator_bins():
    """tight_highpt and the standard pT bins: 8.11 to 100 GeV is the sum of the last four standard bins, the standard
    bins cover the targets from 1 to 100 GeV, and the macros quote the high-pT endpoints."""
    from figscripts.utils import pu0_stats as st

    edges = [1, 1.2328, 2.3101, 4.3288, 8.1113, 15.1991, 28.4804, 53.3670, 100]
    assert list(st.STD_PT_EDGES) == pytest.approx(edges, abs=1e-4)
    assert list(st.HIGH_PT_RANGE) == pytest.approx([st.STD_PT_EDGES[4], 100.0])
    name = 'ab_feat_size_eg_s1001'
    ep = st.load_endpoint(name, 'test1000')
    accepted, total = st.std_pt_counts(name, 'test1000')
    num, den = ep['metrics']['tight_highpt']
    assert (accepted[4:].sum(), total[4:].sum()) == (num.sum(), den.sum()) == (5017, 5591)
    assert total.sum() <= ep['metrics']['tight'][1].sum() < total.sum() + 100  # the rest is above 100 GeV
    te = pu0_results.ablation_results()['splits']['test1000']
    high = te['hypotheses']['feat_size']['endpoints']['tight_highpt']
    assert high['D'] == pytest.approx(1.169, abs=1e-3) and high['ci95'][0] < 0 < high['ci95'][1]
    m, _, _ = pu0_macros.collect()
    assert (m['AblClusterSizeGainHighPt'], m['AblNoRopeHighPtLoss']) == ('1.2', '33.2')


def test_differential_endpoints():
    """fig/pu0_differential.pdf: the seeds of the four MaskFormer models and efficiencies in range."""
    from figscripts.figures import pu0_differential as d

    counts = [len(d.endpoints(pattern)) for _, _, pattern in d.MODELS]
    assert counts == [6, 8, 6, 3]
    e = d.efficiencies(d.endpoints(d.MODELS[1][2]), ['tight_eta_0.0-0.5'])
    assert ((e > 50) & (e < 100)).all()
    e = d.pt_efficiencies(d.endpoints(d.MODELS[1][2]))
    assert e.shape == (8, 8) and ((e > 50) & (e < 100)).all()


def test_ablation_table_has_no_note_column():
    from figscripts.figures import pu0_ablation_forest

    tex = pu0_ablation_forest.table(pu0_results.ablation_results()['splits']['test1000'])
    assert 'Note' not in tex and 'Holm family' not in tex and r'\begin{tabular}{@{}lrrrr@{}}' in tex
    row = next(line for line in tex.splitlines() if line.startswith('no RoPE'))
    assert row.endswith(r'& $+2.233$ & N/A \\') and tex.count('N/A') == 1
    assert all(line.count('&') == 4 for line in tex.splitlines() if '&' in line and 'multicolumn' not in line)
