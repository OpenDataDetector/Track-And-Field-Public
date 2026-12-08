"""PU0 ablation and emulation readouts regenerate the paper's numbers from results/pu0-ablation/."""
import hashlib

import pytest

pytest.importorskip('scipy')
pytest.importorskip('polars')

from figscripts.figures import pu0_emulations, pu0_macros  # noqa: E402
from figscripts.utils import pu0_results  # noqa: E402
from figscripts.utils.pu0_stats import RESULTS  # noqa: E402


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
    typed = {'AblDynKnnGain': '3.5', 'AblDenoiseGain': '1.3', 'AblHingeGain': '1.0', 'AblSinkhornScaledGain': '0.6',
             'AblNoEdgeFeaturesLoss': '34.7', 'AblNoMaskAttentionLoss': '12.6', 'AblIgnoreNontargetLoss': '24.9',
             'AblCeLossOnlyLoss': '7.4', 'AblDecFourLoss': '2.3', 'AblNoGraphLoss': '19.0', 'AblKnnOnlyLoss': '3.3',
             'AblHingeHolmP': '0.019', 'AblRepeatDiff': '+0.17', 'AblEdgeGeoLooseEfficiency': '99.1',
             'AblSignificantSingleGains': 'five', 'AblSeedSdEdgeGeo': '0.49', 'AblSeedSdFlexGeo': '0.32',
             'EmuEdgeGain': '0.84', 'EmuEdgeLooseLoss': '0.9', 'EmuTrackFormersLoss': '39', 'EmuHeptFlexGain': '2.95',
             'EmuMaskFormerLossMin': '17', 'EmuMaskFormerLossMax': '26', 'EmuEncClaTight': '31.7',
             'EmuDynQueryPublishedInclusive': '-47.5', 'EmuDynQueryTunedInclusive': '-31.9',
             'EmuPublishedMaskFormerLossMin': '19', 'EmuTestDevMaxDiff': '0.41', 'AblMoneyEmuSeedsMin': 'three'}
    assert {k: m[k] for k in typed} == typed
    table = pu0_macros.wave1_table(de)
    assert r'final\_only & 8 (2) & 22.75 & $-69.0$ [$-81.0$, $-57.0$] \\' in table
    assert r'no\_matched\_focal & 8 (4) & 78.30 & not estimable \\' in table


def test_emulation_table_rows():
    rows = pu0_emulations.freeze()['rows']
    tex = pu0_emulations.table(pu0_results.emulation_results('test1000'), rows)
    assert r'Edge classification & 5 & 92.68 & 0.53 & $+0.84$ [$+0.33$, $+1.35$] \\' in tex
    assert 'Development' not in tex


def test_configuration_counts_match_registry():
    # the paper's breakdown before the added no-RoPE arm (DEVIATIONS 43), and with it
    assert pu0_results.configuration_counts(registered_only=True) == dict(
        total=39, variation=31, composite=1, emulation=5, published=2)
    assert pu0_results.configuration_counts() == dict(total=40, variation=32, composite=1, emulation=5, published=2)
    assert pu0_macros.count_macros() == {'AblConfigurations': '40', 'AblVariations': '32', 'AblComposites': 'one',
                                         'AblEmulations': 'five', 'AblPublishedModels': 'two'}
    m, _, _ = pu0_macros.collect()
    assert {k: m[k] for k in pu0_macros.COUNT_MACROS} == pu0_macros.count_macros()


def test_registry_lists_every_configuration():
    from figscripts.figures import pu0_ablation_forest, pu0_money

    ids = pu0_results.configuration_ids
    te = pu0_results.ablation_results()['splits']['test1000']
    single = {k for k, h in te['hypotheses'].items() if h['reference'] in ('default', 'default_flex')}
    assert set(ids('variation', registered=True)) == single
    assert set(ids('variation', registered=False)) == set(te['added']) == {'norope_fg'}
    variations = set(ids('variation'))
    forest = pu0_ablation_forest.GRAPH_ARMS + pu0_ablation_forest.FREE_EG + pu0_ablation_forest.FREE_FG
    assert sorted(forest) == sorted(variations)
    assert set(pu0_money.ARMS) == variations == set(pu0_macros.MONEY_ARMS)
    assert all(k in pu0_ablation_forest.LABEL for k in variations)
    assert ids('composite') == ['composite'] and 'composite - default' in te['descriptive']
    rows = pu0_results.emulation_results('test1000')['rows']
    for c in pu0_results.configurations():
        if c['kind'] in ('emulation', 'published'):
            assert c['emulation_rows'] and all(r in rows for r in c['emulation_rows']), c['id']


def test_norope_six_seed_readout():
    te = pu0_results.ablation_results()['splits']['test1000']
    assert len(te['hypotheses']) == 37                      # the registered hypotheses and their Holm families
    nr = te['added']['norope_fg']
    assert (nr['reference'], nr['n_prime'], nr['min_pairs'], nr['scope']) == ('default_flex', 6, 5, 'added')
    assert nr['seeds_present'] == list(range(1001, 1007)) and nr['estimable']
    assert 'holm_family_p' not in nr                        # not in a Holm family until decided
    t = nr['endpoints']['tight']
    assert t['D'] == pytest.approx(-24.350, abs=1e-3)
    assert t['ci95'] == pytest.approx([-25.908, -22.792], abs=1e-3)
    m, _, _ = pu0_macros.collect()
    assert (m['AblNoRopeSeeds'], m['AblNoRopeLooseKeptShare'], m['AblNoRopeAboveTenLooseKeptShare']) == ('six', '93', '93')


def test_differential_endpoints():
    """fig/pu0_differential.pdf: the seeds of the four MaskFormer models and efficiencies in range."""
    from figscripts.figures import pu0_differential as d
    counts = [len(d.endpoints(pattern)) for _, _, pattern in d.MODELS]
    assert counts == [6, 8, 6, 3]
    e = d.efficiencies(d.endpoints(d.MODELS[1][2]), ['tight_pt_1-2', 'tight_eta_0.0-0.5'])
    assert ((e > 50) & (e < 100)).all()
