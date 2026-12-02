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
    tex = pu0_emulations.table(pu0_results.emulation_results('eval1000'), pu0_results.emulation_results('test1000'),
                               rows)
    assert r'Edge classification & 5 (0) & 92.54 & 0.49 & 92.68 & 0.53 & $+0.84$ [$+0.33$, $+1.35$] \\' in tex
