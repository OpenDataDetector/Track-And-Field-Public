import copy
import json
from pathlib import Path

import pytest
from figscripts.figures import pu200_swap_macros as swap_macros

REGISTRY = json.loads((Path(__file__).resolve().parents[2] / 'models/manifest.json').read_text())


def test_committed_results_reproduce_the_paper_values():
    swap, controls, times = swap_macros.load()
    swap_macros.check_registry(swap, REGISTRY)
    text = swap_macros.macros(swap, controls, times)
    for line in (
        r'\newcommand{\SwapVanillaEdgeTechTight}{83.70}',
        r'\newcommand{\SwapVanillaPublishedTechTight}{66.36}',
        r'\newcommand{\SwapEdgeNoneTechTight}{80.48}',
        r'\newcommand{\SwapFlexNoneTechTight}{87.29}',
        r'\newcommand{\SwapFlexEdgeTechTight}{91.43}',
        r'\newcommand{\SwapEdgeEdgeVLFake}{0.55}',
        r'\newcommand{\ClusterFlexTechTight}{93.63}',
        r'\newcommand{\ClusterGainGroupMin}{6.0}',
        r'\newcommand{\EdgeNoFilterUpdateRatio}{3.7}',
        r'\newcommand{\PUTwoHundredHitsPerEvent}{248{,}000}',
        r'\newcommand{\PUTwoHundredFinalStep}{84{,}000}',
    ):
        assert line in text
    assert '9,881 PU200 test events' in text
    assert r'{\AcornVLFake}' not in text and r'{\PublishedVLFake}' not in text
    table = swap_macros.table(swap)
    # the best printed value of each column is bold within a group of rows; a group of one row has no bold
    assert r'VanillaMF & GraphMF & 36k & \textbf{83.70} & \textbf{98.48} & \textbf{1.06} \\' in table
    assert r'RopeMF & GraphMF & 36k & \textbf{91.43} & \textbf{98.74} & \textbf{0.64} \\' in table
    assert 'window' not in table  # 2026-12-15: VanillaMF is the 2,048-hit model; no window variants in the table
    assert r'GraphMF & GraphMF & 36k & 90.34 & 98.68 & 0.55 \\' in table and table.count(r'\textbf') == 6
    # gain behind the GraphMF filter over the own filter: difference of the printed values (Sec. 7.1)
    assert r'\newcommand{\SwapFlexEdgeGain}{4.1}' in text and r'\newcommand{\SwapVanillaEdgeGain}{17.3}' in text
    assert r'GraphMF & none' not in table  # 2026-12-11: only RopeMF and VanillaMF are shown without a filter
    assert table.count(r'\\') == 9 and table.count(r'\midrule') == 3


def test_every_swap_row_is_a_registered_checkpoint():
    swap, _, _ = swap_macros.load()
    for stem, tag in swap_macros.ROWS.items():
        if stem.startswith('Swap'):
            assert swap['rows'][tag]['checkpoint_artifact'] in REGISTRY['artifacts'], tag


def test_registry_mismatch_and_wrong_cohort_fail():
    swap, controls, times = swap_macros.load()
    changed = copy.deepcopy(swap)
    changed['rows']['B_va_w2048_edgefilter']['checkpoint_sha256'] = '0' * 64
    with pytest.raises(ValueError, match='sha256'):
        swap_macros.check_registry(changed, REGISTRY)
    changed = copy.deepcopy(swap)
    changed['cohort']['events'] = 9998
    with pytest.raises(ValueError, match='9,881-event'):
        swap_macros.macros(changed, controls, times)


def test_exclusive_row_must_score_the_exclusive_predictions():
    swap, controls, times = swap_macros.load()
    changed = copy.deepcopy(swap)
    rows = changed['rows']
    rows['EG_ext84k_exclusive'].update(predictions=rows['EG_ext84k']['predictions'], counts=rows['EG_ext84k']['counts'])
    with pytest.raises(ValueError, match='exclusive'):
        swap_macros.macros(changed, controls, times)


def test_update_times_must_be_the_documented_sample(tmp_path):
    for name in ('filter-swap.json', 'cluster-controls.json'):
        (tmp_path / name).write_text((swap_macros.RESULTS / name).read_text())
    lines = (swap_macros.RESULTS / 'update-times.csv').read_text().splitlines()
    (tmp_path / 'update-times.csv').write_text('\n'.join(lines + [lines[-1]]) + '\n')  # a repeated sample
    with pytest.raises(ValueError, match='one sample every 50'):
        swap_macros.load(tmp_path)
