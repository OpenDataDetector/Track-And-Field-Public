import copy
import json
from pathlib import Path

import pytest
from figscripts.figures import pu200_swap_macros as swap_macros

REGISTRY = json.loads((Path(__file__).resolve().parents[2]/'models/manifest.json').read_text())


def test_committed_results_reproduce_the_paper_values():
    swap, controls, times = swap_macros.load()
    swap_macros.check_registry(swap, REGISTRY)
    text = swap_macros.macros(swap, controls, times)
    for line in (r'\newcommand{\SwapVanillaEdgeTechTight}{83.83}', r'\newcommand{\SwapVanillaPublishedTechTight}{66.64}',
                 r'\newcommand{\SwapEdgeNoneTechTight}{80.77}', r'\newcommand{\SwapFlexNoneTechTight}{87.37}',
                 r'\newcommand{\SwapFlexEdgeTechTight}{91.45}', r'\newcommand{\SwapEdgeEdgeVLFake}{0.38}',
                 r'\newcommand{\ClusterFlexTechTight}{93.63}', r'\newcommand{\ClusterGainGroupMin}{6.1}',
                 r'\newcommand{\EdgeNoFilterUpdateRatio}{3.7}', r'\newcommand{\PUTwoHundredFinalStep}{84{,}000}'):
        assert line in text
    assert '1,000 diagnostic PU200 events' in text and 'not the 9,998-event' in text
    assert r'{\AcornVLFake}' not in text and r'{\PublishedVLFake}' not in text
    table = swap_macros.table(swap)
    assert r'Window-2,048 MaskFormer & edge-aware & 36k & 83.83 & 98.48 & 0.83 \\' in table
    assert r'EdgeGeo & none & 247k & 80.77 & 96.60 & 1.03 \\' in table
    assert table.count(r'\\') == 14 and table.count(r'\midrule') == 4


def test_every_swap_row_is_a_registered_checkpoint():
    swap, _, _ = swap_macros.load()
    for stem, tag in swap_macros.ROWS.items():
        if stem.startswith('Swap'):
            assert swap['rows'][tag]['checkpoint_artifact'] in REGISTRY['artifacts'], tag


def test_registry_mismatch_and_wrong_cohort_fail():
    swap, controls, times = swap_macros.load()
    changed = copy.deepcopy(swap)
    changed['rows']['B_va_w2048_edgefilter']['checkpoint_sha256'] = '0'*64
    with pytest.raises(ValueError, match='sha256'):
        swap_macros.check_registry(changed, REGISTRY)
    changed = copy.deepcopy(swap)
    changed['cohort']['events'] = 9998
    with pytest.raises(ValueError, match='1,000-event'):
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
        (tmp_path/name).write_text((swap_macros.RESULTS/name).read_text())
    lines = (swap_macros.RESULTS/'update-times.csv').read_text().splitlines()
    (tmp_path/'update-times.csv').write_text('\n'.join(lines + [lines[-1]]) + '\n')  # a repeated sample
    with pytest.raises(ValueError, match='one sample every 50'):
        swap_macros.load(tmp_path)
