import copy
import json
import shutil
from pathlib import Path

import pytest
from figscripts.figures import highpt_eff_vs_pt as figure
from figscripts.figures import highpt_macros
from figscripts.utils import highpt_results as hr

REGISTRY = json.loads((Path(__file__).resolve().parents[2]/'models/manifest.json').read_text())
# reports/highpt-appendix/heldout/results/cmp_pooled9883_final.json (combined_compare.py, 2026-11-28)
TIGHT_8_100 = {'CKF': 93.208, 'GNN': 86.848, 'EG_ext84k': 86.771, 'EG_dynknn_ft84k': 90.946,
               'EG_dynknn_cf_ft84k': 93.007, 'FG_ext84k': 80.947, 'FG_cf_84k': 89.488, 'OVC_ext_84k': 82.592}
DIFFS = {('FG_cf_84k', 'FG_ext84k'): [8.541, [8.309, 8.792]], ('OVC_ext_84k', 'FG_ext84k'): [1.645, [1.398, 1.896]],
         ('EG_dynknn_ft84k', 'EG_ext84k'): [4.175, [3.94, 4.402]],
         ('EG_dynknn_cf_ft84k', 'EG_ext84k'): [6.236, [5.997, 6.49]],
         ('EG_dynknn_cf_ft84k', 'CKF'): [-0.201, [-0.462, 0.089]]}


@pytest.fixture(scope='module')
def results():
    return hr.load()


def test_committed_results_reproduce_the_combined_compare_numbers(results):
    assert len(results['groups']) == 79 and results['meta']['cohort']['events'] == 9883
    for label, value in TIGHT_8_100.items():
        summary = hr.model_summary(results, label)
        assert summary['events'] == 9883 and summary['tight_8_100'] == value
        assert summary['tight_8_100_counts'][1] == 65868
    for (new, ref), value in DIFFS.items():
        assert hr.paired(results, ref, new)[0]['tight_8_100'] == value


def test_figure_record(results, tmp_path):
    record = figure.build(results, tmp_path)
    assert {p.name for p in tmp_path.iterdir()} == {'highpt_eff_vs_pt.pdf', 'highpt_eff_vs_pt.png',
                                                    'highpt_eff_vs_pt.json'}
    assert record['events'] == 9883 and record['groups'] == 79
    assert record['Published CKF tracks']['tight_8_100'] == 93.208
    assert len([k for k in record if k.startswith('diff ')]) == 4
    assert all(len(record[k]) == 8 for k in record if k.startswith('diff '))


def test_macros_and_table(results):
    registered = highpt_macros.check_registry(results, REGISTRY)
    assert set(registered) == {*highpt_macros.REGISTERED, 'GNN'}
    text = highpt_macros.macros(results, registered)
    for line in (r'\newcommand{\HighptEvents}{9{,}883}', r'\newcommand{\HighptGroups}{79}',
                 r'\newcommand{\HighptTargets}{65{,}868}', r'\newcommand{\HighptPtMin}{8.1}',
                 r'\newcommand{\HighptCkfHighPt}{93.21}', r'\newcommand{\HighptFlexClusterTechTight}{93.63}',
                 r'\newcommand{\HighptClusterGainHighPt}{+8.54}', r'\newcommand{\HighptCkfOverKnnClusterHighPtLow}{-0.09}',
                 r'\newcommand{\HighptOverlayGainPaperHighPt}{+1.24}'):
        assert line in text
    assert 'EdgeGeo + dynamic kNN,\n84k updates' in [s[0] for s in figure.SERIES]
    table = highpt_macros.table(results)
    assert r'\newtext' not in table
    assert r'FlexGeo + cluster features & fine-tune 63{,}000 to 84{,}000 & cluster inputs, not in the public release ' \
           r'& 93.63 & 89.49 & 0.43 \\' in table
    assert table.count(r'\\') == 10 and table.count(r'\midrule') == 3


def test_changed_counts_fail_the_checksums(tmp_path):
    for name in [*hr.FILES, 'SHA256SUMS']:
        shutil.copy(hr.RESULTS/name, tmp_path/name)
    text = (tmp_path/'group-counts.csv').read_text().replace('CKF,paper/chunk-0000-0125,125,81998',
                                                              'CKF,paper/chunk-0000-0125,125,81999')
    (tmp_path/'group-counts.csv').write_text(text)
    with pytest.raises(ValueError, match='sha256'):
        hr.load(tmp_path)


def test_unregistered_checkpoint_and_broken_statement_fail(results):
    changed = copy.deepcopy(results)
    changed['meta']['models']['FG_cf_84k']['inference']['checkpoint_sha256'] = '0'*64
    with pytest.raises(ValueError, match='not in the model manifest'):
        highpt_macros.check_registry(changed, REGISTRY)
    changed = copy.deepcopy(results)
    changed['meta']['models']['GNN']['inference']['checkpoint_sha256'] = '0'*64
    with pytest.raises(ValueError, match='GNN'):
        highpt_macros.check_registry(changed, REGISTRY)
    changed = copy.deepcopy(results)
    # every target of the lowest shown bin (0.66 to 1.23 GeV) found by the overlay model: no drop there
    for accepted, total in zip(changed['models']['OVC_ext_84k']['accepted'],
                               changed['models']['OVC_ext_84k']['total'], strict=True):
        accepted[3] = total[3]
    with pytest.raises(ValueError, match='overlay'):
        highpt_macros.check_statements(changed)


def test_missing_bin_fails_the_statement_checks(results):
    changed = copy.deepcopy(results)
    changed['models']['FG_cf_84k']['total'][0][4] = 0  # 1.23 to 2.31 GeV, one group: no paired difference there
    changed['models']['FG_cf_84k']['accepted'][0][4] = 0
    with pytest.raises(ValueError, match='drawn pT bin'):
        highpt_macros.check_statements(changed)
