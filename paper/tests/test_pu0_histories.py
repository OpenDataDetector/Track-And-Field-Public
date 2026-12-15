import csv
import json
import shutil

import collect_pu0_histories as cp
import numpy as np
import pytest
from figscripts.figures import pu0_histories as ph
from figscripts.figures import pu0_money
from figscripts.utils.pu0_results import AHR_ROW, NOT_SHOWN, REF_ROW

# AlphaHits-inspired curve (table_readout.csv): seed mean of the tight efficiency [%] at its 15 updates
# and the same for the TrackFormers-inspired tracker with the Refiner
REREAD_CURVES = {
    AHR_ROW: [63.03, 65.11, 65.78, 66.36, 67.09, 68.02, 67.81, 68.88, 69.36, 69.53, 69.79, 69.62, 70.86, 71.66, 71.92],
    REF_ROW: [57.92, 62.13, 64.38, 65.68, 67.39, 68.7, 68.86, 69.5, 69.91, 70.81, 71.34, 71.76, 73.64, 75.26, 76.69],
}
REREAD_GROUPS = {AHR_ROW: 'AlphaHits-inspired', REF_ROW: 'TrackFormers-inspired with Refiner'}


def rows():
    with open(ph.RESULTS / 'histories.csv', newline='') as stream:
        return list(csv.DictReader(stream))


def test_histories_cover_the_final_runs():
    data, sources = rows(), json.loads((ph.RESULTS / 'SOURCES.json').read_text())
    final = [run for run, _, _ in cp.final_runs()]
    assert len(final) == sources['runs'] == 264
    assert sources['runs_without_128_event_series'] == [
        'le1_v62606_s1002',
        'le3_v6_t0.1_q256_lr05_s1001',
    ]  # failed seeds
    assert {r['run'] for r in data} == set(final) - set(sources['runs_without_128_event_series'])
    assert len(data) == 3141 == sum(s['points'] for s in sources['validation_jsonl'].values())
    assert {r['targets'] for r in data} == {'5604'}  # the same 128 development events in every run
    for r in data:
        assert f"{100 * int(r['tight_matched']) / int(r['targets']):.3f}" == r['tight_eff_pct']
        assert r['run'].endswith(f"_s{r['seed']}")


def test_table_readout_is_the_reread_of_the_refiner_checkpoints():
    with open(ph.RESULTS / 'table_readout.csv', newline='') as stream:
        data = list(csv.DictReader(stream))
    record = json.loads((ph.RESULTS / 'SOURCES.json').read_text())['table_readout']
    assert list(cp.TABLE_READOUT) == list(record['rows']) == list(ph.TABLE_READOUT) == [AHR_ROW, REF_ROW]
    assert list(data[0]) == cp.FIELDS and len(data) == 90 and record['readout'] == cp.REREAD['note']
    expected = []
    for row, spec in record['rows'].items():
        assert len(spec['acts_summary']) == 45 and len(spec['runs']) == 3
        assert tuple(spec['updates']) == ph.TABLE_READOUT[row] and spec['freeze'] == cp.TABLE_READOUT[row]
        mine = [r for r in data if r['run'] in spec['runs']]
        assert {tuple(r.split(':')) for r in spec['acts_summary']} == {(r['run'], r['update']) for r in mine}
        assert {(r['group'], r['configuration']) for r in mine} == {(REREAD_GROUPS[row], 'tok')}
        expected += [(run, u) for run in spec['runs'] for u in spec['updates']]
    assert [(r['run'], int(r['update'])) for r in data] == expected
    assert {r['targets'] for r in data} == {'5604'}  # the 128 development events of the in-loop series
    for r in data:
        assert f"{100 * int(r['tight_matched']) / int(r['targets']):.3f}" == r['tight_eff_pct']


def test_curves_are_the_points_of_the_summary_figure():
    points = {p.key: p for p in pu0_money.load_points()}
    cs = ph.curves()
    curves = {c.key: c for c in cs}
    assert set(curves) == set(points) - set(ph.NO_CURVE) and len(curves) == 39
    assert not set(curves) & NOT_SHOWN
    for key, c in curves.items():
        assert len(c.runs) == points[key].n and (c.kind, c.graph) == (points[key].kind, points[key].graph)
        assert c.mean.shape == (len(c.updates),) and np.isfinite(c.mean).all()
        # development events (and the in-loop writer): the last point is near the test value, not equal to it
        assert -2.0 < c.mean[-1] - points[key].eff < 0.0
    assert [k for k, c in curves.items() if c.updates != ph.UPDATES] == [AHR_ROW, REF_ROW]
    assert len(curves['v62606_tuned'].runs) == 4 and 'le3_v6_t0.1_q256_lr05_s1001' not in curves['v62606_tuned'].runs
    assert round(curves['default'].mean[-1], 2) == 91.29 and round(curves['default_flex'].mean[-1], 2) == 88.58
    assert max(curves.values(), key=lambda c: c.mean[-1]).key == 'dyn_knn'
    assert {k for k, c in curves.items() if c.labelled} == {
        'default',
        'default_flex',
        'edge',
        'oc_o2',
        'hv2',
        'egt',
        'va2411',
        'v62606_tuned',
        'tok',
        'no_edge_features',
        'no_mask_attention',
        'ignore_nontarget',
        'dyn_knn',
        'no_graph',
        'norope_fg',
        AHR_ROW,
        REF_ROW,
    }
    # trackers with the Refiner: the saved checkpoints with the readout of the table, every 4,000 updates
    record = json.loads((ph.RESULTS / 'SOURCES.json').read_text())['table_readout']['rows']
    for row, expected in REREAD_CURVES.items():
        c = curves[row]
        assert c.updates == tuple(range(4000, 60001, 4000)) and (c.kind, c.graph) == ('emu', False)
        assert c.runs == tuple(record[row]['runs'])
        assert [round(float(v), 2) for v in c.mean] == expected
        assert c.mean[-1] == c.mean.max() and c.mean[0] == c.mean.min()  # not monotonic
    # the rank correlation is over the 37 curves of the in-loop series (updates every 5,000)
    assert sum(c.updates == ph.UPDATES for c in cs) == 37
    assert ph.rank_correlation(cs, 10000) == ph.rank_correlation([c for c in cs if c.key not in REREAD_CURVES], 10000)
    assert ph.macros(cs).splitlines()[1:] == [
        r'\newcommand{\PuZeroHistoryCurves}{39}',
        r'\newcommand{\PuZeroHistoryRankTenK}{0.92}',
    ]


def test_missing_evaluation_is_interpolated_and_gaps_fail():
    points = {u: float(i) for i, u in enumerate(ph.UPDATES)}
    del points[45000]
    assert ph.run_series(points, 'run')[8] == 8.0
    del points[60000]
    with pytest.raises(ValueError, match='128-event evaluations'):
        ph.run_series(points, 'run')


def test_changed_data_fails_and_figure_is_written(tmp_path):
    shutil.copytree(ph.RESULTS, tmp_path / 'r')
    (tmp_path / 'r/histories.csv').write_text((ph.RESULTS / 'histories.csv').read_text() + ' ')
    with pytest.raises(ValueError, match='sha256'):
        ph.histories(tmp_path / 'r')
    ph.plt.rcParams.update(pu0_money.RC)
    ph.figure(ph.curves(), tmp_path / 'fig')
    assert (tmp_path / 'fig/pu0_histories.pdf').stat().st_size > 10000


def test_bands_are_the_seed_standard_deviation(tmp_path):
    cs = {c.key: c for c in ph.curves()}
    for c in cs.values():
        assert c.sd.shape == c.mean.shape and (c.sd >= 0).all()
        assert (c.sd > 0).any() == (len(c.runs) > 1)
    assert [c.key for c in cs.values() if ph.banded(c, 'defaults')] == ['default', 'default_flex']
    assert sum(ph.banded(c, 'labelled') for c in cs.values()) == sum(c.labelled for c in cs.values())
    for bands in ph.BANDS:
        ph.figure(list(cs.values()), tmp_path / bands, bands)
        assert (tmp_path / bands / 'pu0_histories.pdf').stat().st_size > 10000
