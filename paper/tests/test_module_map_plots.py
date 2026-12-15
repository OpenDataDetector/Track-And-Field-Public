import numpy as np
import pytest
from figscripts.figures import module_map_plots
from figscripts.figures.module_map_plots import (
    binomial_profile,
    deployed_point,
    edge_counts,
    frontier,
    pareto_points,
    pooled_profile,
    pt_counts,
    validate_pair,
)


@pytest.mark.parametrize('compressed', [False, True])
def test_cli_accepts_plain_and_zstd_results(tmp_path, monkeypatch, compressed):
    import zstandard

    path = tmp_path / ('counts.json.zst' if compressed else 'counts.json')
    raw = b'{"events": [], "note": "unchanged input"}\n'
    path.write_bytes(zstandard.ZstdCompressor().compress(raw) if compressed else raw)
    output = tmp_path / 'plot.pdf'
    calls = []
    monkeypatch.setattr(module_map_plots, 'plot_pt', lambda *args: calls.append(args))
    monkeypatch.setattr('sys.argv', ['plot', 'pt', '--input', str(path), '--output', str(output), '--sample', 'test'])
    module_map_plots.main()
    assert calls == [({'events': [], 'note': 'unchanged input'}, output, 'test')]


def test_counts_keep_empty_bins_and_last_boundary():
    counts = edge_counts(np.array([1.0, 2.0, 4.0, 5.0]), np.array([True, False, True, True]), [1.0, 2.0, 3.0, 4.0])
    assert counts == {
        'total': [1, 1, 1],
        'kept': [1, 0, 1],
        'overflow_total': 1,
        'overflow_kept': 1,
        'underflow_total': 0,
        'underflow_kept': 0,
    }


def test_profile_pools_counts_instead_of_averaging_efficiencies():
    rows = [{'total': [1, 0], 'kept': [1, 0]}, {'total': [9, 0], 'kept': [0, 0]}]
    profile = pooled_profile(rows)
    assert profile[0] == pytest.approx(0.1)
    assert np.isnan(profile[1])


def test_binomial_profile_errors_and_empty_bins():
    eff, err = binomial_profile([9, 0], [10, 0])
    assert eff[0] == pytest.approx(0.9)
    assert err[0] == pytest.approx(np.sqrt(0.9 * 0.1 / 10))
    assert np.isnan(eff[1]) and np.isnan(err[1])


def test_pt_counts_agree_between_summary_and_event_rows():
    row = {'event_id': '1', 'truth_sha256': 'x', 'total': [4, 2], 'kept': [3, 2]}
    events = {'events': [{'meanrms4': row, 'new_cuts': dict(row, kept=[2, 2])}] * 2}
    summary = {
        'events': 2,
        'maps': {'meanrms4': {'kept': [6, 4], 'total': [8, 4]}, 'new_cuts': {'kept': [4, 4], 'total': [8, 4]}},
    }
    for data in (events, summary):
        count, maps = pt_counts(data)
        assert count == 2
        assert maps['meanrms4'][0].tolist() == [6, 4] and maps['new_cuts'][0].tolist() == [4, 4]
        assert maps['new_cuts'][1].tolist() == [8, 4]


def test_condensed_pt_snapshot_matches_paper_caption():
    import json
    from pathlib import Path

    summary = json.loads((Path(__file__).parents[1] / 'results/module-maps/pt-test9998/summary.json').read_text())
    assert summary['events'] == 9998 and summary['excluded_event_ids'] == [31298, 89521]
    for name in ('meanrms4', 'new_cuts'):
        pooled = summary['maps'][name]
        flows = pooled['underflow_kept'] + pooled['overflow_kept'], pooled['underflow_total'] + pooled['overflow_total']
        assert sum(pooled['kept']) + flows[0] == pooled['target_kept']
        assert sum(pooled['total']) + flows[1] == pooled['target_total']
        assert pooled['efficiency'] == pytest.approx(pooled['target_kept'] / pooled['target_total'])
    assert summary['maps']['meanrms4']['target_total'] == summary['maps']['new_cuts']['target_total']
    assert summary['reference_events_identical'] == 1000


def test_pair_rejects_truth_mismatch():
    a = {'event_id': 42, 'truth_sha256': 'abc', 'total': [3, 2]}
    validate_pair(a, dict(a))
    with pytest.raises(ValueError, match='truth'):
        validate_pair(a, dict(a, truth_sha256='changed'))
    with pytest.raises(ValueError, match='event'):
        validate_pair(a, dict(a, event_id=43))


def test_frontier_prefers_fewer_edges_and_higher_efficiency():
    points = [{'mean_edges': x, 'efficiency': y} for x, y in [(3, 0.98), (2, 0.99), (1, 0.97), (2, 0.98), (4, 0.995)]]
    assert [(p['mean_edges'], p['efficiency']) for p in frontier(points)] == [(1, 0.97), (2, 0.99), (4, 0.995)]


def test_pareto_recomputes_pooled_efficiency_and_rejects_stale_summary():
    rows = [
        {'event': 3, 'edges': 10, 'target_kept': 1, 'target_total': 1},
        {'event': 5, 'edges': 20, 'target_kept': 0, 'target_total': 9},
    ]
    candidate = {'events': rows, 'efficiency': 10.0, 'mean_edges': 15.0}
    data = {
        'selection': {'confirmation_ids': [3, 5], 'tuning_ids': [8]},
        'points': [{'arm': 'old', 'confirmation': candidate}],
    }
    assert pareto_points(data) == [{'arm': 'old', 'efficiency': 10.0, 'mean_edges': 15.0}]
    candidate['efficiency'] = 50.0
    with pytest.raises(ValueError, match='does not match counts'):
        pareto_points(data)


def test_pareto_rejects_confirmation_overlap():
    with pytest.raises(ValueError, match='overlap'):
        pareto_points({'selection': {'confirmation_ids': [3, 5], 'tuning_ids': [3]}})


def test_deployed_point_requires_matching_cohort_and_truth():
    data = {
        'selection': {'confirmation_ids': [3, 5]},
        'confirmation_reference_events': [{'event': 3, 'target_total': 1}, {'event': 5, 'target_total': 9}],
        'deployed': {
            'events': [
                {'event_id': '3', 'target_total': 1, 'target_kept': 1, 'graph_edges': 10},
                {'event_id': '5', 'target_total': 9, 'target_kept': 0, 'graph_edges': 20},
            ]
        },
    }
    assert deployed_point(data) == {'efficiency': 10.0, 'mean_edges': 15.0}
    data['deployed']['events'][0]['event_id'] = '7'
    with pytest.raises(ValueError, match='cohort'):
        deployed_point(data)
    data['deployed']['events'][0]['event_id'] = '3'
    data['deployed']['events'][0]['target_total'] = 2
    with pytest.raises(ValueError, match='truth'):
        deployed_point(data)
