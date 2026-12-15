import copy

import numpy as np
import pytest
from figscripts.utils.report_data import check_comparable, rebin_counts, timing_summary


def record():
    return {
        'events': [5, 9],
        'num_events': 2,
        'selections': {'technical': {'measurementsMin': 7}},
        'working_points': {'very_loose': [0.5, True], 'tight': [0.9, True]},
        'default_working_point': 'very_loose',
    }


@pytest.mark.parametrize(
    'field,value',
    [
        ('events', [5, 10]),
        ('events', [5, 5]),
        ('selections', {'technical': {'measurementsMin': 0}}),
        ('working_points', {'tight': [0.9, False]}),
    ],
)
def test_reject_incomparable_inputs(field, value):
    other = copy.deepcopy(record())
    other[field] = value
    with pytest.raises(ValueError):
        check_comparable([record(), other])


def test_counts_are_combined_before_dividing():
    result = rebin_counts({'lo': [0, 1, 2, 3], 'hi': [1, 2, 3, 4], 'accepted': [1, 0, 2, 0], 'total': [1, 9, 2, 0]}, 2)
    assert result['accepted'] == [1, 2]
    assert result['total'] == [10, 2]
    assert result['eff'] == [0.1, 1.0]


def test_empty_rebinned_bins_have_undefined_efficiency():
    result = rebin_counts({'lo': [0, 1], 'hi': [1, 2], 'accepted': [1, 0], 'total': [2, 0]}, 1)
    assert result['eff'][0] == 0.5
    assert np.isnan(result['eff'][1]) and np.isnan(result['err'][1])


def test_rebin_rejects_gaps():
    with pytest.raises(ValueError):
        rebin_counts({'lo': [0, 2], 'hi': [1, 3], 'accepted': [1, 1], 'total': [2, 2]}, 2)


def test_timing_uses_equal_event_weight_and_checks_cohort():
    result = timing_summary([3, 7], [10, 30])
    assert result['median_ms'] == 20
    assert result['p16_ms'] == pytest.approx(np.quantile([10, 30], 0.16))
    with pytest.raises(ValueError):
        timing_summary([3, 3], [10, 30])
    with pytest.raises(ValueError):
        timing_summary([3, 7], [10, float('nan')])


@pytest.mark.parametrize(
    'other',
    [
        {'events': [5, 9, 9]},
        {'pt_min_gev': 2},
        {'eta_max': 2.5},
        {'min_measurements': 8},
    ],
)
def test_cohort_checks_include_recorded_selection_limits(other):
    first = dict(record(), pt_min_gev=1, eta_max=3, min_measurements=7)
    with pytest.raises(ValueError):
        check_comparable([first, {**first, **other}])


def test_cohort_rejects_missing_selection_metadata():
    with pytest.raises(ValueError):
        check_comparable([dict(record(), pt_min_gev=1), record()])


def test_export_can_require_selection_metadata_in_every_report():
    with pytest.raises(ValueError, match='metadata'):
        check_comparable([record()], required_keys=('pt_min_gev', 'eta_max', 'min_measurements'))


def test_cohort_order_must_match():
    first = record()
    check_comparable([first, dict(first)])
    with pytest.raises(ValueError, match='events'):
        check_comparable([first, dict(first, events=[9, 5])])


def test_quality_coordinates_cannot_be_mixed():
    legacy = record()
    native = dict(record(), provenance={'quality_coordinates': 'truth'})
    with pytest.raises(ValueError, match='coordinates'):
        check_comparable([legacy, native])
    check_comparable([native, native])


def test_fake_matching_definitions_cannot_be_mixed():
    legacy = record()
    inclusive = dict(record(), provenance={'fake_rate_matching': 'all_particles'})
    with pytest.raises(ValueError, match='fake-rate'):
        check_comparable([legacy, inclusive], check_quality=False)


def test_pre_fit_seed_requirements_cannot_be_mixed():
    current = dict(record(), provenance={'proto_seed_selection': {'required_for_prefit': False}})
    with pytest.raises(ValueError, match='pre-fit seed requirement'):
        check_comparable([record(), current])


def test_snapshot_reader_accepts_json_and_zstd(tmp_path):
    import json

    import zstandard
    from figscripts.utils.report_data import load_snapshot

    data = {'models': [{'label': 'example', 'counts': [0, 3, 4]}]}
    raw = json.dumps(data).encode()
    plain, compressed = tmp_path / 'counts.json', tmp_path / 'counts.json.zst'
    plain.write_bytes(raw)
    compressed.write_bytes(zstandard.ZstdCompressor().compress(raw))
    assert load_snapshot(plain) == load_snapshot(compressed) == data
