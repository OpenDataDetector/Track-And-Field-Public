import pytest
from ml_tracking.experiments.colliderml.pilot.data.pileup_ladder import source_entries


def test_original_and_derived_manifests_keep_same_cohort_order():
    original = [{'event_id': 9, 'path': '/source/9'}, {'event_id': 2, 'path': '/source/2'}]
    derived = [{'event_id': row['event_id'], 'source_graph': row['path'], 'source_index': i}
               for i, row in enumerate(original)]
    assert source_entries(original) == original
    assert source_entries(list(reversed(derived))) == original


def test_invalid_source_indices_and_duplicate_events_fail():
    with pytest.raises(ValueError):
        source_entries([{'event_id': 1, 'source_graph': '/1', 'source_index': 2}])
    with pytest.raises(ValueError):
        source_entries([{'event_id': 1, 'path': '/1'}, {'event_id': 1, 'path': '/1'}])
