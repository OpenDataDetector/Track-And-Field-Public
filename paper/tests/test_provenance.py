import copy
import json

import pytest
from figscripts.utils.provenance import load_manifest, write_manifests


def test_shared_models_cohorts_and_reference_round_trip(tmp_path):
    events = [35, 46, 52]
    reference = dict(
        events=events,
        evaluated_event_ids=events,
        event_id_remap=list(enumerate(events)),
        settings=dict(version='48.3.0', description='shared settings ' * 30),
    )
    model = dict(
        family='gnn',
        reference=reference,
        invocation=dict(event_id_remap={str(i): event for i, event in enumerate(events)}),
    )
    originals = {
        'pattern-recognition': dict(models=[model, dict(model, family='edgegeo')]),
        'track-fitting': dict(models=[copy.deepcopy(model)]),
    }
    write_manifests(originals, tmp_path)
    for name, original in originals.items():
        # JSON converts tuples to lists, but otherwise every field must survive.
        assert load_manifest(tmp_path / name / 'provenance.json') == json.loads(json.dumps(original))
    store = json.loads((tmp_path / 'provenance.json').read_text())
    assert list(store['cohorts'].values()) == [events]
    assert len(store['records']) >= 1
    assert '35' not in (tmp_path / 'track-fitting/provenance.json').read_text()


def test_missing_and_cyclic_references_fail(tmp_path):
    path = tmp_path / 'manifest.json'
    path.write_text(json.dumps(dict(provenance_file='store.json', manifest={'$ref': 'missing'})))
    store = tmp_path / 'store.json'
    store.write_text(json.dumps(dict(schema_version=1, cohorts={}, records={})))
    with pytest.raises(ValueError, match='Missing'):
        load_manifest(path)
    store.write_text(json.dumps(dict(schema_version=1, cohorts={}, records={'missing': {'$ref': 'missing'}})))
    with pytest.raises(ValueError, match='Cyclic'):
        load_manifest(path)


def test_legacy_manifest_and_noncontiguous_remap_are_preserved(tmp_path):
    original = dict(models=[], event_id_remap={'3': 45, '7': 50})
    path = tmp_path / 'old.json'
    path.write_text(json.dumps(original))
    assert load_manifest(path) == original
    write_manifests({'study': original}, tmp_path)
    assert load_manifest(tmp_path / 'study/provenance.json') == original


def test_updating_one_study_preserves_other_shared_manifests(tmp_path):
    original = dict(evaluated_event_ids=[35, 46], settings={'description': 'shared ' * 50})
    write_manifests({'first': original, 'second': original}, tmp_path)
    updated = dict(evaluated_event_ids=[80, 90], settings={'description': 'new'})
    write_manifests({'first': updated}, tmp_path)
    assert load_manifest(tmp_path / 'first/provenance.json') == updated
    assert load_manifest(tmp_path / 'second/provenance.json') == original


def test_missing_cohort_fails(tmp_path):
    write_manifests({'study': dict(events=[35, 46])}, tmp_path)
    store = tmp_path / 'provenance.json'
    data = json.loads(store.read_text())
    data['cohorts'] = {}
    store.write_text(json.dumps(data))
    with pytest.raises(ValueError, match='Missing provenance cohort'):
        load_manifest(tmp_path / 'study/provenance.json')
