import boost_histogram as bh
import numpy as np
import pytest
from figscripts.utils.report_snapshot import histogram_data


def test_ratio_preserves_counts_and_empty_bins():
    total = bh.Histogram(bh.axis.Regular(2, 0, 2))
    accepted = total.copy()
    total.view()[...] = [4, 0]
    accepted.view()[...] = [3, 0]
    d = histogram_data({'accepted': accepted, 'total': total})
    assert d['accepted'] == [3, 0]
    assert d['total'] == [4, 0]
    assert d['y'][0] == 0.75
    assert np.isnan(d['y'][1])


def test_profile_uses_standard_error_and_masks_empty():
    h = bh.Histogram(bh.axis.Regular(2, 0, 2), storage=bh.storage.Mean())
    h.fill([0.5, 0.5], sample=[2.0, 4.0])
    d = histogram_data(h)
    assert d['y'][0] == 3
    assert d['error'][0] == 1
    assert np.isnan(d['y'][1])


def test_snapshot_export_keeps_reference_and_source_hashes(tmp_path, monkeypatch):
    import hashlib

    from figscripts.utils import report_snapshot
    from test_report_extraction import synthetic_report

    record, bundle = synthetic_report()
    record.update(
        events=[1, 2],
        num_events=2,
        selections={},
        working_points={},
        default_working_point='very_loose',
        pt_min_gev=1,
        eta_max=3,
        min_measurements=7,
        track_stats={'input': {'per_event': []}, 'reference': {'per_event': []}},
    )
    monkeypatch.setattr(report_snapshot.summary, 'load', lambda path: record)
    monkeypatch.setattr(report_snapshot.summary, 'load_bundle', lambda path: bundle)
    (tmp_path / 'summary.json').write_text('{}')
    data = report_snapshot.extract(
        {'models': [{'label': 'Example', 'report': str(tmp_path), 'artifact_id': 'checkpoint.example'}]}
    )
    assert data['events'] == [1, 2]
    assert [m['label'] for m in data['models']] == ['Example', 'Published tracks']
    assert data['models'][0]['summary_sha256'] == hashlib.sha256(b'{}').hexdigest()
    assert data['models'][1]['histograms']['proto[physics]@very_loose/trackeff_vs_eta']['accepted'] == [2, 4, 1, 0]
    assert 'artifact_id' not in data['models'][1]
    assert data['models'][1]['family'] == 'reference'
    record['provenance'] = bundle['provenance'] = {'fake_rate_matching': 'all_particles'}
    data = report_snapshot.extract({'models': [{'label': 'Example', 'report': str(tmp_path)}]})
    assert all(m['fake_rate_matching'] == 'all_particles' for m in data['models'])
    record.pop('pt_min_gev')
    with pytest.raises(ValueError, match='metadata'):
        report_snapshot.extract({'models': [{'label': 'Example', 'report': str(tmp_path)}]})


@pytest.mark.parametrize('coordinate', ['seed', 'truth'])
@pytest.mark.parametrize('measurements', [False, True])
def test_bundle_export_and_snapshot_projection_use_the_same_yaml(tmp_path, monkeypatch, coordinate, measurements):
    from figscripts.utils import paper_requirements as contract
    from figscripts.utils import report_snapshot
    from test_report_extraction import synthetic_report

    requirements = contract.load_requirements()
    requirements['quality']['coordinate'] = coordinate
    requirements['models'] = [requirements['models'][0], requirements['models'][-1]]
    for section in requirements['rates'].values():
        section['working_points'] = ['very_loose', 'tight']
    record, bundle = synthetic_report()
    bundle['provenance'] = {'quality_coordinates': coordinate, 'fake_rate_matching': 'all_particles'}
    record['provenance'] = {'fake_rate_matching': 'all_particles'}
    for levels in bundle['hists'].values():
        for histogram in requirements['quality']['histograms'].values():
            profile = bh.Histogram(bh.axis.Regular(4, 0, 4), storage=bh.storage.Mean())
            profile.fill([0.5, 0.5], sample=[0.5, 0.75])
            levels['proto[physics]@very_loose'][histogram] = profile
    rows = [{'event_id': 1, 'n_prototracks': 2, 'unused': 100}, {'event_id': 2, 'n_prototracks': 3, 'unused': 100}]
    record.update(
        events=[1, 2],
        num_events=2,
        selections={},
        working_points={},
        default_working_point='very_loose',
        pt_min_gev=1,
        eta_max=3,
        min_measurements=7,
        track_stats={'input': {'per_event': rows}, 'reference': {'per_event': rows}},
    )
    if measurements:
        requirements['measurements'] = {'role': 'detailed', 'group': 'total'}
        for stats in record['track_stats'].values():
            stats['proto_measurements'] = {'total': {'7': 2, '11': 3}}
    else:
        requirements.pop('measurements', None)
    loaded = []

    def load(path):
        if isinstance(path, dict):
            return path
        loaded.append(path)
        assert path == str(tmp_path)
        return record

    monkeypatch.setattr(report_snapshot.summary, 'load', load)
    monkeypatch.setattr(report_snapshot.summary, 'load_bundle', lambda path: bundle)
    (tmp_path / 'summary.json').write_text('{}')
    model = {'label': requirements['models'][0]['source_label'], 'report': str(tmp_path)}
    manifest = {'models': [model, {'label': 'Unused model', 'report': '/must/not/be/read'}]}
    exported = report_snapshot.extract(manifest, requirements)
    assert exported['quality_coordinates'] == coordinate
    assert loaded == [str(tmp_path)]
    # Explicit @very_loose and default-level keys identify the same input.
    broad = report_snapshot.extract({'models': [model]})
    projected = contract.select_snapshot(broad, requirements)
    import json

    assert json.dumps(exported, sort_keys=True) == json.dumps(projected, sort_keys=True)
    requirements['quality']['coordinate'] = 'seed' if coordinate == 'truth' else 'truth'
    with pytest.raises(ValueError, match='coordinate'):
        report_snapshot.extract(manifest, requirements)
    requirements['quality']['coordinate'] = coordinate
    record['provenance'] = {
        'quality_coordinates': 'seed' if coordinate == 'truth' else 'truth',
        'fake_rate_matching': 'all_particles',
    }
    with pytest.raises(ValueError, match='Summary/bundle'):
        report_snapshot.extract(manifest, requirements)
    record['provenance'] = {'fake_rate_matching': 'all_particles'}
    bundle['hists']['input']['proto[physics]@tight'].pop('trackeff_vs_eta')
    with pytest.raises(ValueError, match='Missing histogram'):
        report_snapshot.extract(manifest, requirements)


def test_replacing_a_model_from_an_input_only_report_keeps_other_entries(tmp_path, monkeypatch):
    import copy
    from pathlib import Path

    from figscripts.utils import paper_requirements as contract
    from figscripts.utils import report_snapshot
    from test_report_extraction import synthetic_report

    requirements = contract.load_requirements()
    requirements['models'] = [requirements['models'][0], requirements['models'][-1]]
    requirements.pop('measurements', None)
    for section in requirements['rates'].values():
        section['working_points'] = ['very_loose', 'tight']
    record, bundle = synthetic_report()
    for levels in bundle['hists'].values():
        for histogram in requirements['quality']['histograms'].values():
            profile = bh.Histogram(bh.axis.Regular(4, 0, 4), storage=bh.storage.Mean())
            profile.fill([0.5, 0.5], sample=[0.5, 0.75])
            levels['proto[physics]@very_loose'][histogram] = profile
    provenance = {'quality_coordinates': requirements['quality']['coordinate'], 'fake_rate_matching': 'all_particles'}
    bundle['provenance'] = record['provenance'] = provenance
    rows = [{'event_id': 1, 'n_prototracks': 2}, {'event_id': 2, 'n_prototracks': 3}]
    record.update(
        events=[1, 2],
        num_events=2,
        selections={},
        working_points={},
        default_working_point='very_loose',
        pt_min_gev=1,
        eta_max=3,
        min_measurements=7,
        track_stats={'input': {'per_event': rows}, 'reference': {'per_event': rows}},
    )
    # The new report: the old reference counts as its input sample, and no reference sample.
    fresh_record, fresh_bundle = copy.deepcopy(record), copy.deepcopy(bundle)
    for container in (fresh_record['inclusive_metrics'], fresh_record['prefit_classification'], fresh_bundle['hists']):
        container['input'] = container.pop('reference')
    fresh_record['track_stats'].pop('reference')
    reports = {str(tmp_path / 'old'): (record, bundle), str(tmp_path / 'new'): (fresh_record, fresh_bundle)}
    monkeypatch.setattr(
        report_snapshot.summary, 'load', lambda path: path if isinstance(path, dict) else reports[str(path)][0]
    )
    monkeypatch.setattr(report_snapshot.summary, 'load_bundle', lambda path: reports[str(path)][1])
    for path in reports:
        Path(path).mkdir()
        (Path(path) / 'summary.json').write_text('{}')
    label = requirements['models'][0]['source_label']
    base = report_snapshot.extract({'models': [{'label': label, 'report': str(tmp_path / 'old')}]}, requirements)
    manifest = {
        'models': [
            {'label': label, 'report': str(tmp_path / 'new'), 'artifact_id': 'checkpoint.new'},
            {'label': 'Unused model', 'report': '/must/not/be/read'},
        ]
    }
    data = report_snapshot.replace_models(base, manifest, [label], requirements)
    contract.validate_snapshot(data, requirements)
    old, new = base['models'][0], data['models'][0]
    assert new['artifact_id'] == 'checkpoint.new' and new['report'] == str(tmp_path / 'new')
    key = 'proto/technical/tight'
    assert new['rates'][key]['efficiency']['accepted'] == 7 != old['rates'][key]['efficiency']['accepted']
    assert data['models'][1] == base['models'][1]
    assert data['events'] == base['events']
    with pytest.raises(ValueError, match='Not models'):
        report_snapshot.replace_models(base, manifest, ['Published tracks'], requirements)
    with pytest.raises(ValueError, match='Missing manifest'):
        report_snapshot.replace_models(base, {'models': []}, [label], requirements)
    fresh_record['events'] = [2, 1]
    with pytest.raises(ValueError, match='cohort'):
        report_snapshot.replace_models(base, manifest, [label], requirements)
