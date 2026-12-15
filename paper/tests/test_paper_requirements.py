import copy

import pytest
from figscripts.utils import paper_requirements as contract


def synthetic_snapshot(requirements):
    models = []
    for spec in requirements['models']:
        histograms, rates = contract.model_requirements(requirements, spec)
        models.append(
            {
                'label': spec['source_label'],
                'report': '/trusted/report',
                'summary_sha256': 'abc',
                'fake_rate_matching': requirements.get('fake_rate_matching', 'target_particles'),
                'histograms': {
                    key: {'edges': [0, 1], 'accepted': [1], 'total': [2], 'y': [0.5], 'error': [0.3535533905932738]}
                    for key in histograms
                },
                'rates': {
                    key: {metric: {'accepted': 1, 'total': 2} for metric in metrics} for key, metrics in rates.items()
                },
                'track_stats': {
                    'per_event': [{'event_id': 3, 'n_prototracks': 4, 'unused': 99}],
                    'proto_measurements': {'total': {'7': 4}},
                },
            }
        )
    return {'events': [3], 'models': models, 'quality_coordinates': requirements['quality']['coordinate']}


def test_yaml_selects_only_requested_data_and_keeps_provenance():
    requirements = contract.load_requirements()
    data = synthetic_snapshot(requirements)
    data['models'][0]['histograms']['unused'] = {'values': [99]}
    data['models'].append({'label': 'Unused model'})
    selected = contract.select_snapshot(data, requirements)
    assert len(selected['models']) == 6
    assert sum(len(m['histograms']) for m in selected['models']) == 76
    assert 'proto[physics_hs]@tight/trackeff_vs_pT' in selected['models'][1]['histograms']
    assert selected['models'][0]['summary_sha256'] == 'abc'
    assert selected['models'][0]['track_stats']['per_event'] == [{'event_id': 3, 'n_prototracks': 4}]
    assert selected['requirements']['id'] == requirements['snapshot_id']
    assert 'unused' in data['models'][0]['histograms']


@pytest.mark.parametrize('missing', ['model', 'histogram', 'rate', 'event_field'])
def test_missing_paper_data_is_an_error(missing):
    requirements = contract.load_requirements()
    data = synthetic_snapshot(requirements)
    model = data['models'][0]
    if missing == 'model':
        data['models'].pop(0)
    elif missing == 'histogram':
        model['histograms'].pop(next(iter(model['histograms'])))
    elif missing == 'rate':
        model['rates'].pop(next(iter(model['rates'])))
    else:
        model['track_stats']['per_event'][0].pop('n_prototracks')
    with pytest.raises(ValueError, match='Missing'):
        contract.select_snapshot(data, requirements)


def test_changed_yaml_invalidates_an_existing_snapshot():
    requirements = contract.load_requirements()
    selected = contract.select_snapshot(synthetic_snapshot(requirements), requirements)
    changed = copy.deepcopy(requirements)
    changed['models'][0]['label'] = 'Updated label'
    with pytest.raises(ValueError, match='requirements'):
        contract.validate_snapshot(selected, changed)


def test_measurement_contract_preserves_counts_and_checks_population():
    requirements = contract.load_requirements()
    requirements['measurements'] = {'role': 'detailed', 'group': 'total'}
    data = synthetic_snapshot(requirements)
    for model in data['models']:
        model['track_stats']['proto_measurements'] = {'total': {'7': 1, '9': 3}, 'pixel': {'1': 4}}
    selected = contract.select_snapshot(data, requirements)
    assert selected['models'][0]['track_stats']['proto_measurements'] == {'total': {'7': 1, '9': 3}}
    assert 'proto_measurements' not in selected['models'][1]['track_stats']
    data['models'][0]['track_stats']['proto_measurements']['total']['7'] = 2
    with pytest.raises(ValueError, match='measurement.*count'):
        contract.select_snapshot(data, requirements)


def test_measurement_contract_rejects_missing_counts():
    requirements = contract.load_requirements()
    requirements['measurements'] = {'role': 'detailed', 'group': 'total'}
    data = synthetic_snapshot(requirements)
    for model in data['models']:
        model['track_stats'].pop('proto_measurements')
    with pytest.raises(ValueError, match='Missing'):
        contract.select_snapshot(data, requirements)


def test_quality_and_length_projection_preserves_existing_counts():
    import json

    requirements = contract.load_requirements()
    old_requirements = copy.deepcopy(requirements)
    old_requirements.pop('measurements')
    old_requirements['quality']['histograms'] = {m: f'{m}_vs_eta' for m in ('completeness', 'purity')}
    previous = contract.select_snapshot(synthetic_snapshot(old_requirements), old_requirements)
    extended = copy.deepcopy(previous)
    for model in extended['models']:
        for metric in ('completeness', 'purity'):
            model['histograms'][f'proto[physics]/{metric}_vs_pT'] = {'edges': [0.5, 100], 'y': [0.8], 'error': [0.01]}
        model['track_stats']['proto_measurements'] = {'total': {'7': 4}}
    data = contract.select_snapshot(extended, requirements)
    for model, old in zip(data['models'], previous['models'], strict=True):
        assert model['label'] == old['label']
        assert model['rates'] == old['rates']
        assert model['track_stats']['per_event'] == old['track_stats']['per_event']
        for key, histogram in model['histograms'].items():
            if 'completeness' in key or 'purity' in key:
                assert key.endswith('_vs_pT')
                assert histogram['edges'][0] == 0.5 and histogram['edges'][-1] == 100
            else:
                assert json.dumps(histogram, sort_keys=True) == json.dumps(old['histograms'][key], sort_keys=True)


def test_quality_coordinate_requirement_rejects_incompatible_data():
    requirements = contract.load_requirements()
    data = synthetic_snapshot(requirements)
    data['quality_coordinates'] = 'seed' if requirements['quality']['coordinate'] == 'truth' else 'truth'
    with pytest.raises(ValueError, match='coordinate'):
        contract.select_snapshot(data, requirements)


def test_fake_matching_requirement_rejects_legacy_counts():
    requirements = contract.load_requirements()
    requirements['fake_rate_matching'] = 'all_particles'
    data = synthetic_snapshot(requirements)
    for model in data['models']:
        model.pop('fake_rate_matching')
    with pytest.raises(ValueError, match='fake-rate'):
        contract.select_snapshot(data, requirements)
    for model in data['models']:
        model['fake_rate_matching'] = 'all_particles'
    contract.select_snapshot(data, requirements)


def test_invalid_or_duplicate_yaml_model_is_rejected(tmp_path):
    import yaml

    path = tmp_path / 'requirements.yaml'
    path.write_text('schema_version: 99\n')
    with pytest.raises(ValueError, match='schema'):
        contract.load_requirements(path)
    requirements = contract.load_requirements()
    requirements['models'].append(requirements['models'][0])
    path.write_text(yaml.safe_dump(requirements))
    with pytest.raises(ValueError, match='Duplicate'):
        contract.load_requirements(path)


def test_committed_snapshot_matches_yaml_and_has_no_unused_data():
    import hashlib
    import json

    from figscripts.utils.report_data import load_snapshot

    requirements = contract.load_requirements()
    directory = contract.DEFAULT_PATH.parent
    snapshot = directory / 'counts.json.zst'
    data = load_snapshot(snapshot)
    provenance = json.loads((directory / 'counts.provenance.json').read_text())
    assert provenance['snapshot']['sha256'] == hashlib.sha256(snapshot.read_bytes()).hexdigest()
    assert provenance['snapshot']['size_bytes'] == snapshot.stat().st_size
    contract.validate_snapshot(data, requirements)
    assert [m['label'] for m in data['models']] == [m['source_label'] for m in requirements['models']]
    for model, spec in zip(data['models'], requirements['models'], strict=True):
        histograms, rates = contract.model_requirements(requirements, spec, controls=True)
        assert set(model['histograms']) == set(histograms)
        assert set(model['rates']) == set(rates)
        for key, metrics in rates.items():
            assert set(model['rates'][key]) == set(metrics)
        assert model['track_stats'] == {}


def test_current_inputs_match_registered_artifacts_and_use_consistent_evaluation():
    import json

    from figscripts.utils.provenance import load_manifest
    from figscripts.utils.report_data import load_snapshot
    from figscripts.utils.training_labels import format_training_label, training_label

    root = contract.PAPER_ROOT.parents[0]
    directory = contract.DEFAULT_PATH.parent
    registry = json.loads((root / 'models/manifest.json').read_text())['artifacts']
    manifest = load_manifest(directory / 'provenance.json')
    audit = json.loads((directory / 'artifacts.json').read_text())
    snapshot = load_snapshot(directory / 'counts.json.zst')
    assert snapshot['quality_coordinates'] == 'truth'
    for model in manifest['models']:
        assert model['checkpoint_sha256'] == registry[model['artifact_id']]['sha256']
        training = registry[model['artifact_id']]['training']
        events = training['data_split']['train'] if 'data_split' in training else training['training_events']
        expected = format_training_label('', training['global_step'], events).split('\n')[1]
        assert training_label(model['label']).split('\n')[1] == expected
    for identity, entry in audit['evaluated_artifacts'].items():
        # artifacts.json records the bytes that were evaluated: for a released file whose site paths were replaced
        # by variables these are the manifest's original_sha256 / original_size_bytes
        for field in ('sha256', 'size_bytes'):
            assert entry[field] == registry[identity].get(f'original_{field}', registry[identity][field])
        assert entry['release']['tag'] == registry[identity]['original_release']
        assert entry['release']['asset'] == registry[identity]['asset']
    for model in snapshot['models']:
        assert model['quality_coordinates'] == 'truth'
        if model['label'] == 'Published tracks':
            assert 'artifact_id' not in model and model['family'] == 'reference'
    for entry in audit['module_map_plot_artifacts'].values():
        assert entry['sha256'] == registry[entry['artifact_id']]['sha256']
