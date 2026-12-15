import json

import pytest
from ml_tracking.experiments.colliderml.pilot.train.hybrid_contract import experiment_settings


def test_filter_switch_requires_same_events_cuts_and_frozen_filter(tmp_path):
    cache = {
        'scope': 'complete_events',
        'config': {'queries': 256, 'max_hits': None, 'truth_scope': 'standard', 'target_vertices': 1},
        'splits': {'train': [{'event_id': 1}], 'validation': [{'event_id': 2}]},
    }
    source = tmp_path / 'source.json'
    source.write_text(json.dumps(cache))
    calibration = tmp_path / 'filter'
    calibration.mkdir()
    (calibration / 'calibration.json').write_text(json.dumps({'checkpoint_sha256': 'frozen', 'threshold': 0.123}))
    cache['config']['filter_dir'] = str(calibration / 'keep')
    target = tmp_path / 'target.json'
    target.write_text(json.dumps(cache))
    experiment = {
        'source_sha256': 'abc',
        'mode': 'hybrid',
        'cache': str(target),
        'calibration': str(calibration),
        'filter_checkpoint_sha256': 'frozen',
        'filter_threshold': 0.123,
        'schedule': 'cosine',
        'steps': 2000,
        'repair': {'normalize_focal': True, 'safe_reductions': True},
    }
    path = tmp_path / 'experiment.json'
    path.write_text(json.dumps(experiment))
    experiment_settings(path, {'mode': 'hybrid', 'cache': str(source)}, 'abc')
    cache['splits']['train'][0]['event_id'] = 9
    target.write_text(json.dumps(cache))
    with pytest.raises(ValueError, match='event membership'):
        experiment_settings(path, {'mode': 'hybrid', 'cache': str(source)}, 'abc')
