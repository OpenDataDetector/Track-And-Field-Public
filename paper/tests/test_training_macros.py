import json
from pathlib import Path

import pytest
from figscripts.figures.training_macros import training_macros
from figscripts.utils import plans


@pytest.mark.parametrize('second_count', [80000, 10000])
def test_shared_training_count_checks_every_selected_model(second_count):
    data = {
        'models': [
            {'label': 'GNN', 'artifact_id': 'gnn', 'checkpoint_sha256': 'a'},
            {'label': 'MaskFormer', 'artifact_id': 'mask', 'checkpoint_sha256': 'b'},
        ]
    }
    requirements = {
        'models': [
            {'source_label': 'GNN', 'tag': 'NewGNN'},
            {'source_label': 'MaskFormer', 'tag': 'MaskFormer'},
            {'source_label': 'Published tracks', 'tag': 'Published', 'family': 'reference'},
        ]
    }
    registry = {
        'artifacts': {
            'gnn': {'sha256': 'a', 'training': {'global_step': 10, 'data_split': {'train': 80000}}},
            'mask': {'sha256': 'b', 'training': {'global_step': 20, 'training_events': second_count}},
        }
    }
    if second_count != 80000:
        with pytest.raises(AssertionError, match='Training event counts differ'):
            training_macros(data, requirements, registry)
    else:
        text = training_macros(data, requirements, registry)
        assert r'\newcommand{\NumTrainEventsFullPileup}{80{,}000}' in text


def test_shared_training_count_requires_a_trained_model():
    with pytest.raises(AssertionError, match='No training event counts'):
        training_macros({'models': []}, {'models': []}, {'artifacts': {}})


def test_ladder_validation_count_comes_from_preparation_definition(tmp_path, monkeypatch):
    module = tmp_path / 'pilot/data/pileup_ladder.py'
    module.parent.mkdir(parents=True)
    module.write_text(
        "raise RuntimeError('Must read without importing')\nCOHORT = {'train': 10000, 'validation': 256}\n"
    )
    monkeypatch.setattr(plans, 'COLLIDERML', tmp_path)
    data = {'models': [{'label': 'Model', 'artifact_id': 'test', 'checkpoint_sha256': 'a'}]}
    requirements = {'models': [{'source_label': 'Model', 'tag': 'Test'}]}
    registry = {
        'artifacts': {
            'test': {'sha256': 'a', 'training': {'global_step': 10, 'training_events': 80000, 'validation_events': 128}}
        }
    }
    text = training_macros(data, requirements, registry)
    assert r'\newcommand{\NumValidationEventsPileupLadder}{256}' in text
    assert r'\newcommand{\TestValidationEvents}{128}' in text


def test_training_values_come_from_verified_checkpoint_inventory():
    data = {'models': [{'label': 'Model', 'artifact_id': 'checkpoint.test', 'checkpoint_sha256': 'abc'}]}
    requirements = {'models': [{'source_label': 'Model', 'tag': 'Test'}]}
    registry = {
        'artifacts': {
            'checkpoint.test': {
                'sha256': 'abc',
                'training': {'global_step': 12345, 'data_split': {'train': 8000, 'validation': 1000, 'test': 500}},
            }
        }
    }
    text = training_macros(data, requirements, registry)
    assert r'\newcommand{\TestTrainSteps}{12{,}345}' in text
    assert r'\newcommand{\TestTrainEvents}{8{,}000}' in text
    assert r'\newcommand{\TestValidationEvents}{1{,}000}' in text
    registry['artifacts']['checkpoint.test']['sha256'] = 'different'
    with pytest.raises(ValueError, match='hash'):
        training_macros(data, requirements, registry)


def test_missing_training_metadata_fails_instead_of_guessing_from_label():
    data = {'models': [{'label': 'Model, step 100'}]}
    requirements = {'models': [{'source_label': 'Model, step 100', 'tag': 'Test'}]}
    with pytest.raises(ValueError, match='Missing training'):
        training_macros(data, requirements, {'artifacts': {}})


def test_compute_metadata_is_optional_and_preserves_hardware_and_precision():
    data = {'models': [{'label': 'Model', 'artifact_id': 'checkpoint.test', 'checkpoint_sha256': 'abc'}]}
    requirements = {'models': [{'source_label': 'Model', 'tag': 'NewGNN'}]}
    training = {'global_step': 100, 'training_events': 80}
    registry = {'artifacts': {'checkpoint.test': {'sha256': 'abc', 'training': training}}}
    assert 'TrainGPU' not in training_macros(data, requirements, registry)
    training['compute'] = {'gpu_hours': 268.47140466951254, 'gpu_count': 1, 'gpu_model': 'NVIDIA H100 NVL'}
    text = training_macros(data, requirements, registry)
    assert r'\newcommand{\AcornTrainGPUHours}{268.5}' in text
    assert r'\newcommand{\AcornTrainGPUCount}{1}' in text
    assert r'\newcommand{\AcornTrainGPUModel}{NVIDIA H100 NVL}' in text


@pytest.mark.parametrize('hours', [-1, float('nan'), float('inf')])
def test_invalid_compute_hours_fail(hours):
    data = {'models': [{'label': 'Model', 'artifact_id': 'checkpoint.test', 'checkpoint_sha256': 'abc'}]}
    requirements = {'models': [{'source_label': 'Model', 'tag': 'Test'}]}
    registry = {
        'artifacts': {
            'checkpoint.test': {
                'sha256': 'abc',
                'training': {
                    'global_step': 100,
                    'training_events': 80,
                    'compute': {'gpu_hours': hours, 'gpu_count': 1, 'gpu_model': 'H100'},
                },
            }
        }
    }
    with pytest.raises(ValueError, match='GPU-hours'):
        training_macros(data, requirements, registry)


def test_registered_gnn_compute_matches_selected_checkpoint_evidence():
    root = Path(__file__).resolve().parents[2]
    registry = json.loads((root / 'models/manifest.json').read_text())
    evidence = json.loads((root / 'paper/results/training-compute.json').read_text())
    for identity, record in evidence['checkpoints'].items():
        entry = registry['artifacts'][identity]
        training = entry['training']
        compute = training['compute']
        row = record['validation_history']
        assert row['trainer/global_step'] + 1 == training['global_step']
        assert record['run_records'] == [{'runtime': 0, 'starting_step': 0, 'run_id': training['run_id']}]
        assert compute['elapsed_seconds'] == row['_runtime']
        assert compute['gpu_hours'] == pytest.approx(row['_runtime'] * compute['gpu_count'] / 3600)
        assert compute['gpu_model'] == record['hardware_metadata']['gpu']
        data = {'models': [{'label': 'GNN', 'artifact_id': identity, 'checkpoint_sha256': entry['sha256']}]}
        text = training_macros(data, {'models': [{'source_label': 'GNN', 'tag': 'NewGNN'}]}, registry)
        assert rf'\newcommand{{\AcornTrainGPUHours}}{{{compute["gpu_hours"]:.1f}}}' in text
