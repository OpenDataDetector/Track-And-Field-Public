import copy
import json
import math
from types import SimpleNamespace

import pytest
import torch
from ml_tracking.experiments.colliderml.model import ColliderMLModel
from ml_tracking.experiments.colliderml.tracking_validation import ActsValidation


def batch():
    inputs = {'sihit_valid': torch.ones((1, 6), dtype=torch.bool)}
    targets = {
        'event_id': torch.tensor([17]),
        'particle_valid': torch.tensor([[True, False]]),
        'particle_sihit_valid': torch.tensor([[[1, 1, 1, 0, 0, 0], [0, 0, 0, 1, 1, 1]]], dtype=torch.bool),
    }
    return inputs, targets


def predictions():
    masks = torch.tensor([[[0.9, 0.9, 0.9, 0.1, 0.1, 0.1], [0.8, 0.8, 0.8, 0.9, 0.9, 0.9]]])
    objects = torch.tensor([[0.9, 0.1]])
    return {
        'final': {
            'flow_valid': {'flow_valid_prob': objects, 'flow_valid': objects >= 0.5},
            'flow_sihit_assignment': {'flow_sihit_valid_prob': masks, 'flow_sihit_valid': masks >= 0.5},
        }
    }


class ToyTracker(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.ones(()))
        self.tasks = []
        self.sorter = None
        self.forward_calls = 0
        self.predictions = predictions()

    def forward(self, inputs):
        self.forward_calls += 1
        return {'final': {'dummy': self.weight * 1}}

    def predict(self, outputs):
        return self.predictions

    def loss(self, outputs, targets):
        return {'final': {'dummy': {'loss': self.weight * 0 + 1}}}, targets


def wrapper(config=None):
    model = ColliderMLModel('test', ToyTracker(), {'initial': 1e-5}, tracking_validation=config)
    model._trainer = SimpleNamespace(
        sanity_checking=False, global_rank=0, world_size=1, current_epoch=0, global_step=10
    )
    logged = {}
    model.log = lambda key, value, **kwargs: logged.update({key: value})
    return model, logged


def test_validation_spools_predictions_without_an_extra_forward_or_target_mutation():
    model, logged = wrapper()
    spooled = []
    inputs, targets = batch()
    original_targets = copy.deepcopy(targets)
    original_masks = model.model.predictions['final']['flow_sihit_assignment']['flow_sihit_valid'].clone()
    model.on_validation_epoch_start()
    model._acts_validation = SimpleNamespace(add_batch=lambda *args: spooled.append(args))
    model.validation_step((inputs, targets), 0)
    assert model.model.forward_calls == 1
    assert len(spooled) == 1
    assert not any(key.startswith('val/tracking_diagnostic') or '/diagnostic/' in key for key in logged)
    assert all(torch.equal(value, targets[key]) for key, value in original_targets.items())
    assert torch.equal(original_masks, model.model.predictions['final']['flow_sihit_assignment']['flow_sihit_valid'])


def test_acts_cadence_sanity_skip_and_logged_counts(monkeypatch, tmp_path):
    created = []

    class FakeActs:
        def __init__(self, *args):
            created.append(self)
            self.batches = 0

        def add_batch(self, *args):
            self.batches += 1

        def write_rank(self, metadata):
            assert metadata['global_step'] == 10

        def evaluate(self):
            counts = {
                'trackeff_vs_eta': {'accepted': 1, 'total': 2},
                'fakeRatio_vs_phi': {'accepted': 1, 'total': 3},
                'duplicationRatio_vs_phi': {'accepted': 0, 'total': 3},
            }
            return {'counts': {'kf': counts, 'kf[physics]@tight': counts}, 'seconds': 2}

    monkeypatch.setattr('ml_tracking.experiments.colliderml.model.ActsValidation', FakeActs)
    config = dict(
        raw_dir=str(tmp_path),
        output_dir=str(tmp_path),
        repo_dir=str(tmp_path),
        eval_python='python',
        every_n_validations=2,
    )
    model, logged = wrapper(config)
    model.trainer.sanity_checking = True
    model.on_validation_epoch_start()
    assert not created
    model.trainer.sanity_checking = False
    for iteration in range(3):
        model.on_validation_epoch_start()
        model.validation_step(batch(), 0)
        model.on_validation_epoch_end()
        assert len(created) == (1 if iteration < 2 else 2)
        if iteration == 1:
            assert logged['val/acts/evaluated'] == 0
            assert math.isnan(logged['val/acts/kf/efficiency'])
            assert math.isnan(logged['val/acts/kf[physics]@tight/efficiency'])
    assert logged['val/acts/kf/efficiency'] == 0.5
    assert logged['val/acts/kf/fake_rate'] == 1 / 3
    checkpoint = {}
    model.on_save_checkpoint(checkpoint)
    model._tracking_calls = 0
    model.on_load_checkpoint(checkpoint)
    assert model._tracking_calls == 3


def test_dedicated_sorter_restores_hit_order():
    model, _ = wrapper()
    model.model.sorter = SimpleNamespace(input_sort_field='phi')
    inputs, targets = batch()
    inputs['sihit_phi'] = torch.tensor([[5, 0, 3, 1, 4, 2]])
    pred = predictions()
    indices = inputs['sihit_phi'].argsort(-1).unsqueeze(1).expand(1, 2, 6)
    pred['final']['flow_sihit_assignment'] = {
        key: value.gather(-1, indices) for key, value in pred['final']['flow_sihit_assignment'].items()
    }
    spooled = []
    model._acts_validation = SimpleNamespace(add_batch=lambda predictions, *args: spooled.append(predictions))
    model.tracking_step(pred, inputs, targets, 0)
    restored = spooled[0]['final']['flow_sihit_assignment']
    expected = predictions()['final']['flow_sihit_assignment']
    assert all(torch.equal(restored[key], expected[key]) for key in expected)


@pytest.mark.parametrize('conflict', [False, True])
@pytest.mark.parametrize('keep_artifacts', [False, True])
def test_distributed_canonical_merge_and_cpu_worker(monkeypatch, tmp_path, conflict, keep_artifacts):
    from tracking_core.schema import read_predictions

    raw = tmp_path / 'raw'
    raw.mkdir()
    (raw / 'event_mapping.json').write_text(json.dumps({'0': 17}))
    config = dict(
        raw_dir=str(raw), repo_dir=str(tmp_path), eval_python='python', max_events=1, keep_artifacts=keep_artifacts
    )
    collectors = [ActsValidation(config, tmp_path / 'run', rank, 2) for rank in range(2)]
    for rank, collector in enumerate(collectors):
        pred = predictions()
        if rank == 1 and conflict:
            pred['final']['flow_valid']['flow_valid_prob'].zero_()
        inputs, targets = batch()
        collector.add_batch(pred, inputs, targets)
        collector.write_rank({'rank': rank})
    calls = []

    def run(command, **kwargs):
        calls.append(command)
        assert '--combined' in command and kwargs['env']['CUDA_VISIBLE_DEVICES'] == ''
        assert command[1:3] == ['-m', 'ml_tracking.experiments.colliderml.pilot.score.prediction_run']
        assert command[command.index('--min-measurements') + 1] == '7'
        assert '--selections' not in command
        assert '--no-working-points' not in command and '--report' not in command
        path = command[command.index('--predictions') + 1]
        frame, _ = read_predictions(path)
        assert len(frame) == 6  # duplicated sampler event counted once
        output = tmp_path / 'run/evaluation'
        output.mkdir()
        (output / 'histograms.pkl').touch()
        (output / 'summary.json').write_text(json.dumps({'inclusive_metrics': {'input': {}}, 'events': [17]}))

    monkeypatch.setattr('ml_tracking.experiments.colliderml.tracking_validation.subprocess.run', run)
    if conflict:
        with pytest.raises(ValueError, match='conflicting hit assignments'):
            collectors[0].evaluate()
        assert not calls
    else:
        assert collectors[0].evaluate()['events'] == [17]
        assert len(calls) == 1
        assert (tmp_path / 'run/predictions').exists() == keep_artifacts
        assert (tmp_path / 'run/rank-0').exists() == keep_artifacts
        assert (tmp_path / 'run/evaluation/histograms.pkl').exists() == keep_artifacts
        assert (tmp_path / 'run/evaluation/summary.json').exists()


def test_distributed_merge_keeps_shared_hits(monkeypatch, tmp_path):
    from tracking_core.schema import read_predictions

    (tmp_path / 'event_mapping.json').write_text(json.dumps({'0': 17}))
    config = dict(raw_dir=str(tmp_path), repo_dir=str(tmp_path), eval_python='python', keep_artifacts=True)
    collectors = [ActsValidation(config, tmp_path / 'run', rank, 2) for rank in range(2)]
    for rank, collector in enumerate(collectors):
        pred = predictions()
        pred['final']['flow_valid']['flow_valid_prob'][0, 1] = 0.9  # both queries valid: hits 0-2 are on both
        collector.add_batch(pred, *batch())
        collector.write_rank({'rank': rank})
    merged = []

    def run(command, **kwargs):
        merged.append(read_predictions(command[command.index('--predictions') + 1])[0])
        output = tmp_path / 'run/evaluation'
        output.mkdir()
        (output / 'summary.json').write_text(json.dumps({'inclusive_metrics': {'input': {}}, 'events': [17]}))

    monkeypatch.setattr('ml_tracking.experiments.colliderml.tracking_validation.subprocess.run', run)
    collectors[0].evaluate()
    frame = merged[0]
    assert sorted(zip(frame['hit_id'], frame['predicted_track_id'], strict=True)) == [
        (0, 0),
        (0, 1),
        (1, 0),
        (1, 1),
        (2, 0),
        (2, 1),
        (3, 1),
        (4, 1),
        (5, 1),
    ]


def test_default_object_threshold_accepts_point_four(tmp_path):
    from tracking_core.schema import read_predictions

    (tmp_path / 'event_mapping.json').write_text(json.dumps({'0': 17}))
    collector = ActsValidation({'raw_dir': str(tmp_path)}, tmp_path / 'run', 0, 1)
    pred = predictions()
    pred['final']['flow_valid']['flow_valid_prob'][0, 0] = 0.4
    collector.add_batch(pred, *batch())
    collector.write_rank({})
    frame, _ = read_predictions(tmp_path / 'run/rank-0')
    assert (frame['predicted_track_id'] >= 0).sum() == 3


def test_lightning_evaluator_options_can_override_defaults(tmp_path):
    (tmp_path / 'event_mapping.json').write_text(json.dumps({'0': 17}))
    collector = ActsValidation(
        dict(
            raw_dir=str(tmp_path),
            repo_dir=str(tmp_path),
            eval_python='python',
            min_measurements=9,
            working_points=False,
            threads=2,
            report=True,
        ),
        tmp_path / 'run',
        0,
        1,
    )
    command = collector.command(tmp_path / 'pred', tmp_path / 'out')
    assert command[command.index('--min-measurements') + 1] == '9'
    assert command[command.index('--threads') + 1] == '2'
    assert '--report' in command and '--no-working-points' in command
