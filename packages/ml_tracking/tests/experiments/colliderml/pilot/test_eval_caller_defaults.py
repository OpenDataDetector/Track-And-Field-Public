"""Evaluation callers inherit the physics defaults and preserve explicit overrides."""

from types import SimpleNamespace

from ml_tracking.experiments.colliderml.pilot.score import mask_ladder, prediction_run
from ml_tracking.experiments.colliderml.pilot.train.lightning_fresh import acts_config


def test_ladder_runs_all_selections_without_pdf(tmp_path, monkeypatch):
    args = mask_ladder.parser().parse_args(['--runs', 'run', '--out', str(tmp_path)])
    assert args.acts_min_measurements == [7]
    calls = []

    def run(command, **kwargs):
        options = prediction_run.parser().parse_args([str(value) for value in command])
        calls.append(options)
        assert options.min_measurements == 7
        assert options.selections == ['physics', 'physics_hs', 'technical']
        assert options.working_points and not options.report
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(mask_ladder.process, 'eval_python', lambda module, *args: list(args))
    monkeypatch.setattr(mask_ladder.subprocess, 'run', run)
    mask_ladder.run_acts('arm', tmp_path / 'pred', tmp_path / 'raw', 2, tmp_path, args.acts_min_measurements[0])
    assert len(calls) == 1


def test_pilot_lightning_config_defaults_and_overrides(tmp_path):
    config = acts_config({}, tmp_path / 'raw', tmp_path / 'out', 128)
    assert config['min_measurements'] == 7
    assert config['object_threshold'] == 0.3
    assert config['max_events'] == 128
    assert config.get('working_points', True)
    assert not config.get('report', False)
    assert not config.get('keep_artifacts', False)
    config = acts_config(
        {
            'acts_min_measurements': 9,
            'acts_working_points': False,
            'acts_threads': 2,
            'acts_keep_artifacts': True,
            'acts_report': True,
        },
        tmp_path / 'raw',
        tmp_path / 'out',
        2,
    )
    assert config['min_measurements'] == 9
    assert config['working_points'] is False
    assert config['threads'] == 2
    assert config['keep_artifacts'] and config['report']
