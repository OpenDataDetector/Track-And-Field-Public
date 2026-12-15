"""mltr-evaluate (pilot.score.prediction_run): defaults, batch mode and the W&B upload path, without ACTS."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from ml_tracking.experiments.colliderml.pilot.score import prediction_run as cli


def test_defaults():
    args = cli.parser().parse_args(['--predictions', 'p', '--raw', 'r', '--out', 'o'])
    assert (args.min_measurements, args.working_points, args.num_threads, args.num_events, args.report) == (
        7,
        True,
        4,
        None,
        False,
    )
    assert cli.parser().parse_args(['--no-working-points']).working_points is False
    assert cli.missing_inputs(args) is None
    assert args.selections == ['physics', 'physics_hs', 'technical']


@pytest.mark.parametrize('working_points', ['--working-points', '--no-working-points'])
def test_both_clis_forward_the_same_explicit_evaluation_options(tmp_path, monkeypatch, working_points):
    import importlib.util

    from tracking_core import eval as evaluation

    script = Path(__file__).resolve().parents[6] / 'packages/tracking_core/scripts/run_eval.py'
    spec = importlib.util.spec_from_file_location('standalone_eval', script)
    standalone = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(standalone)
    calls = []

    def dump(*args, **kwargs):
        calls.append(kwargs)
        return kwargs['output_pickle']

    monkeypatch.setattr(evaluation, 'dump_eval_histograms', dump)
    monkeypatch.setattr(cli, 'dump_eval_histograms', dump)
    monkeypatch.setattr('tracking_core.summary.write_summary', lambda *args: None)
    monkeypatch.setattr(
        cli,
        'summarize',
        lambda *args, **kwargs: {
            'events': [],
            'min_measurements': 9,
            'levels': {},
            'inclusive_metrics': {},
            'prefit_classification': {},
        },
    )
    common = [
        '--num-events',
        '6',
        '--num-threads',
        '2',
        '--skip-events',
        '3',
        '--pt-min-gev',
        '.7',
        '--eta-max',
        '2.5',
        '--bfield-tesla',
        '2',
        '--min-measurements',
        '9',
        '--selections',
        'physics_hs',
        working_points,
    ]
    standalone.main(
        [
            '--predictions-dir',
            'pred',
            '--hits-dir',
            'hits',
            '--particles-dir',
            'particles',
            '--geoid-map',
            'map',
            '--odd-json',
            'odd',
            '--output',
            str(tmp_path / 'core.pkl'),
            *common,
        ]
    )
    args = cli.parser().parse_args(
        [
            '--predictions',
            'pred',
            '--hits-dir',
            'hits',
            '--particles-dir',
            'particles',
            '--out',
            str(tmp_path / 'ml'),
            *common,
        ]
    )
    cli.evaluate(args)
    expected = {
        'num_events': 6,
        'num_threads': 2,
        'skip_events': 3,
        'pt_min_gev': 0.7,
        'eta_max': 2.5,
        'bfield_tesla': 2.0,
        'min_measurements': 9,
        'selections': ['physics_hs'],
        'working_points': evaluation.WORKING_POINTS if working_points == '--working-points' else None,
    }
    assert len(calls) == 2
    assert {key: calls[0][key] for key in expected} == {key: calls[1][key] for key in expected} == expected


def test_upload_failure_keeps_evaluation_artifacts(tmp_path, monkeypatch):
    args = cli.parser().parse_args(
        [
            '--predictions',
            'p',
            '--out',
            str(tmp_path),
            '--hits-dir',
            'h',
            '--particles-dir',
            'q',
            '--events',
            '1',
            '--wandb-run',
            'run',
        ]
    )
    saved = {'events': [0], 'min_measurements': 7, 'levels': {}, 'inclusive_metrics': {}, 'prefit_classification': {}}

    def dump(*args, **kwargs):
        kwargs['output_pickle'].write_bytes(b'histograms')
        return kwargs['output_pickle']

    def fail_upload(*args):
        raise RuntimeError('upload unavailable')

    monkeypatch.setattr(cli, 'dump_eval_histograms', dump)
    monkeypatch.setattr(cli, 'summarize', lambda *args, **kwargs: saved)
    monkeypatch.setattr(cli, 'upload', fail_upload)
    with pytest.raises(RuntimeError, match='upload unavailable'):
        cli.evaluate(args)
    assert json.loads((tmp_path / 'summary.json').read_text()) == saved
    assert (tmp_path / 'histograms.pkl').read_bytes() == b'histograms'


def test_fixture_resolves_unspecified_event_count_after_shared_parsing(tmp_path, monkeypatch):
    raw = tmp_path / 'raw'
    raw.mkdir()
    (raw / 'event_mapping.json').write_text(json.dumps({'0': 17, '1': 25, '2': 30}))
    args = cli.parser().parse_args(
        ['--predictions', 'p', '--raw', str(raw), '--out', str(tmp_path / 'out'), '--skip-events', '1']
    )
    calls = []
    monkeypatch.setattr(cli, 'combine', lambda *args: None)
    monkeypatch.setattr(cli, 'dump_eval_histograms', lambda *args, **kwargs: calls.append(kwargs))
    monkeypatch.setattr(
        cli,
        'summarize',
        lambda *args, **kwargs: {
            'events': kwargs['events'],
            'min_measurements': 7,
            'levels': {},
            'inclusive_metrics': {},
            'prefit_classification': {},
        },
    )
    result = cli.evaluate(args)
    assert args.num_events is None
    assert calls[0]['num_events'] == 2 and calls[0]['skip_events'] == 1
    assert calls[0]['event_id_remap'] == {1: 25, 2: 30}
    assert result['events'] == [25, 30]


@pytest.mark.parametrize('problem', ['missing', 'duplicate', 'wrong_event', 'shared', None])
def test_fixture_coverage_before_evaluation(tmp_path, problem):
    import polars as pl
    from tracking_core.schema import RunMeta, read_predictions, write_predictions

    raw = tmp_path / 'raw'
    raw.mkdir()
    (raw / 'event_mapping.json').write_text(json.dumps({'0': 17, '1': 25}))
    assert cli.select_events(raw, 1, 1) == {1: 25}
    with pytest.raises(ValueError, match='range'):
        cli.select_events(raw, 2, 1)
    frame = pl.DataFrame(
        {'event_id': [25, 25], 'hit_id': [0, 1], 'predicted_track_id': [0, -1], 'score': [1.0, 0.0]}
    ).cast({'event_id': pl.UInt64, 'hit_id': pl.UInt64, 'predicted_track_id': pl.Int64, 'score': pl.Float32})
    meta = RunMeta(run_id='test', implementation='test', wrote_at='today', config={})
    write_predictions(frame, raw / 'oracle', meta)
    predictions = tmp_path / 'predictions'
    if problem == 'missing':
        frame = frame.head(1)
    elif problem == 'wrong_event':
        frame = frame.with_columns(pl.lit(17, dtype=pl.UInt64).alias('event_id'))
    elif problem == 'shared':  # hit 0 on tracks 0 and 1: allowed
        frame = pl.concat([frame, frame.head(1).with_columns(pl.lit(1, dtype=pl.Int64).alias('predicted_track_id'))])
    if problem == 'duplicate':  # hit 0 twice on track 0; write_predictions refuses it, so write the files directly
        predictions.mkdir()
        pl.concat([frame, frame.head(1)]).write_parquet(predictions / 'predictions.parquet')
        (predictions / 'meta.json').write_text(json.dumps(vars(meta)))
    else:
        write_predictions(frame, predictions, meta)
    out = tmp_path / 'out'
    out.mkdir()
    args = cli.parser().parse_args(
        ['--predictions', str(predictions), '--combined', '--raw', str(raw), '--out', str(out)]
    )
    if problem in ('missing', 'wrong_event'):
        with pytest.raises((ValueError, RuntimeError)):
            cli.combine(args, {1: 25})
    elif problem == 'duplicate':
        with pytest.raises(RuntimeError, match='repeat an'):
            cli.combine(args, {1: 25})
    else:
        cli.combine(args, {1: 25})
        result, _ = read_predictions(out / 'combined')
        expected = [(0, 0), (1, -1)] + ([(0, 1)] if problem == 'shared' else [])
        assert list(zip(result['hit_id'], result['predicted_track_id'], strict=True)) == expected


@pytest.mark.parametrize(
    'argv,problem',
    [
        (['--raw', 'r', '--out', 'o'], '--predictions and --out'),
        (['--predictions', 'p', '--out', 'o', '--hits-dir', 'h', '--particles-dir', 'q'], 'direct mode'),
        (['--predictions', 'p', '--out', 'o', '--raw', 'r', '--hits-dir', 'h'], 'exclusive'),
    ],
)
def test_missing_inputs(argv, problem):
    assert problem in cli.missing_inputs(cli.parser().parse_args(argv))


def test_direct_mode_needs_no_raw_fixture():
    args = cli.parser().parse_args(
        ['--predictions', 'p', '--out', 'o', '--hits-dir', 'h', '--particles-dir', 'q', '--events', '8']
    )
    assert cli.missing_inputs(args) is None


def test_job_lines_accept_options_and_the_acts48_columns():
    assert cli.job_arguments('  # comment') is None
    assert cli.job_arguments('--predictions a --out b') == ['--predictions', 'a', '--out', 'b']
    assert cli.job_arguments('/p combined /raw 7 /out') == [
        '--predictions',
        '/p',
        '--combined',
        '--raw',
        '/raw',
        '--min-measurements',
        '7',
        '--out',
        '/out',
    ]
    assert '--combined' not in cli.job_arguments('/p per-event /raw 5 /out')
    with pytest.raises(ValueError, match='Unreadable'):
        cli.job_arguments('/p sometimes /raw 7 /out')


def test_batch_options_are_stripped():
    assert cli.strip_batch_options(['--jobs', 'j', '-P', '4', '--events', '128', '-P8', '--jobs=x']) == [
        '--events',
        '128',
    ]


def test_batch_skips_finished_outputs_and_reports_failures(tmp_path, monkeypatch):
    done, todo, bad = tmp_path / 'done', tmp_path / 'todo', tmp_path / 'bad'
    done.mkdir()
    (done / 'summary.json').write_text('{}')
    jobs = tmp_path / 'jobs.txt'
    jobs.write_text('\n'.join(f'--predictions p --raw r --out {out}' for out in (done, todo, bad)) + '\n')
    calls = []

    def run(command, stdout, stderr):
        calls.append(command)
        assert command[1:3] == ['-m', cli.MODULE] and command[3:5] == ['--events', '128']
        return SimpleNamespace(returncode=1 if str(bad) in command else 0)

    monkeypatch.setattr(cli.subprocess, 'run', run)
    argv = ['--jobs', str(jobs), '-P', '2', '--events', '128']
    status = cli.batch(cli.parser().parse_args(argv), cli.strip_batch_options(argv))
    assert status == {'done': 1, 'skipped': 1, 'FAILED': 1} and len(calls) == 2
    assert Path(f'{todo}.log').exists()
    jobs.write_text(f'--predictions p --raw r --out {todo}\n--predictions q --raw r --out {todo}\n')
    with pytest.raises(ValueError, match='same --out'):
        cli.batch(cli.parser().parse_args(argv), cli.strip_batch_options(argv))


def test_upload_falls_back_to_the_pilot_environment(tmp_path, monkeypatch):
    summary = tmp_path / 'summary.json'
    summary.write_text(json.dumps({'inclusive_metrics': {'input': {}}}))
    calls = []
    monkeypatch.setitem(__import__('sys').modules, 'wandb', None)  # import wandb -> ImportError (wandb not installed)
    monkeypatch.setenv('PILOT_WANDB_PYTHON', '/env/bin/python')
    monkeypatch.setattr(cli.subprocess, 'run', lambda command, check: calls.append(command))
    cli.upload('abc123', summary, 'test')
    assert calls[0][:3] == ['/env/bin/python', '-m', 'ml_tracking.experiments.colliderml.pilot.score.wandb_summary']
    assert calls[0][calls[0].index('--run') + 1] == 'abc123' and 'track-and-field' in calls[0]


def test_batch_concurrency_limit_and_main_failure_status(tmp_path, monkeypatch):
    import threading

    barrier = threading.Barrier(2, timeout=5)
    lock = threading.Lock()
    active = peak = 0

    def run(*args, **kwargs):
        nonlocal active, peak
        with lock:
            active += 1
            peak = max(peak, active)
        barrier.wait()
        with lock:
            active -= 1
        barrier.wait()
        return SimpleNamespace(returncode=0)

    jobs = tmp_path / 'jobs.txt'
    jobs.write_text('\n'.join(f'--predictions p --raw r --out {tmp_path / str(i)}' for i in range(4)))
    monkeypatch.setattr(cli.subprocess, 'run', run)
    args = cli.parser().parse_args(['--jobs', str(jobs), '-P', '2'])
    assert cli.batch(args, []) == {'done': 4, 'skipped': 0, 'FAILED': 0}
    assert peak == 2
    args.parallel = 0
    with pytest.raises(ValueError, match='at least 1'):
        cli.batch(args, [])
    monkeypatch.setattr(cli, 'batch', lambda *args: {'FAILED': 1})
    with pytest.raises(SystemExit) as error:
        cli.main(['--jobs', str(jobs)])
    assert error.value.code == 1
