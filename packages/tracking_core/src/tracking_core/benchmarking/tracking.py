"""Built-in canonical-prediction evaluation using the existing ACTS evaluator."""

import json
import os
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path


def run_job(job):
    from tracking_core.eval import dump_eval_histograms
    from tracking_core.summary import summarize

    config = job['config'].copy()
    if config.get('event_id_remap') is not None:
        config['event_id_remap'] = {int(k): int(v) for k, v in config['event_id_remap'].items()}
    output = Path(job['output'])
    bundle = dump_eval_histograms(
        Path(job['predictions']),
        output_pickle=output / 'histograms.pkl',
        num_events=1,
        skip_events=job['position'],
        **config,
    )
    summary = summarize(bundle, scope='numerical stability, shared ACTS evaluation', events=[job['event_id']])
    (output / 'summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False) + '\n')
    return summary


def metric_counts(summary):
    from tracking_core.summary import rates, split_level

    return {
        level: {
            metric: {**counts, 'fraction': counts['accepted'] / counts['total'] if counts['total'] else None}
            for metric, counts in rates(summary, level, selection=split_level(level)[1]).items()
        }
        for level in summary['inclusive_metrics'].get('input', {})
    }


def differences(reference, candidate):
    if reference.keys() != candidate.keys():
        raise ValueError('Tracking levels differ between runs.')
    return {
        level: {
            metric: 100 * (candidate[level][metric]['fraction'] - row['fraction'])
            if row['fraction'] is not None and candidate[level][metric]['fraction'] is not None
            else None
            for metric, row in metrics.items()
        }
        for level, metrics in reference.items()
    }


class TrackingEvaluation:
    def __init__(self, config, output, python, ids):
        if config is None or output is None:
            raise ValueError('output_to_tracks requires evaluation_config and a new evaluation_output directory.')
        managed = {'num_events', 'skip_events', 'output_pickle', 'predictions_dir'}
        if managed.intersection(config):
            raise ValueError('Event range and output paths are managed by numerical evaluation.')
        required = {'hits_dir', 'particles_dir', 'geoid_map', 'odd_json'}
        if not required.issubset(config):
            raise ValueError(f'Missing tracking evaluation inputs: {sorted(required - config.keys())}')
        self.config = json.loads(json.dumps(config, default=str))
        remap = self.config.get('event_id_remap')
        self.positions = {int(v): int(k) for k, v in remap.items()} if remap is not None else {i: i for i in ids}
        if any(position < 0 for position in self.positions.values()):
            raise ValueError('Truth positions must be nonnegative.')
        if (remap is not None and len(self.positions) != len(remap)) or any(i not in self.positions for i in ids):
            raise ValueError('Event mapping must locate every event uniquely in the truth data.')
        self.output, self.python = Path(output).resolve(), python
        self.definition = None
        self.output.mkdir(parents=True, exist_ok=False)

    def config_record(self):
        return {
            'eval_kwargs': self.config,
            'output': str(self.output),
            'python': str(self.python) if self.python is not None else sys.executable,
            'evaluation_definition': self.definition,
            'aggregation': 'Sum ACTS accepted/total counts per repeat, then compute rates.',
        }

    def evaluate(self, frame, event, variant, repeat):
        import polars as pl

        from tracking_core.schema import RunMeta, write_predictions

        required = {'event_id', 'hit_id', 'predicted_track_id'}
        if not isinstance(frame, pl.DataFrame) or not required.issubset(frame.columns):
            raise ValueError('output_to_tracks must return canonical prediction rows as a Polars DataFrame.')
        if frame.height == 0 or frame['event_id'].unique().to_list() != [event]:
            raise ValueError('Tracks must cover exactly the evaluated event.')
        # Shared hits (same hit_id, different track) are allowed; write_predictions rejects repeated (hit, track) rows.
        frame = frame.with_columns(
            pl.col('event_id').cast(pl.UInt64),
            pl.col('hit_id').cast(pl.UInt64),
            pl.col('predicted_track_id').cast(pl.Int64),
        )
        if frame['predicted_track_id'].null_count() or (frame['predicted_track_id'] < -1).any():
            raise ValueError('Track IDs must be nonnull integers, with -1 for unassigned hits.')
        if frame['hit_id'].null_count():
            raise ValueError('Hit IDs must be nonnull.')
        if 'score' not in frame.columns:
            frame = frame.with_columns(pl.lit(None, dtype=pl.Float32).alias('score'))
        out = self.output / f'event{event}' / f'{variant}-{repeat}'
        out.mkdir(parents=True, exist_ok=False)
        write_predictions(
            frame,
            out / 'predictions',
            RunMeta(
                run_id=out.name,
                implementation='benchmarking:numeric-stability',
                config={'event_id': event, 'variant': variant, 'repeat': repeat},
                wrote_at=datetime.now(UTC).isoformat(),
            ),
        )
        job = {
            'config': self.config,
            'predictions': str(out / 'predictions'),
            'output': str(out),
            'event_id': event,
            'position': self.positions[event],
        }
        job_path = out / 'evaluation.json'
        job_path.write_text(json.dumps(job, indent=2) + '\n')
        if self.python is None:
            result = run_job(job)
        else:
            env = os.environ.copy()
            env['PYTHONPATH'] = os.pathsep.join(
                filter(None, (str(Path(__file__).resolve().parents[2]), env.get('PYTHONPATH')))
            )
            with (out / 'evaluation.log').open('w') as log:
                subprocess.run(
                    [
                        'uv',
                        'run',
                        '--no-project',
                        '--python',
                        str(self.python),
                        'python',
                        '-m',
                        'tracking_core.benchmarking.tracking',
                        str(job_path),
                    ],
                    check=True,
                    env=env,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                )
            result = json.loads((out / 'summary.json').read_text())
        definition = {
            key: result.get(key)
            for key in (
                'schema_version',
                'selections',
                'levels',
                'working_points',
                'default_working_point',
                'min_measurements',
                'pt_min_gev',
                'eta_max',
            )
        }
        if self.definition is not None and definition != self.definition:
            raise ValueError('Tracking evaluation definitions changed between runs.')
        self.definition = definition
        return metric_counts(result)

    @staticmethod
    def compare(runs):
        return {
            **runs,
            'difference_pp': [differences(a, b) for a, b in zip(runs['eager'], runs['compiled'], strict=True)],
            'repeat_controls_pp': {
                name: [differences(values[0], value) for value in values[1:]] for name, values in runs.items()
            },
        }

    @classmethod
    def aggregate(cls, events):
        runs = {}
        for name in ('eager', 'compiled'):
            runs[name] = []
            for repeat in range(len(events[0][name])):
                total = {}
                levels = events[0][name][repeat].keys()
                for event in events:
                    if event[name][repeat].keys() != levels:
                        raise ValueError('Tracking levels differ between events.')
                    for level, metrics in event[name][repeat].items():
                        for metric, counts in metrics.items():
                            row = total.setdefault(level, {}).setdefault(metric, {'accepted': 0.0, 'total': 0.0})
                            row['accepted'] += counts['accepted']
                            row['total'] += counts['total']
                for metrics in total.values():
                    for row in metrics.values():
                        row['fraction'] = row['accepted'] / row['total'] if row['total'] else None
                runs[name].append(total)
        return cls.compare(runs)


if __name__ == '__main__':
    run_job(json.loads(Path(sys.argv[1]).read_text()))
