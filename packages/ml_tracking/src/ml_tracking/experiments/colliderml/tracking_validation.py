"""Common ACTS validation (pilot.score.prediction_run) of canonical predictions spooled during validation."""

import json
import os
import shutil
import subprocess
import time
from datetime import UTC, datetime
from pathlib import Path

import polars as pl
from tracking_core.cli import DEFAULT_MIN_MEASUREMENTS
from tracking_core.schema import RunMeta, read_predictions, write_predictions

from .prediction_writer import DEFAULT_ASSIGNMENT_POLICY, CanonicalPredictionWriter


class ActsValidation:
    """Spool canonical validation predictions; run ACTS once per configured validation round."""

    def __init__(self, config, directory, rank, world_size):
        self.config = config
        self.directory = Path(directory)
        self.rank, self.world_size = rank, world_size
        mapping = json.loads((Path(config['raw_dir']) / 'event_mapping.json').read_text())
        ordered = [value for _, value in sorted((int(key), value) for key, value in mapping.items())]
        self.events = config.get('max_events', len(ordered))
        if not 0 < self.events <= len(ordered):
            raise ValueError('ACTS validation event limit exceeds its raw fixture.')
        self.wanted = set(ordered[: self.events])
        self.frames = []
        self.directory.mkdir(parents=True, exist_ok=True)

    def add_batch(self, predictions, inputs, targets):
        if 'event_id' not in targets:
            raise ValueError('ACTS validation requires original event IDs in targets.')
        writer = CanonicalPredictionWriter(
            str(self.directory),
            self.config.get('object_threshold', 0.3),
            self.config.get('mask_threshold', 0.5),
            self.config.get('assignment_policy', DEFAULT_ASSIGNMENT_POLICY),
        )
        writer.add_batch(predictions, (inputs, targets))
        frame = writer.to_frame().filter(pl.col('event_id').is_in(list(self.wanted)))
        if len(frame):
            self.frames.append(frame)

    def write_rank(self, metadata):
        frame = pl.concat(self.frames) if self.frames else CanonicalPredictionWriter(str(self.directory)).to_frame()
        write_predictions(
            frame,
            self.directory / f'rank-{self.rank}',
            RunMeta(
                run_id=self.directory.name,
                implementation='ml_tracking:lightning_validation',
                config=metadata,
                wrote_at=datetime.now(UTC).isoformat(),
            ),
        )
        self.frames.clear()

    def command(self, predictions, out):
        repo = Path(self.config['repo_dir'])
        evaluator = self.config.get('evaluator', 'ml_tracking.experiments.colliderml.pilot.score.prediction_run')
        command = [
            self.config['eval_python'],
            '-m',
            evaluator,
            '--predictions',
            str(predictions),
            '--combined',
            '--events',
            str(self.events),
            '--raw',
            str(self.config['raw_dir']),
            '--repo',
            str(repo),
            '--out',
            str(out),
            '--min-measurements',
            str(self.config.get('min_measurements', DEFAULT_MIN_MEASUREMENTS)),
        ]
        if self.config.get('working_points', True) is False:
            command.append('--no-working-points')
        if 'threads' in self.config:
            command += ['--threads', str(self.config['threads'])]
        if self.config.get('report', False):
            command.append('--report')
        return command

    def evaluate(self):
        if self.rank != 0:
            raise ValueError('Only rank zero may run the common CPU evaluation.')
        frames = [
            read_predictions(self.directory / f'rank-{rank}')[0].with_columns(pl.lit(rank).alias('rank'))
            for rank in range(self.world_size)
        ]
        frame = pl.concat(frames)
        # A hit may be on several tracks (shared hits). An event seen by several ranks (sampler padding) must carry
        # the same (hit, track) rows on each of them.
        pairs = ['event_id', 'hit_id', 'predicted_track_id']
        event_ranks = frame.group_by('event_id').agg(pl.col('rank').n_unique().alias('event_ranks'))
        pair_ranks = frame.group_by(pairs).agg(pl.col('rank').n_unique().alias('pair_ranks'))
        if pair_ranks.join(event_ranks, on='event_id').filter(pl.col('pair_ranks') != pl.col('event_ranks')).height:
            raise ValueError('Distributed validation produced conflicting hit assignments.')
        frame = frame.unique(subset=pairs, maintain_order=True).drop('rank')
        if set(frame['event_id'].unique().to_list()) != self.wanted:
            raise ValueError('Validation loader did not cover every requested ACTS event.')
        combined = self.directory / 'predictions'
        write_predictions(
            frame,
            combined,
            RunMeta(
                run_id=self.directory.name,
                implementation='ml_tracking:lightning_validation',
                config=self.config,
                wrote_at=datetime.now(UTC).isoformat(),
            ),
        )
        repo = Path(self.config['repo_dir'])
        out = self.directory / 'evaluation'
        command = self.command(combined, out)
        # The torch-free evaluation interpreter imports both workspace packages from source.
        environment = dict(
            os.environ,
            CUDA_VISIBLE_DEVICES='',
            PYTHONPATH=f"{repo / 'packages/ml_tracking/src'}:{repo / 'packages/tracking_core/src'}",
        )
        started = time.monotonic()
        with (self.directory / 'acts.log').open('w') as log:
            subprocess.run(
                command,
                env=environment,
                stdout=log,
                stderr=subprocess.STDOUT,
                check=True,
                timeout=self.config.get('timeout_seconds', 600),
            )
        summary = json.loads((self.directory / 'evaluation/summary.json').read_text())
        result = {
            'counts': summary['inclusive_metrics']['input'],
            'events': summary['events'],
            'classification': summary.get('prefit_classification', {}).get('input', {}),
            'seconds': time.monotonic() - started,
            'summary': str(self.directory / 'evaluation/summary.json'),
        }
        (self.directory / 'tracking_metrics.json').write_text(json.dumps(result, indent=2) + '\n')
        if not self.config.get('keep_artifacts', False):
            for rank in range(self.world_size):
                shutil.rmtree(self.directory / f'rank-{rank}')
            shutil.rmtree(combined)
            shutil.rmtree(out / 'combined', ignore_errors=True)
            (out / 'histograms.pkl').unlink(missing_ok=True)
        return result
