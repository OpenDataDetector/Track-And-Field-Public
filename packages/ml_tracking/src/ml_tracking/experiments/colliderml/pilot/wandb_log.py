"""Optional W&B logging for pilot trainers (rank 0 only).

W&B is off unless `WANDB_MODE` is set (`online` or `offline`). `WANDB_ENTITY` (default: the account's default
entity) and `WANDB_PROJECT` (default `track-and-field`) choose where runs go. One W&B run per output directory:
resumed trainings continue one record. If api.wandb.ai cannot be reached, an online run falls back to offline
(sync later with `wandb sync $WANDB_DIR/wandb/offline-run-*`).
"""

import hashlib
import os
from pathlib import Path

from .paths import ROOT

ENTITY = os.environ.get('WANDB_ENTITY') or None
PROJECT = os.environ.get('WANDB_PROJECT', 'track-and-field')


def mode():
    """W&B mode: `WANDB_MODE` when set, else disabled."""
    return os.environ.get('WANDB_MODE', 'disabled')


def run_id(directory, config):
    """W&B id: the run directory plus the plan and initial-weight hashes, so resumes continue one record and a
    fresh run in a recycled directory gets a new one."""
    key = '|'.join(
        (
            str(Path(directory).resolve()),
            str(config.get('plan_sha256', '')),
            str(config.get('initial_parameter_sha256', config.get('cache_sha256', ''))),
        )
    )
    return 'r-' + hashlib.sha1(key.encode()).hexdigest()[:16]


def numeric(row, prefix=''):
    return {
        prefix + k: v for k, v in row.items() if isinstance(v, (int, float)) and not isinstance(v, bool) and k != 'step'
    }


def probe_fields(row):
    if 'validation' in row:  # finder probes
        fields = {}
        for split in ('train', 'validation'):
            part = row.get(split) if isinstance(row.get(split), dict) else {}
            if 'loss' in part:
                fields[f'probe/{split}_loss'] = part['loss']
            events = part.get('events') if isinstance(part.get('events'), list) else []
            for key in ('efficiency', 'fake_rate', 'duplicate_rate'):
                values = [e[key] for e in events if isinstance(e.get(key), (int, float))]
                if values:
                    fields[f'probe/{split}_{key}'] = sum(values) / len(values)
        return fields
    return numeric(row, 'probe/')  # filter probes: kept@recall


class Logger:
    def __init__(self, run):
        self.run = run

    def train(self, row):
        if self.run is not None:
            self.run.log(numeric(row, 'train/'), step=int(row['step']))

    def probe(self, row):
        if self.run is not None:
            self.run.log(probe_fields(row), step=int(row['step']))

    def finish(self, state):
        if self.run is not None:
            self.run.summary.update({f'training_state/{k}': v for k, v in state.items()})
            self.run.finish()


def start(config, out, job_type, rank=0):
    """Start or resume the W&B run of `out` on rank 0; other ranks get a no-op logger."""
    if rank != 0:
        return Logger(None)
    out = Path(out).resolve()
    try:
        study = out.relative_to(ROOT / 'runs').parts[0]
    except ValueError:
        study = out.parent.name
    arguments = dict(
        entity=ENTITY,
        project=PROJECT,
        id=run_id(out, config),
        resume='allow',
        name=config.get('name', out.name),
        group=study,
        job_type=job_type,
        dir=os.environ.get('WANDB_DIR', str(ROOT / 'wandb')),
        config={**{k: v for k, v in config.items() if k != 'event_ids'}, 'run_dir': str(out)},
    )
    return Logger(init(arguments))


def init(arguments):
    """wandb.init in `mode()`; an online run that cannot reach api.wandb.ai logs offline instead."""
    import wandb

    selected = mode()
    try:
        return wandb.init(**arguments, mode=selected, settings=wandb.Settings(init_timeout=120))
    except Exception as error:  # noqa: BLE001 - network failures vary; keep the record offline instead of losing it
        if selected != 'online':
            raise
        print(f'W&B online init failed ({error!r}); logging offline.', flush=True)
        return wandb.init(**arguments, mode='offline', reinit='finish_previous')
