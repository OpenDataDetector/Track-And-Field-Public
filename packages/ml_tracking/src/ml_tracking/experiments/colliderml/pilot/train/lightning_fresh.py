"""MaskFormer tracker training on Lightning (mltr-train): the recipe of the released PU200 checkpoints.

A plan is a JSON file; the released run configs in configs/maskformer are plans. The trainer applies:
- the model keys (mode, depths, encoder mask, repair, maskformer options, encoder `blocks`, contiguous decoder masks,
  sparse matching costs, assignment solver), built and seeded as train.fresh;
- Lion (`optimizer`: weight decay and its scope, pilot.train.optimizer) with gradient-norm clipping at 0.1, bf16
  autocast, one event per rank per update, DDP gradient averaging, the event order event_index(step * world + rank);
- the paper OneCycle schedule or WSD (`schedule_wsd`, as fractions or in absolute updates with `end_factor`), times
  `lr_scale`, stepped per update, with an optional linear re-warm-up after a restart (`restart_warmup`);
- the update guard (`spike_guard`, pilot.train.spike_guard): non-finite and spiking updates are skipped on every rank,
  and a run that keeps skipping stops and names a checkpoint to roll back to;
- pT-weighted mask losses (`switches.target_weights` with the `pt_sidecars` of pilot.data.pt_sidecars);
- cluster features as an extra hit input (`hit_features`, pilot.train.hit_features);
- restarts from a parent checkpoint (`restart_from`, --restart-from; pilot.train.restart);
- validation rounds every `validate_every` updates on `validation_events` events, and every `validate_large_every`
  updates (and at the last update) on `validation_events_large` events, logged under val128/, with the common ACTS
  metrics of the in-loop evaluation when the plan names `raw_validation`.
Each update writes one updates.jsonl row (loss, every loss term, pre-clip gradient norm, LR, skips). A plan key that
the trainer does not apply is refused before anything is built (check_plan). Launch under torchrun for more than
one GPU; continue a run with --resume checkpoints/last.ckpt.
"""

import argparse
import gc
import hashlib
import json
import os
import time
import warnings
from collections import OrderedDict
from pathlib import Path

import lightning as L
import torch
from lightning.fabric.utilities.rank_zero import rank_zero_only
from lightning.pytorch.callbacks import Callback
from lightning.pytorch.loggers import WandbLogger
from lion_pytorch import Lion
from torch.utils.data import DataLoader, Dataset, Sampler
from tracking_core.cli import DEFAULT_MIN_MEASUREMENTS

from ml_tracking.experiments.colliderml import encoder_blocks, maskformer_options, target_weights
from ml_tracking.experiments.colliderml.model import ColliderMLModel
from ml_tracking.experiments.colliderml.paper_model import build_model, encoder_mask_arguments
from ml_tracking.experiments.colliderml.pu0 import build as pu0_build
from ml_tracking.experiments.colliderml.pu0 import building_blocks as pu0_blocks
from ml_tracking.experiments.colliderml.pu0 import model_options as pu0_model_options
from ml_tracking.experiments.colliderml.repair_model import configure_repair

from .. import paths, process, wandb_log
from ..execution import execution_id
from ..wandb_log import ENTITY, PROJECT, run_id
from . import hit_features, restart, spike_guard
from .loop import aggregate, move
from .optimizer import DECAY_SCOPES, OPTIMIZER_KEYS, parameter_groups
from .schedule import event_index, paper_scheduler, restart_warmup, restore_rng, rng_state, wsd_scheduler

# Plan keys that this trainer reads and applies.
APPLIED_KEYS = frozenset(
    {
        'name',
        'cache',
        'events',
        'steps',
        'seed',
        'world_size',
        'mode',
        'encoder_layers',
        'decoder_layers',
        'contiguous_decoder_masks',
        'sparse_matching_costs',
        'assignment_solver',
        'encoder_mask',
        'repair',
        'maskformer',
        'blocks',
        'lr_scale',
        'schedule_wsd',
        'wsd_branch',
        'validate_every',
        'validation_events',
        'raw_validation',
        'keep_checkpoints_every',
        'acts_min_measurements',
        'acts_every_n_validations',
        'acts_working_points',
        'acts_threads',
        'acts_keep_artifacts',
        'acts_report',
        'checkpoint',
        'initialize_from',
        'source_checkpoint',
        'optimizer',
        'spike_guard',
        'switches',
        'pt_sidecars',
        'hit_features',
        'restart_from',
        'restart_warmup',
        'validation_events_large',
        'validate_large_every',
        *restart.RESTART_NOTES,
        *pu0_build.PLAN_KEYS,
    }
)
# Keys accepted without effect on the trained weights, and why.
ACCEPTED_KEYS = {
    'acts_repo': 'checkout of the evaluator used by the in-loop ACTS validation of the released runs; validation '
    'metrics only. This trainer runs the evaluator of this repository.',
    'require_new_cut_graphs': 'check that the cache was built from the new-cut graphs, made by path against the '
    'storage of the released runs; data provenance only, recorded with the released caches '
    '(new_cut_source_graphs_checked).',
    'instrumentation': 'diagnostics of the PU0 runs (activation and mask statistics, weight norms, a probe forward on '
    'one training event every probe_every updates under a forked RNG and without gradient); '
    'logging only, not written by this trainer.',
}
SCHEDULE_WSD_KEYS = frozenset({'warmup_fraction', 'decay_fraction', 'warmup_steps', 'decay_start', 'end_factor'})
RESTART_WARMUP_KEYS = frozenset({'start', 'steps'})
# Keys of a run's saved config.json that this trainer writes itself: a plan may carry them, and their values are
# replaced. The ones with a fixed value here must agree with it.
WRITTEN_KEYS = frozenset(
    {
        'cache_config',
        'truth_scope',
        'plan_sha256',
        'job_id',
        'initialization',
        'schedule',
        'schedule_config',
        'training_code_sha256',
        'initial_parameter_sha256',
        'stop_after_step',
        'restart_parent',
        'released_training_code_sha256',
        'refiner_tracker',
    }
)
FIXED_VALUES = {'dim': 256, 'backend': 'flash', 'trainer': 'lightning', 'scope': 'complete_events', 'fresh': True}
# Records and notes in the released run configs (configs/maskformer) that describe the data or the run's history.
RECORD_KEYS = frozenset(
    {
        'filter_dir',
        'manifest',
        'hit_filter',
        'pileup_collisions',
        'new_cut_source_graphs_checked',
        'release_config',
        'release_config_sha256',
        'shared_parameter_sha256',
        'from_scratch_note',
    }
)


def nested_problems(plan):
    """Sub-keys and values of applied keys that this trainer does not apply, as readable strings."""
    problems = []
    schedule = plan.get('schedule_wsd')
    if isinstance(schedule, dict):
        problems += [f'schedule_wsd.{key}' for key in sorted(set(schedule) - SCHEDULE_WSD_KEYS)]
    problems += [f'spike_guard.{key}' for key in sorted(set(plan.get('spike_guard') or {}) - spike_guard.GUARD_KEYS)]
    optimizer = plan.get('optimizer') or {}
    problems += [f'optimizer.{key}' for key in sorted(set(optimizer) - OPTIMIZER_KEYS)]
    if optimizer.get('decay', 'all') not in DECAY_SCOPES:
        problems.append(f"optimizer.decay={optimizer['decay']!r}")
    if optimizer.get('kind', 'lion') != 'lion':
        problems.append(f"optimizer.kind={optimizer['kind']!r}")
    problems += [f'restart_warmup.{key}' for key in sorted(set(plan.get('restart_warmup') or {}) - RESTART_WARMUP_KEYS)]
    problems += pu0_build.problems(plan)  # blocks, maskformer options, loss_variant, mapped_init
    for key, check in (('switches', target_weights.check_switches), ('hit_features', hit_features.check_spec)):
        if plan.get(key):
            try:
                check(plan[key])
            except ValueError as error:
                problems.append(f'{key} ({error})')
    return problems


def unsupported_plan_keys(plan):
    """Keys of `plan` that ask for something this trainer does not do, as sorted key paths."""
    known = APPLIED_KEYS | set(ACCEPTED_KEYS) | WRITTEN_KEYS | RECORD_KEYS | set(FIXED_VALUES)
    unsupported = sorted(set(plan) - known)
    unsupported += [
        f'{key}={plan[key]!r} (this trainer uses {value!r})'
        for key, value in FIXED_VALUES.items()
        if key in plan and plan[key] != value
    ]
    return unsupported + nested_problems(plan)


def check_plan(plan):
    unsupported = unsupported_plan_keys(plan)
    if unsupported:
        raise ValueError(
            'This trainer does not apply these plan keys: ' + ', '.join(unsupported) + '. Remove them '
            'from a copy of the plan to train without them (packages/ml_tracking/README.md).'
        )


def acts_config(plan, raw, output, events):
    """Evaluation settings shared by pilot Lightning validation runs."""
    config = {
        'raw_dir': str(raw),
        'output_dir': str(output),
        'repo_dir': str(paths.REPO),
        'eval_python': str(paths.EVAL_PYTHON),
        'max_events': events,
        'object_threshold': 0.3,
        'mask_threshold': 0.5,
        'min_measurements': int(plan.get('acts_min_measurements', DEFAULT_MIN_MEASUREMENTS)),
        'every_n_validations': int(plan.get('acts_every_n_validations', 1)),
        'timeout_seconds': 1800,
    }
    for name in ('working_points', 'threads', 'keep_artifacts', 'report'):
        if f'acts_{name}' in plan:
            config[name] = plan[f'acts_{name}']
    return config


class CachedEvents(Dataset):
    """Prepared cache entries of one split; item i is the cached (inputs, targets) of entry i (mmap, LRU of 64).

    With `weights` (the plan's switches.target_weights) and `pt_sidecars`, the targets carry particle_loss_weight
    (target_weights.target_weights); with `unit_weights` (validation of such a plan) weight 1 for every real target.
    With `features` (hit_features.Sidecars) the inputs carry the cluster columns; with `parameters` (the plan's
    param_sidecars) the targets carry particle_parameters (pilot.data.param_sidecars)."""

    def __init__(self, entries, weights=None, pt_sidecars=None, unit_weights=False, features=None, parameters=None):
        self.entries = entries
        self.loaded = OrderedDict()
        self.weights, self.pt_sidecars, self.unit_weights, self.features = weights, pt_sidecars, unit_weights, features
        self.parameters = parameters

    def __len__(self):
        return len(self.entries)

    def __getitem__(self, item):
        path = self.entries[item]['path']
        if path not in self.loaded:
            self.loaded[path] = torch.load(path, mmap=True, weights_only=True)
            if len(self.loaded) > 64:
                self.loaded.popitem(last=False)
        self.loaded.move_to_end(path)
        inputs, targets = self.loaded[path]
        if self.weights or self.unit_weights:
            valid = targets['particle_valid'][0]
            count = int(valid.sum())
            if self.unit_weights:
                weight = valid.float()[None]
            else:
                from ..data.pt_sidecars import event_pt

                weight = target_weights.target_weights(
                    self.weights, event_pt(self.pt_sidecars, targets), count, valid.shape[0]
                )
            if count and not bool(valid[:count].all()):
                raise ValueError('Cached targets are not valid-first.')
            targets = {**targets, 'particle_loss_weight': weight}
        if self.features is not None:
            inputs = hit_features.attach(inputs, targets, self.features)
        if self.parameters:
            from ..data import param_sidecars

            targets = param_sidecars.attach(targets, self.parameters)
        return inputs, targets


class EventOrder(Sampler):
    """event_index(step * world + rank) for step = start(), ..., total - 1; `start` is read when iteration begins,
    so a resumed fit continues the order at the restored step without replaying earlier events. After k guard
    rollbacks with rollback_reshuffle the order is drawn with seed + 7919 k (`salt`)."""

    def __init__(self, total, events, seed, world, rank, start, salt=0):
        self.total, self.events, self.seed, self.world, self.rank, self.start = total, events, seed, world, rank, start
        self.salt = int(salt)

    def __len__(self):
        return self.total

    def __iter__(self):
        seed = self.seed + spike_guard.RESHUFFLE_PRIME * self.salt
        for step in range(self.start(), self.total):
            yield event_index(step * self.world + self.rank, self.events, seed)


def identity(item):
    return item


def build_tracker(config):
    """train.fresh.build_fresh with the plan's size: `encoder_layers` / `decoder_layers` default to the paper's
    12 / 8 (dim stays 256: eight heads of 32 carry the rotary frequencies), so a plan without them builds, and
    seeds, exactly the train.fresh model. Then, in the order of the released trainings: the pT-weighted mask loss
    (`switches`), the cluster-feature adapter (`hit_features`, own generator) and the encoder `blocks` (no
    parameters, no RNG draw). `contiguous_decoder_masks` (default False) makes the decoder masks contiguous before
    torch SDPA: same parameters, loss and matching, a fused CUDA kernel instead of the math path.

    A PU0 plan (pu0.build.is_pu0) builds as the PU0 runs were built: the mapped base model of `mapped_init`, the PU0
    maskformer options, then, after the hit features, the `loss_variant` and the `blocks` of the pu0 package."""
    torch.manual_seed(config['seed'])
    pu0 = pu0_build.is_pu0(config)
    model = pu0_build.base_model(config) if pu0 else None
    if model is None:
        model = build_model(
            mode=config['mode'],
            num_queries=config['cache_config']['queries'],
            dim=config['dim'],
            encoder_layers=config['encoder_layers'],
            decoder_layers=config['decoder_layers'],
            backend='flash',
            contiguous_decoder_masks=bool(config.get('contiguous_decoder_masks', False)),
            sparse_matching_costs=config.get('sparse_matching_costs', False),
            assignment_solver=config.get('assignment_solver', 'scipy'),
            **encoder_mask_arguments(config.get('encoder_mask'), config['mode']),
        )
        configure_repair(model, config['repair'])
    options, pu0_options = pu0_model_options.split(config.get('maskformer'))
    maskformer_options.apply(model, options)
    pu0_model_options.apply(model, pu0_options)
    if config.get('switches'):
        target_weights.apply(model, config['switches'])
    if config.get('hit_features'):
        hit_features.apply(model, config['hit_features'], config['seed'], config['dim'])
    if pu0:
        pu0_build.apply_losses_and_blocks(model, config)
    else:
        encoder_blocks.apply(model, config.get('blocks'))
    return model


def schedule_for(optimizer, config):
    """The plan's per-update schedule on `optimizer`: WSD branch, WSD (absolute updates or fractions) or the paper
    OneCycle, then the optional restart_warmup."""
    scheduler, info = base_schedule(optimizer, config)
    if config.get('restart_warmup'):
        scheduler, info = restart_warmup(scheduler, info, config['restart_warmup'])
    return scheduler, info


def base_schedule(optimizer, config):
    scale = float(config.get('lr_scale', 1.0))
    wsd, source = config.get('schedule_wsd'), config.get('branch_source')
    if source:
        return wsd_scheduler(
            optimizer,
            config['steps'],
            'tracking',
            scale,
            warmup_steps=source['warmup_steps'],
            decay_start=source['step'],
            end_factor=(wsd or {}).get('end_factor'),
        )
    if wsd and ('warmup_steps' in wsd or 'decay_start' in wsd):  # absolute updates (the released plans)
        return wsd_scheduler(
            optimizer,
            config['steps'],
            'tracking',
            scale,
            warmup_steps=wsd.get('warmup_steps'),
            decay_start=wsd.get('decay_start'),
            end_factor=wsd.get('end_factor'),
        )
    if wsd:
        return wsd_scheduler(
            optimizer,
            config['steps'],
            'tracking',
            scale,
            warmup_fraction=float(wsd.get('warmup_fraction', 0.015)),
            decay_fraction=float(wsd.get('decay_fraction', 0.2)),
            end_factor=wsd.get('end_factor'),
        )
    return paper_scheduler(optimizer, config['steps'], 'tracking', scale=scale)


def end_step(config):
    """Last update of this allocation's fit: --stop-after-step (the schedule stays that of `steps`) or `steps`."""
    stop = config.get('stop_after_step')
    if stop is None:
        return config['steps']
    if not 0 < int(stop) <= config['steps']:
        raise ValueError('--stop-after-step must lie in (0, steps].')
    return int(stop)


def finite_or_none(value):
    value = float(value)
    return value if value == value and abs(value) != float('inf') else None


def loss_terms(losses):
    """{'train/loss/<layer>/<task>/<term>': value} of one update, read back with one device sync."""
    names, values = [], []
    for layer, tasks in losses.items():
        for task, terms in tasks.items():
            for term, value in terms.items():
                names.append(f'train/loss/{layer}/{task}/{term}')
                values.append(torch.as_tensor(value).detach().float().reshape(()))
    if not values:
        return {}
    return dict(zip(names, torch.stack(values).tolist(), strict=True))


class PilotTracker(ColliderMLModel):
    """ColliderMLModel with the plan's optimiser, schedule, clipping, update guard and event handling."""

    def __init__(self, model, config, tracking_validation=None, out=None):
        super().__init__(
            config['name'], model, lrs_config={}, optimizer='Lion', tracking_validation=tracking_validation
        )
        self.out = None if out is None else Path(out)
        # ModelWrapper records its constructor arguments, including the network itself; keep only the plan.
        self.hparams.clear()
        self.save_hyperparameters({'config': config, 'tracking_validation': tracking_validation}, logger=False)
        self.config = config
        self.offset = config.get('branch_source', {}).get('step', 0)
        self.gradient_norm = None
        self.last_loss = None
        self.last_lr = None
        self.last_terms = {}
        self.step_guard = {}
        self.skipped_updates = 0  # updates skipped by the guard (kept across allocations)
        self.solver_fallbacks = 0  # native assignment results that were no permutation (solved again with SciPy)
        self.pending_skip = None  # the last skipped update's record, written by PilotRecords
        self.update_row = {}  # this update's loss terms, written by PilotRecords
        self.guard_settings = spike_guard.plan_guard(config)
        self.spike_guard = spike_guard.SpikeGuard.from_plan(self.guard_settings)
        self.rollback = None  # set when the guard asks for a rollback (PilotRecords stops the run)
        self.round_events = config.get('validation_events', 16)  # events of the current validation round
        self.large_round = False

    @property
    def step(self):
        """Update count on the plan's schedule (a WSD branch continues its stable run's count)."""
        return self.global_step + self.offset

    def transfer_batch_to_device(self, batch, device, dataloader_idx):
        return move(batch, device)

    def configure_optimizers(self):
        optimizer = Lion(parameter_groups(self.model, self.config.get('optimizer')), lr=1e-5, weight_decay=1e-5)
        scheduler, _ = schedule_for(optimizer, self.config)
        return {'optimizer': optimizer, 'lr_scheduler': {'scheduler': scheduler, 'interval': 'step'}}

    def on_train_start(self):
        source = self.config.get('branch_source')
        if source and self.global_step == 0:
            # WSD decay branch: continue the stable run's weights, optimizer, RNG and guard history.
            state = torch.load(source['checkpoint'], map_location='cpu', weights_only=False)
            self.load_state_dict(state['state_dict'], strict=True)
            # The optimizer itself, not the LightningOptimizer wrapper: loading into the wrapper would replace
            # only the wrapper's own param_groups/state and leave the stepped optimizer without the momentum.
            optimizer, scheduler = self.trainer.optimizers[0], self.trainer.lr_scheduler_configs[0].scheduler
            optimizer.load_state_dict(state['optimizer_states'][0])
            for group in optimizer.param_groups:  # the loaded state carries the stable LR; the branch schedule sets it
                group['initial_lr'] = scheduler.base_lrs[0]
            for _ in range(source['step']):
                scheduler.step()
            restore_rng(state['pilot']['rng'])
            history = state['pilot'].get('spike_guard', {}).get('history', [])
            self.spike_guard.history = [float(value) for value in history][-self.spike_guard.window :]
        rewarm = self.config.get('restart_warmup')
        if rewarm and self.global_step <= int(rewarm['start']) + 1:
            # A restart restores the parent's optimizer LR, so the first update would run at that LR before the
            # scheduler acts. Set the scheduled (re-warm-up) LR.
            scheduler = self.trainer.lr_scheduler_configs[0].scheduler
            for group, base, f in zip(
                self.trainer.optimizers[0].param_groups, scheduler.base_lrs, scheduler.lr_lambdas, strict=True
            ):
                group['lr'] = base * f(self.global_step)

    def training_step(self, batch, batch_idx):
        inputs, targets = batch
        self.model.matching_report = {}
        pu0_blocks.set_targets(self.model, targets, self.step)  # PU0 blocks read the targets of this forward
        outputs = self.model(inputs)
        losses = self.model.loss(outputs, targets)[0]
        loss = aggregate(losses)
        report = self.model.matching_report or {}
        # A non-finite loss or matching cost on any rank skips this update on every rank (configure_gradient_clipping).
        # The loss is still returned so every DDP rank runs its backward.
        self.step_guard = {
            'event_id': int(targets['event_id'].reshape(-1)[0]),
            'loss_nonfinite': not bool(torch.isfinite(loss)),
            'nonfinite_cost_layers': list(report.get('nonfinite_cost_layers', [])),
            'solver_fallbacks': int(report.get('solver_fallbacks', 0)),
        }
        if report.get('solver_failures'):
            print(
                f'mltr-train: rank {self.global_rank} update {self.step + 1} event {self.step_guard["event_id"]}: '
                f'native assignment was no permutation, solved with SciPy: {json.dumps(report["solver_failures"])}',
                flush=True,
            )
        self.solver_fallbacks += self.step_guard['solver_fallbacks']
        self.last_loss, self.last_lr = loss.detach(), self.trainer.optimizers[0].param_groups[0]['lr']
        if (self.step + 1) % 50 == 0:  # final-layer loss terms for the 50-update W&B row
            self.last_terms = {
                f'{task}_{name}': float(value.detach())
                for task, terms in losses['final'].items()
                for name, value in terms.items()
            }
        self.update_row = loss_terms(losses)
        return loss

    def is_large_round(self):
        """Large validation round: every `validate_large_every` updates and at the last update."""
        large, every = self.config.get('validation_events_large', 0), self.config.get('validate_large_every', 0)
        if not large or self.trainer is None or self.trainer.sanity_checking:
            return False
        return (every > 0 and self.global_step % every == 0) or self.step == end_step(self.config)

    def on_validation_epoch_start(self):
        self.large_round = self.is_large_round()
        self.round_events = (
            self.config['validation_events_large'] if self.large_round else self.config.get('validation_events', 16)
        )
        base = getattr(self, 'base_tracking_validation', None)
        if base is None and self.tracking_validation is not None:
            base = self.base_tracking_validation = dict(self.tracking_validation)
        if base is not None:
            self.tracking_validation = {**base, 'max_events': self.round_events}
            if self.large_round:
                self.tracking_validation['output_dir'] = str(Path(base['output_dir']).with_name('validation128'))
        super().on_validation_epoch_start()

    def validation_step(self, batch, batch_idx=0):
        # Rank r's loader holds validation events r, r + world, ...: keep the first `round_events` of them.
        world = self.trainer.world_size if self.trainer is not None else 1
        if self.global_rank + batch_idx * world >= self.round_events:
            return None
        return super().validation_step(batch, batch_idx)

    def log(self, name, *args, **kwargs):
        if self.large_round and name.startswith('val/'):
            name = 'val128/' + name[len('val/') :]
        return super().log(name, *args, **kwargs)

    def on_validation_epoch_end(self):
        self.log('pilot/step', float(self.step), on_step=False, on_epoch=True, sync_dist=False)
        super().on_validation_epoch_end()
        prefix = 'val128/' if self.large_round else 'val/'
        if self.out is not None and self.trainer.is_global_zero:
            row = {
                'step': self.step,
                'events': self.round_events,
                **{key: float(value) for key, value in self.trainer.callback_metrics.items() if key.startswith(prefix)},
            }
            with (self.out / 'validation.jsonl').open('a') as stream:
                stream.write(json.dumps(row) + '\n')
        self.large_round = False

    def configure_gradient_clipping(self, optimizer, gradient_clip_val=None, gradient_clip_algorithm=None):
        # Runs after backward (DDP-averaged gradients) and before Lion's update.
        self.gradient_norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), 0.1)
        guard = self.step_guard
        spike = self.spike_guard.is_spike(self.gradient_norm)
        flags = spike_guard.skip_flags(
            guard.get('loss_nonfinite', False), bool(guard.get('nonfinite_cost_layers')), self.gradient_norm, spike
        )
        self.spike_guard.record(self.gradient_norm, applied=not bool(flags.any()))
        if self.spike_guard.rollback_due() and self.rollback is None:
            trouble = self.spike_guard.trouble_length()
            self.rollback = {
                'step': self.step + 1,
                'consecutive': self.spike_guard.consecutive,
                'trouble': trouble,
                'recent_spikes': sum(self.spike_guard.recent),
                'streak_start': self.step + 2 - trouble,
                'burst_median': self.spike_guard.burst_median,
            }
        if not bool(flags.any()):
            return
        # Every rank holds the same flags (MAX all-reduce), so every rank skips and enters this gather.
        local = torch.tensor(
            [
                float(guard.get('event_id', -1)),
                float(guard.get('loss_nonfinite', False)),
                float(bool(guard.get('nonfinite_cost_layers'))),
            ],
            dtype=torch.float64,
            device=self.gradient_norm.device,
        )
        ranks = spike_guard.gather_rows(local)
        spike_guard.skip_update(self.model.parameters())
        self.skipped_updates += 1
        reasons = [name for name, flag in zip(spike_guard.SKIP_REASONS, flags.tolist(), strict=True) if flag]
        self.pending_skip = {
            'step': self.step + 1,
            'skipped_update': True,
            'reasons': reasons,
            'skipped_updates': self.skipped_updates,
            'gradient_norm_median': self.spike_guard.median(),
            'events': [
                {'rank': rank, 'event_id': int(row[0]), 'loss_nonfinite': bool(row[1]), 'cost_nonfinite': bool(row[2])}
                for rank, row in enumerate(ranks.tolist())
            ],
            'nonfinite_cost_layers_rank': guard.get('nonfinite_cost_layers', []),
        }

    def on_save_checkpoint(self, checkpoint):
        super().on_save_checkpoint(checkpoint)
        checkpoint['pilot'] = {
            'config': self.config,
            'step': self.step,
            'rng': rng_state(),
            'skipped_updates': self.skipped_updates,
            'solver_fallbacks': self.solver_fallbacks,
            'spike_guard': self.spike_guard.state(),
        }

    def is_restart_source(self, pilot):
        """True when a loaded checkpoint is this run's restart parent (config['restart_from'])."""
        record = self.config.get('restart_from') or {}
        return (
            bool(record.get('checkpoint_sha256'))
            and int(pilot['step']) == int(record.get('step', -1))
            and pilot['config'].get('name') == record.get('run')
            and pilot['config'].get('plan_sha256') == record.get('plan_sha256')
        )

    def on_load_checkpoint(self, checkpoint):
        super().on_load_checkpoint(checkpoint)
        pilot = checkpoint['pilot']
        saved = pilot['config']
        if self.is_restart_source(pilot):  # checked against the plan by restart.parent_record
            added = restart.add_new_parameters(
                checkpoint, self, self.config, parameter_groups(self.model, self.config.get('optimizer'))
            )
            if added:
                print(
                    f'mltr-train: restart_input_change: {len(added)} new parameter tensors at their initial values, '
                    f'no optimizer state: {added}',
                    flush=True,
                )
        else:
            if saved['plan_sha256'] != self.config['plan_sha256']:
                raise ValueError('Resume cannot change architecture, data, losses or schedule.')
            if saved['training_code_sha256'] != self.config['training_code_sha256']:
                raise ValueError('Training implementation changed across allocations; review before resuming.')
        self.skipped_updates = int(pilot.get('skipped_updates', 0))
        self.solver_fallbacks = int(pilot.get('solver_fallbacks', 0))
        self.spike_guard.restore(pilot.get('spike_guard', {}))
        if self.out is not None:
            spike_guard.Rollbacks(self.out, self.guard_settings).reset_momentum(
                checkpoint, int(pilot['step']), self.trainer is None or self.trainer.is_global_zero
            )
        restore_rng(pilot['rng'])


class PilotRecords(Callback):
    """updates.jsonl every update, metrics.jsonl every 50 updates (the train.fresh fields), checkpoints, guard
    rollbacks, wall-clock pause, gc.

    last.ckpt is written at every validation step (so each saved state has its validation round), at every retained
    step-NNNNNN.ckpt, at the last update and at a pause. W&B rows carry `pilot/step`, the plan's update count
    (a WSD branch continues its stable run's count), which is the W&B x-axis.
    """

    def __init__(self, out, keep_every, max_wall_seconds, started, validate_every=1000, guard=None):
        self.out, self.keep_every, self.max_wall_seconds, self.started = (
            Path(out),
            keep_every,
            max_wall_seconds,
            started,
        )
        self.validate_every = validate_every
        self.tick = None
        self.paused = False
        self.rollbacks = spike_guard.Rollbacks(self.out, guard or {})
        self.rollback_target = None
        self.failed = None
        self.replay = self.rollbacks.replay()

    def save(self, trainer, name):
        (self.out / 'checkpoints').mkdir(exist_ok=True)
        trainer.save_checkpoint(self.out / 'checkpoints' / name)

    def on_train_batch_start(self, trainer, module, batch, batch_idx):
        self.tick = time.monotonic()

    def write(self, trainer, name, row):
        if trainer.is_global_zero:
            with (self.out / name).open('a') as stream:
                stream.write(json.dumps(row) + '\n')

    def on_train_batch_end(self, trainer, module, outputs, batch, batch_idx):
        step, total = module.step, end_step(module.config)
        logged = {}
        if module.pending_skip is not None:  # an update skipped by the guard: one metrics.jsonl row each
            skip, module.pending_skip = module.pending_skip, None
            skip.update(
                loss=finite_or_none(module.last_loss), gradient_norm_before_clip=finite_or_none(module.gradient_norm)
            )
            logged.update(
                {
                    'train/skipped_updates': float(module.skipped_updates),
                    'train/skipped_update_event_id': float(skip['events'][0]['event_id']),
                }
            )
            if trainer.is_global_zero:
                print(
                    f'mltr-train: skipped update {step} ({", ".join(skip["reasons"])}): {json.dumps(skip)}', flush=True
                )
            self.write(trainer, 'metrics.jsonl', skip)
        update = {
            'step': step,
            'loss': finite_or_none(module.last_loss),
            'gradient_norm_before_clip': finite_or_none(module.gradient_norm),
            'gradient_norm_median': module.spike_guard.median(),
            'lr': module.last_lr,
            'event_id': int(batch[1]['event_id'].reshape(-1)[0]),
            'skipped_updates': module.skipped_updates,
            # the schedule and event order advance through skips: count the applied updates apart
            'applied_updates': step - module.offset - module.skipped_updates,
            **{key: finite_or_none(value) for key, value in module.update_row.items()},
        }
        if module.spike_guard.consecutive:
            update['guard_consecutive'] = module.spike_guard.consecutive
        if self.replay is not None and step <= self.replay['until']:  # updates re-run after a guard rollback
            update['rollback_replay'] = self.replay['index']
        self.write(trainer, 'updates.jsonl', update)
        if module.rollback is not None:  # the guard asked for a rollback: stop this run without saving
            request, module.rollback = module.rollback, None
            row = self.rollbacks.decide(trainer, request, module.config.get('restart_from'))
            if row['outcome'] == 'rollback':
                self.rollback_target = row
            else:
                self.failed = row
            trainer.should_stop = True
            return
        if self.rollbacks.ring_due(step, total, module.spike_guard):
            self.rollbacks.save_ring(trainer, step)
        logged.update(
            {
                f'train/update/{key}': float('nan') if update[key] is None else float(update[key])
                for key in ('loss', 'gradient_norm_before_clip', 'lr')
            }
        )
        if step % 50 == 0:
            row = {
                'step': step,
                'loss': finite_or_none(module.last_loss),
                'gradient_norm_before_clip': finite_or_none(module.gradient_norm),
                'lr': module.last_lr,
                'event_id': int(batch[1]['event_id'].reshape(-1)[0]),
                'step_seconds': time.monotonic() - self.tick,
                'elapsed_seconds_this_allocation': time.monotonic() - self.started,
                'skipped_updates': module.skipped_updates,
                'solver_fallbacks': module.solver_fallbacks,
            }
            logged.update(
                {f'train/{key}': float('nan') if value is None else float(value) for key, value in row.items()}
            )
            logged.update({f'train/final_{key}': value for key, value in module.last_terms.items()})
            self.write(trainer, 'metrics.jsonl', row)
            gc.collect()
        module.log_dict({'pilot/step': float(step), **logged}, on_step=True, rank_zero_only=True)
        pause = trainer.strategy.reduce_boolean_decision(
            time.monotonic() - self.started > self.max_wall_seconds and step < total, all=False
        )
        if self.keep_every and step % self.keep_every == 0:
            self.save(trainer, f'step-{step:06d}.ckpt')
        if (
            pause
            or step % self.validate_every == 0
            or step == total
            or (self.keep_every and step % self.keep_every == 0)
        ):
            self.save(trainer, 'last.ckpt')
        if pause:
            self.paused = True
            trainer.should_stop = True


def claim_rank_zero(rank):
    """Set Lightning's rank_zero_only.rank to this process's training rank. At import Lightning takes it from RANK,
    LOCAL_RANK or SLURM_PROCID; a 1-GPU run launched by a node's task of a multi-node allocation has SLURM_PROCID = node
    index, and only the DDP strategy resets it. With it non-zero, WandbLogger.experiment is a dummy: no W&B metrics,
    and the summary update at the end raised AttributeError, so the process exited 1 and result.json was not written
    (2026-11-05; same fix as spike-fix 1eee88c)."""
    rank_zero_only.rank = int(rank)


def training_code_sha256(config):
    """sha256 of the sources that set the training numerics (validation-only code is left out, so a change there
    does not block resuming a run)."""
    from ml_tracking.experiments.colliderml import (
        audited_losses,
        graph_attention,
        paper_model,
        parallel_matching,
        repair_model,
    )

    from ..data import pt_sidecars
    from . import optimizer, schedule

    code_paths = [
        Path(__file__),
        Path(schedule.__file__),
        process.source('train.loop'),
        Path(optimizer.__file__),
        Path(spike_guard.__file__),
        Path(restart.__file__),
        *(
            Path(module.__file__)
            for module in (
                audited_losses,
                graph_attention,
                paper_model,
                repair_model,
                maskformer_options,
                parallel_matching,
            )
        ),
    ]
    for option, module in (
        ('relational_encoder', 'relational_encoder'),
        ('rotary_geometry', 'rotary_window'),
        ('geometric_flex', 'rotary_window'),
        ('geometric_flex', 'geometric_flex'),
    ):
        if config['repair'].get(option):
            code_paths.append(Path(paper_model.__file__).with_name(f'{module}.py'))
    if config.get('switches'):
        code_paths += [Path(target_weights.__file__), Path(pt_sidecars.__file__)]
    if config.get('hit_features'):
        code_paths.append(Path(hit_features.__file__))
    if config.get('blocks') and not pu0_build.is_pu0(config):
        code_paths.append(Path(encoder_blocks.__file__))
    code_paths += pu0_build.code_files(config)
    return {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in dict.fromkeys(code_paths)}


def restart_source(args, plan, config, out):
    """The parent checkpoint of a plan with restart_from (path), recording it in config['restart_from']; None for
    a plan without restart_from or when a run is resumed (the record stays that of its config.json)."""
    expected = restart.expected_parent(plan)
    if args.resume:
        previous = (
            json.loads((out / 'config.json').read_text()).get('restart_from')
            if (out / 'config.json').exists()
            else None
        )
        if expected and not previous:
            raise ValueError('This run was not started with --restart-from; start it from its parent first.')
        if previous:
            config['restart_from'], config['restart_parent'] = previous, expected
        return None
    if not expected:
        if args.restart_from:
            raise ValueError('--restart-from needs a plan with restart_from (the plan starts from random weights).')
        return None
    source = args.restart_from or expected.get('asset')
    if not source:
        raise ValueError(
            f"This plan continues {expected['run']} at update {expected['step']} (released checkpoint sha256 "
            f"{expected.get('checkpoint_sha256')}). Pass --restart-from with that checkpoint: a file, for example "
            f"checkpoints/step-{int(expected['step']):06d}.ckpt of an mltr-train run of the plan {expected['run']}, "
            'or a models/manifest.json asset id (configs/restart_parents.json).'
        )
    path = restart.locate(source)
    # the earlier parent, or the run's own checkpoint of a continuation update written by its stage-1 plan
    config['restart_from'] = restart.parent_record(path, restart.accepted_parents(plan), config, schedule_for)
    config['restart_parent'] = expected
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument(
        '--resume',
        type=Path,
        help='A Lightning checkpoint of this run (checkpoints/last.ckpt, or the '
        'rollback target named in training_state.json).',
    )
    parser.add_argument(
        '--restart-from',
        help='For a plan with restart_from: the parent checkpoint (a file or a '
        'models/manifest.json asset id); starts a new run directory.',
    )
    parser.add_argument(
        '--stop-after-step',
        type=int,
        help='Stop after this update (the LR schedule stays that of the plan); for smoke tests and equivalence checks.',
    )
    parser.add_argument(
        '--tracker-checkpoint',
        type=Path,
        help='For a plan with blocks.refiner: the frozen tracker, a file or the checkpoint bundle '
        '(.tar) that holds it; the file must be the plan\'s tracker_checkpoint or its released '
        'weights export (pu0.refiner_blocks.resolve_tracker).',
    )
    parser.add_argument('--max-wall-seconds', type=float, default=8400)
    args = parser.parse_args()
    if args.restart_from and args.resume:
        raise ValueError('--restart-from starts a new run directory; later windows use --resume.')
    started = time.monotonic()
    check_plan(json.loads(args.config.read_text()))
    if not torch.cuda.is_available():
        raise ValueError('A CUDA GPU is required.')
    world, rank = int(os.environ.get('WORLD_SIZE', 1)), int(os.environ.get('RANK', 0))
    claim_rank_zero(rank)
    torch.set_num_threads(4)
    plan = paths.expand(json.loads(args.config.read_text()))
    if any(plan.get(key) for key in ('checkpoint', 'initialize_from', 'source_checkpoint')):
        raise ValueError('Fresh architecture trials cannot import pretrained tracker weights.')
    if plan.get('world_size', 1) != world:
        raise ValueError(f"Plan world_size {plan.get('world_size', 1)} does not match the launch ({world} ranks).")
    index = json.loads(Path(plan['cache']).read_text())
    if index['scope'] != 'complete_events' or len(index['splits']['train']) != plan['events']:
        raise ValueError('Fresh trial needs the exact complete-event training cohort.')
    config = {
        **plan,
        'cache_config': index['config'],
        'scope': 'complete_events',
        'fresh': True,
        'truth_scope': index['config'].get('truth_scope', 'standard'),
        'trainer': 'lightning',
        'dim': 256,
        'encoder_layers': int(plan.get('encoder_layers', 12)),
        'decoder_layers': int(plan.get('decoder_layers', 8)),
        'backend': 'flash',
        'contiguous_decoder_masks': bool(plan.get('contiguous_decoder_masks', False)),
        'plan_sha256': hashlib.sha256(args.config.read_bytes()).hexdigest(),
        'job_id': execution_id(),
        'initialization': 'random before first update',
        'validate_every': int(plan.get('validate_every', 1000)),
        'validation_events': int(plan.get('validation_events', 16)),
        'validation_events_large': int(plan.get('validation_events_large', 0)),
        'validate_large_every': int(plan.get('validate_large_every', 0)),
        'spike_guard': spike_guard.plan_guard(plan),
        'stop_after_step': args.stop_after_step,
    }
    if config['validate_every'] < 1 or config['validation_events'] < 1:
        raise ValueError('Validation cadence and event count must be positive.')
    for key in ('validation_events', 'validation_events_large'):
        if config[key] % world:
            raise ValueError(f'{key} {config[key]} must be a multiple of the {world} ranks (equal validation steps).')
    if config['validate_large_every'] % config['validate_every']:
        raise ValueError('validate_large_every must be a multiple of validate_every.')
    weights = (config.get('switches') or {}).get('target_weights')
    if weights and not config.get('pt_sidecars'):
        raise ValueError('The pT-weighted loss needs pt_sidecars in the plan.')
    parameters = config.get('param_sidecars') if pu0_build.needs_param_sidecars(config) else None
    if pu0_build.needs_param_sidecars(config) and not parameters:
        raise ValueError('The decoder-free token head needs param_sidecars in the plan.')
    if (config.get('blocks') or {}).get('refiner'):  # the frozen tracker of a Refiner run (a local file)
        from ml_tracking.experiments.colliderml.pu0 import refiner_blocks

        config['refiner_tracker'] = refiner_blocks.resolve_tracker(
            config['blocks']['refiner'], args.tracker_checkpoint, args.out
        )
        config['blocks'] = {
            **config['blocks'],
            'refiner': {**config['blocks']['refiner'], 'tracker_checkpoint': config['refiner_tracker']['path']},
        }
    end_step(config)
    args.out.mkdir(parents=True, exist_ok=True)
    if (args.out / 'checkpoints' / 'last.ckpt').exists() and not args.resume:
        raise ValueError('Use explicit same-architecture resume for an existing run.')
    branch = plan.get('wsd_branch')
    if branch:
        if plan.get('restart_from'):
            raise ValueError('A WSD branch does not combine with restart_from.')
        stable = torch.load(branch['from'], map_location='cpu', weights_only=False)['pilot']
        stable_config = stable['config']
        if stable_config.get('schedule_wsd', {}).get('decay_fraction', 1) != 0 or stable_config.get(
            'lr_scale', 1.0
        ) != plan.get('lr_scale', 1.0):
            raise ValueError('WSD branches start from a stable (decay_fraction 0) run with the same lr_scale.')
        if any(
            stable_config.get(k) != plan.get(k)
            for k in ('cache', 'seed', 'world_size', 'mode', 'encoder_mask', 'repair')
        ):
            raise ValueError("WSD branch must keep the stable run's data, seed, world size and model.")
        if not stable['step'] < plan['steps']:
            raise ValueError('Branch steps must extend past the source checkpoint step.')
        warmup = stable_config['schedule_config']['warmup_steps']  # as the stable run's scheduler was built
        config['branch_source'] = {
            'checkpoint': str(branch['from']),
            'step': stable['step'],
            'warmup_steps': warmup,
            'plan': stable_config['name'],
            'training_code_sha256': stable_config['training_code_sha256'],
        }
    # Record the schedule as built (a WSD branch reads its stable run's warmup_steps from here).
    config['schedule'] = 'wsd' if plan.get('schedule_wsd') or branch else 'paper'
    config['schedule_config'] = schedule_for(torch.optim.SGD([torch.nn.Parameter(torch.zeros(1))], lr=1.0), config)[1]
    model = build_tracker(config)
    if config.get('mapped_init'):
        config['initialization'] = model.mapped_init_provenance
    # A released plan records the hashes of the private code that trained it; they never match this code byte for
    # byte. They are kept as released_training_code_sha256 and only reported; the strict code check applies to
    # resuming a run that this trainer started (PilotTracker.on_load_checkpoint).
    config['training_code_sha256'] = training_code_sha256(config)
    if plan.get('training_code_sha256'):
        config['released_training_code_sha256'] = plan['training_code_sha256']
        if rank == 0:
            print(
                'mltr-train: the plan records the code of the released run (released_training_code_sha256); '
                'training with this repository\'s port of it.',
                flush=True,
            )
    if branch and config['branch_source']['training_code_sha256'] != config['training_code_sha256']:
        raise ValueError('WSD branch source was trained with different code.')
    parent = restart_source(args, plan, config, args.out)
    digest = hashlib.sha256()
    for name, parameter in model.named_parameters():
        digest.update(name.encode())
        digest.update(parameter.detach().numpy().tobytes())
    config['initial_parameter_sha256'] = digest.hexdigest()
    tracking = None
    if config.get('raw_validation'):
        tracking = acts_config(plan, config['raw_validation'], args.out / 'validation', config['validation_events'])
    tracker = PilotTracker(model, config, tracking, out=args.out)
    if rank == 0:
        (args.out / 'config.json').write_text(json.dumps(config, indent=2) + '\n')
    trainer_holder = []
    offset = config.get('branch_source', {}).get('step', 0)
    features = hit_features.Sidecars(config['hit_features']) if config.get('hit_features') else None
    records = PilotRecords(
        args.out,
        int(config.get('keep_checkpoints_every', 1000)),
        args.max_wall_seconds,
        started,
        config['validate_every'],
        guard=config['spike_guard'],
    )
    train = DataLoader(
        CachedEvents(
            index['splits']['train'], weights, config.get('pt_sidecars'), features=features, parameters=parameters
        ),
        batch_size=None,
        collate_fn=identity,
        num_workers=0,
        sampler=EventOrder(
            config['steps'],
            config['events'],
            config['seed'],
            world,
            rank,
            lambda: trainer_holder[0].global_step + offset,
            salt=records.rollbacks.salt(),
        ),
    )
    validation_entries = index['splits']['validation'][
        : max(config['validation_events'], config['validation_events_large'])
    ]
    validation = DataLoader(
        CachedEvents(
            validation_entries[rank::world], unit_weights=bool(weights), features=features, parameters=parameters
        ),
        batch_size=None,
        collate_fn=identity,
        num_workers=0,
    )
    out = args.out.resolve()
    try:
        study = out.relative_to(paths.ROOT / 'runs').parts[0]
    except ValueError:
        study = out.parent.name
    arguments = dict(
        entity=ENTITY,
        project=PROJECT,
        id=run_id(out, config),
        resume='allow',
        name=config['name'],
        group=study,
        job_type='finder',
        dir=os.environ.get('WANDB_DIR', str(paths.ROOT / 'wandb')),
        config={**config, 'run_dir': str(out)},
    )
    if rank == 0:  # WANDB_MODE (default disabled); online falls back to offline (wandb_log.init)
        run = wandb_log.init(arguments)
        run.define_metric('pilot/step')
        run.define_metric('*', step_metric='pilot/step')
        logger = WandbLogger(experiment=run)
    else:
        logger = WandbLogger(project=PROJECT)
    # The event order restarts at the restored update by construction (EventOrder), not by dataloader state.
    warnings.filterwarnings('ignore', message="You're resuming from a checkpoint that ended before the epoch ended")
    # torchrun owns the processes (not SLURM, whose srun launches one task): take ranks from its environment.
    from lightning.pytorch.plugins.environments import LightningEnvironment, TorchElasticEnvironment

    environment = TorchElasticEnvironment() if world > 1 else LightningEnvironment()
    trainer = L.Trainer(
        accelerator='gpu',
        devices=world,
        strategy='ddp' if world > 1 else 'auto',
        plugins=[environment],
        precision='bf16-mixed',
        max_steps=end_step(config) - offset,
        max_epochs=-1,
        val_check_interval=config['validate_every'],
        check_val_every_n_epoch=None,
        num_sanity_val_steps=0,
        log_every_n_steps=1,
        enable_checkpointing=False,
        enable_progress_bar=False,
        enable_model_summary=False,
        use_distributed_sampler=False,
        logger=logger,
        callbacks=[records],
        default_root_dir=out,
    )
    trainer_holder.append(trainer)
    trainer.fit(tracker, train, validation, ckpt_path=parent or args.resume)
    if not trainer.is_global_zero:
        return
    step = tracker.step
    status = (
        'complete'
        if step == config['steps'] and not records.paused
        else 'stopped'
        if step == end_step(config) and not records.paused
        else 'paused'
    )
    result = {
        'state': status,
        'step': step,
        'total_steps': config['steps'],
        'plan_sha256': config['plan_sha256'],
        'skipped_updates': tracker.skipped_updates,
        'applied_updates': step - tracker.offset - tracker.skipped_updates,
        'rollbacks': records.rollbacks.count(),
    }
    if records.rollback_target is not None:  # continue with --resume <resume_from>
        result.update(state='rollback', resume_from=records.rollback_target['target'], rollback=records.rollback_target)
    elif records.failed is not None:
        result.update(state='failed', rollback=records.failed)
    (args.out / 'training_state.json').write_text(json.dumps(result) + '\n')
    logger.experiment.summary.update({f'training_state/{k}': v for k, v in result.items()})
    logger.experiment.finish()
    if result['state'] == 'complete':
        (args.out / 'result.json').write_text(json.dumps(result) + '\n')


if __name__ == '__main__':
    main()
