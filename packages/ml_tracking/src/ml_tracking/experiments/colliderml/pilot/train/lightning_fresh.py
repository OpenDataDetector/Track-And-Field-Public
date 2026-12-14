"""Fresh training on Lightning with the train.fresh recipe and in-loop common ACTS validation.

Same plan JSON as mltr-train-fresh and the same optimisation: Lion (weight decay 1e-5), the paper OneCycle or WSD
schedule stepped per update, bf16 autocast, gradient-norm clipping at 0.1, the resume-independent event order
event_index(step * world + rank), one event per rank per update and DDP gradient averaging. On top of that every
validation round (every `validate_every` updates) logs the loss, the exclusive-assignment diagnostic and the common
ACTS metrics (`val/acts/{proto,kf}/{efficiency,fake_rate,duplicate_rate}`) on the first `validation_events` raw
validation events (ColliderMLModel). Launch under torchrun for more than one GPU; resume with --resume last.ckpt.

A plan with a key that this trainer does not apply is refused before anything is built (check_plan). The released
run configs in configs/maskformer and configs/pu0_ablation are such plans: they were trained with private code
(optimizer scope, spike guard, pT target weights, restarts, cluster features, WSD in absolute steps).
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

from ml_tracking.experiments.colliderml import encoder_blocks, maskformer_options
from ml_tracking.experiments.colliderml.model import ColliderMLModel
from ml_tracking.experiments.colliderml.paper_model import build_model, encoder_mask_arguments
from ml_tracking.experiments.colliderml.repair_model import configure_repair

from .. import paths, process, wandb_log
from ..execution import execution_id
from ..wandb_log import ENTITY, PROJECT, run_id
from .loop import aggregate, move
from .schedule import event_index, paper_scheduler, restore_rng, rng_state, wsd_scheduler

# Plan keys that this trainer reads and applies.
APPLIED_KEYS = frozenset({
    'name', 'cache', 'events', 'steps', 'seed', 'world_size', 'mode', 'encoder_layers', 'decoder_layers',
    'contiguous_decoder_masks', 'sparse_matching_costs', 'assignment_solver', 'encoder_mask', 'repair', 'maskformer',
    'blocks', 'lr_scale', 'schedule_wsd', 'wsd_branch', 'validate_every', 'validation_events', 'raw_validation',
    'keep_checkpoints_every', 'acts_min_measurements', 'acts_every_n_validations', 'acts_working_points',
    'acts_threads', 'acts_keep_artifacts', 'acts_report', 'checkpoint', 'initialize_from', 'source_checkpoint'})
SCHEDULE_WSD_KEYS = frozenset({'warmup_fraction', 'decay_fraction'})
# Keys of a run's saved config.json that this trainer writes itself: a plan may carry them, and their values are
# replaced. The ones with a fixed value here must agree with it.
WRITTEN_KEYS = frozenset({
    'cache_config', 'truth_scope', 'plan_sha256', 'job_id', 'initialization', 'schedule', 'schedule_config',
    'training_code_sha256', 'initial_parameter_sha256'})
FIXED_VALUES = {'dim': 256, 'backend': 'flash', 'trainer': 'lightning', 'scope': 'complete_events', 'fresh': True}
# Records and notes in the released run configs (configs/maskformer) that describe the data or the run's history.
RECORD_KEYS = frozenset({
    'filter_dir', 'manifest', 'hit_filter', 'pileup_collisions', 'new_cut_source_graphs_checked', 'release_config',
    'release_config_sha256', 'shared_parameter_sha256', 'from_scratch_note', 'restart_data_change',
    'restart_input_change', 'restart_memory_change', 'restart_window_change'})


def unsupported_plan_keys(plan):
    """Keys of `plan` that ask for something this trainer does not do, as sorted key paths.

    The released PU200 run configs were written by private training trees and name an optimizer scope, a spike
    guard, pT target weights, restarts, cluster features, large validation rounds and a schedule in absolute steps.
    None of that code is here, so such a plan is refused instead of being trained with another recipe."""
    unsupported = sorted(set(plan) - APPLIED_KEYS - WRITTEN_KEYS - RECORD_KEYS - set(FIXED_VALUES))
    unsupported += [f'{key}={plan[key]!r} (this trainer uses {value!r})' for key, value in FIXED_VALUES.items()
                    if key in plan and plan[key] != value]
    schedule = plan.get('schedule_wsd')
    if isinstance(schedule, dict):
        unsupported += [f'schedule_wsd.{key}' for key in sorted(set(schedule) - SCHEDULE_WSD_KEYS)]
    return unsupported


def check_plan(plan):
    unsupported = unsupported_plan_keys(plan)
    if unsupported:
        raise ValueError(
            'This trainer does not apply these plan keys: ' + ', '.join(unsupported) + '. It trains with Lion '
            '(weight decay 1e-5 on every parameter) and the OneCycle or fraction-based WSD schedule; it has no '
            'restart from another run, spike guard, pT target weights or cluster features. The released checkpoints '
            'were trained with private code that applies these keys (packages/ml_tracking/README.md). To train with '
            'the recipe of this trainer, remove the keys from a copy of the plan.')


def acts_config(plan, raw, output, events):
    """Evaluation settings shared by pilot Lightning validation runs."""
    config = {'raw_dir': str(raw), 'output_dir': str(output), 'repo_dir': str(paths.REPO),
              'eval_python': str(paths.EVAL_PYTHON), 'max_events': events, 'object_threshold': .3, 'mask_threshold': .5,
              'min_measurements': int(plan.get('acts_min_measurements', DEFAULT_MIN_MEASUREMENTS)),
              'every_n_validations': int(plan.get('acts_every_n_validations', 1)), 'timeout_seconds': 1800}
    for name in ('working_points', 'threads', 'keep_artifacts', 'report'):
        if f'acts_{name}' in plan:
            config[name] = plan[f'acts_{name}']
    return config


class CachedEvents(Dataset):
    """Prepared cache entries of one split; item i is the cached (inputs, targets) of entry i (mmap, LRU of 64)."""

    def __init__(self, entries):
        self.entries = entries
        self.loaded = OrderedDict()

    def __len__(self):
        return len(self.entries)

    def __getitem__(self, item):
        path = self.entries[item]['path']
        if path not in self.loaded:
            self.loaded[path] = torch.load(path, mmap=True, weights_only=True)
            if len(self.loaded) > 64:
                self.loaded.popitem(last=False)
        self.loaded.move_to_end(path)
        return self.loaded[path]


class EventOrder(Sampler):
    """event_index(step * world + rank) for step = start(), ..., total - 1; `start` is read when iteration begins,
    so a resumed fit continues the order at the restored step without replaying earlier events."""

    def __init__(self, total, events, seed, world, rank, start):
        self.total, self.events, self.seed, self.world, self.rank, self.start = total, events, seed, world, rank, start

    def __len__(self):
        return self.total

    def __iter__(self):
        for step in range(self.start(), self.total):
            yield event_index(step * self.world + self.rank, self.events, self.seed)


def identity(item):
    return item


def build_tracker(config):
    """train.fresh.build_fresh with the plan's size: `encoder_layers` / `decoder_layers` default to the paper's
    12 / 8 (dim stays 256: eight heads of 32 carry the rotary frequencies), so a plan without them builds, and
    seeds, exactly the train.fresh model. The plan key `contiguous_decoder_masks` (default False, so a plan without it
    builds the same model as before) makes the decoder masks contiguous before torch SDPA: same parameters, loss and
    matching, a fused CUDA kernel instead of the math path for the transposed mask. The plan key `blocks` selects
    encoder attention blocks (encoder_blocks: dynamic_knn); an unknown key raises."""
    torch.manual_seed(config['seed'])
    model = build_model(mode=config['mode'], num_queries=config['cache_config']['queries'], dim=config['dim'],
                        encoder_layers=config['encoder_layers'], decoder_layers=config['decoder_layers'],
                        backend='flash', contiguous_decoder_masks=bool(config.get('contiguous_decoder_masks', False)),
                        sparse_matching_costs=config.get('sparse_matching_costs', False),
                        assignment_solver=config.get('assignment_solver', 'scipy'),
                        **encoder_mask_arguments(config.get('encoder_mask'), config['mode']))
    configure_repair(model, config['repair'])
    maskformer_options.apply(model, config.get('maskformer'))
    encoder_blocks.apply(model, config.get('blocks'))
    return model


def schedule_for(optimizer, config):
    """The plan's per-update schedule on `optimizer`: WSD branch, WSD, or the paper OneCycle (as train.fresh)."""
    scale = float(config.get('lr_scale', 1.0))
    wsd, source = config.get('schedule_wsd'), config.get('branch_source')
    if source:
        return wsd_scheduler(optimizer, config['steps'], 'tracking', scale,
                             warmup_steps=source['warmup_steps'], decay_start=source['step'])
    if wsd:
        return wsd_scheduler(optimizer, config['steps'], 'tracking', scale,
                             warmup_fraction=float(wsd.get('warmup_fraction', 0.015)),
                             decay_fraction=float(wsd.get('decay_fraction', 0.2)))
    return paper_scheduler(optimizer, config['steps'], 'tracking', scale=scale)


class PilotTracker(ColliderMLModel):
    """ColliderMLModel with the pilot optimiser, schedule, clipping and event handling."""

    def __init__(self, model, config, tracking_validation=None, out=None):
        super().__init__(config['name'], model, lrs_config={}, optimizer='Lion', tracking_validation=tracking_validation)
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

    @property
    def step(self):
        """Update count on the plan's schedule (a WSD branch continues its stable run's count)."""
        return self.global_step + self.offset

    def transfer_batch_to_device(self, batch, device, dataloader_idx):
        return move(batch, device)

    def configure_optimizers(self):
        optimizer = Lion(self.model.parameters(), lr=1e-5, weight_decay=1e-5)
        scheduler, _ = schedule_for(optimizer, self.config)
        return {'optimizer': optimizer, 'lr_scheduler': {'scheduler': scheduler, 'interval': 'step'}}

    def on_train_start(self):
        source = self.config.get('branch_source')
        if source and self.global_step == 0:
            # WSD decay branch: continue the stable run's weights, optimizer and RNG from its checkpoint.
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

    def training_step(self, batch, batch_idx):
        inputs, targets = batch
        outputs = self.model(inputs)
        losses = self.model.loss(outputs, targets)[0]
        loss = aggregate(losses)
        if not torch.isfinite(loss):
            raise RuntimeError(f'Nonfinite training loss at update {self.step + 1}.')
        self.last_loss, self.last_lr = loss.detach(), self.trainer.optimizers[0].param_groups[0]['lr']
        if (self.step + 1) % 50 == 0:  # final-layer loss terms for the 50-update W&B row
            self.last_terms = {f'{task}_{name}': float(value.detach()) for task, terms in losses['final'].items()
                               for name, value in terms.items()}
        return loss

    def on_validation_epoch_end(self):
        self.log('pilot/step', float(self.step), on_step=False, on_epoch=True, sync_dist=False)
        super().on_validation_epoch_end()
        if self.out is not None and self.trainer.is_global_zero:
            row = {'step': self.step, **{key: float(value) for key, value in self.trainer.callback_metrics.items()
                                         if key.startswith('val/')}}
            with (self.out/'validation.jsonl').open('a') as stream:
                stream.write(json.dumps(row)+'\n')

    def configure_gradient_clipping(self, optimizer, gradient_clip_val=None, gradient_clip_algorithm=None):
        self.gradient_norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), .1, error_if_nonfinite=True)

    def on_save_checkpoint(self, checkpoint):
        super().on_save_checkpoint(checkpoint)
        checkpoint['pilot'] = {'config': self.config, 'step': self.step, 'rng': rng_state()}

    def on_load_checkpoint(self, checkpoint):
        super().on_load_checkpoint(checkpoint)
        saved = checkpoint['pilot']['config']
        if saved['plan_sha256'] != self.config['plan_sha256']:
            raise ValueError('Resume cannot change architecture, data, losses or schedule.')
        if saved['training_code_sha256'] != self.config['training_code_sha256']:
            raise ValueError('Training implementation changed across allocations; review before resuming.')
        restore_rng(checkpoint['pilot']['rng'])


class PilotRecords(Callback):
    """metrics.jsonl every 50 updates (the train.fresh fields), checkpoints, wall-clock pause, gc.

    last.ckpt is written at every validation step (so each saved state has its validation round), at every retained
    step-NNNNNN.ckpt, at the final update and at a pause. W&B rows carry `pilot/step`, the plan's update count
    (a WSD branch continues its stable run's count), which is the W&B x-axis.
    """

    def __init__(self, out, keep_every, max_wall_seconds, started, validate_every=1000):
        self.out, self.keep_every, self.max_wall_seconds, self.started = Path(out), keep_every, max_wall_seconds, started
        self.validate_every = validate_every
        self.tick = None
        self.paused = False

    def save(self, trainer, name):
        (self.out/'checkpoints').mkdir(exist_ok=True)
        trainer.save_checkpoint(self.out/'checkpoints'/name)

    def on_train_batch_start(self, trainer, module, batch, batch_idx):
        self.tick = time.monotonic()

    def on_train_batch_end(self, trainer, module, outputs, batch, batch_idx):
        step, total = module.step, module.config['steps']
        if step % 50 == 0:
            row = {'step': step, 'loss': float(module.last_loss), 'gradient_norm_before_clip': float(module.gradient_norm),
                   'lr': module.last_lr, 'event_id': int(batch[1]['event_id'].reshape(-1)[0]),
                   'step_seconds': time.monotonic()-self.tick, 'elapsed_seconds_this_allocation': time.monotonic()-self.started}
            module.log_dict({'pilot/step': float(step), **{f'train/{key}': float(value) for key, value in row.items()},
                             **{f'train/final_{key}': value for key, value in module.last_terms.items()}},
                            on_step=True, rank_zero_only=True)
            if trainer.is_global_zero:
                with (self.out/'metrics.jsonl').open('a') as stream:
                    stream.write(json.dumps(row)+'\n')
            gc.collect()
        pause = trainer.strategy.reduce_boolean_decision(
            time.monotonic()-self.started > self.max_wall_seconds and step < total, all=False)
        if self.keep_every and step % self.keep_every == 0:
            self.save(trainer, f'step-{step:06d}.ckpt')
        if pause or step % self.validate_every == 0 or step == total or (self.keep_every and step % self.keep_every == 0):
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


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--resume', type=Path, help='A Lightning checkpoint of this run (checkpoints/last.ckpt).')
    parser.add_argument('--max-wall-seconds', type=float, default=8400)
    args = parser.parse_args()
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
    config = {**plan, 'cache_config': index['config'], 'scope': 'complete_events', 'fresh': True,
              'truth_scope': index['config'].get('truth_scope', 'standard'), 'trainer': 'lightning',
              'dim': 256, 'encoder_layers': int(plan.get('encoder_layers', 12)),
              'decoder_layers': int(plan.get('decoder_layers', 8)), 'backend': 'flash',
              'contiguous_decoder_masks': bool(plan.get('contiguous_decoder_masks', False)), 'plan_sha256': hashlib.sha256(args.config.read_bytes()).hexdigest(),
              'job_id': execution_id(), 'initialization': 'random before first update',
              'validate_every': int(plan.get('validate_every', 1000)), 'validation_events': int(plan.get('validation_events', 16))}
    if config['validate_every'] < 1 or config['validation_events'] < 1:
        raise ValueError('Validation cadence and event count must be positive.')
    args.out.mkdir(parents=True, exist_ok=True)
    if (args.out/'checkpoints'/'last.ckpt').exists() and not args.resume:
        raise ValueError('Use explicit same-architecture resume for an existing run.')
    branch = plan.get('wsd_branch')
    if branch:
        stable = torch.load(branch['from'], map_location='cpu', weights_only=False)['pilot']
        stable_config = stable['config']
        if stable_config.get('schedule_wsd', {}).get('decay_fraction', 1) != 0 or \
                stable_config.get('lr_scale', 1.0) != plan.get('lr_scale', 1.0):
            raise ValueError('WSD branches start from a stable (decay_fraction 0) run with the same lr_scale.')
        if any(stable_config.get(k) != plan.get(k) for k in ('cache', 'seed', 'world_size', 'mode', 'encoder_mask', 'repair')):
            raise ValueError("WSD branch must keep the stable run's data, seed, world size and model.")
        if not stable['step'] < plan['steps']:
            raise ValueError('Branch steps must extend past the source checkpoint step.')
        warmup = stable_config['schedule_config']['warmup_steps']  # as the stable run's scheduler was built
        config['branch_source'] = {'checkpoint': str(branch['from']), 'step': stable['step'], 'warmup_steps': warmup,
                                   'plan': stable_config['name'],
                                   'training_code_sha256': stable_config['training_code_sha256']}
    # Record the schedule as built (a WSD branch reads its stable run's warmup_steps from here).
    config['schedule'] = 'wsd' if plan.get('schedule_wsd') or branch else 'paper'
    config['schedule_config'] = schedule_for(torch.optim.SGD([torch.nn.Parameter(torch.zeros(1))], lr=1.0), config)[1]
    model = build_tracker(config)
    from ml_tracking.experiments.colliderml import audited_losses, graph_attention, paper_model, repair_model
    # Sources that set the training numerics. Validation-only code (model.py validation hooks,
    # tracking_validation.py) is left out so a change there does not block resuming a run.
    code_paths = [Path(__file__), process.source('train.schedule'), process.source('train.loop'),
                  *(Path(module.__file__) for module in (audited_losses, graph_attention, paper_model, repair_model,
                                                         maskformer_options))]
    for option, module in (('relational_encoder', 'relational_encoder'), ('rotary_geometry', 'rotary_window'),
                           ('geometric_flex', 'rotary_window'), ('geometric_flex', 'geometric_flex'),
                           ('parallel_matching', 'parallel_matching')):
        if config['repair'].get(option):
            code_paths.append(Path(paper_model.__file__).with_name(f'{module}.py'))
    if config.get('blocks'):
        code_paths.append(Path(encoder_blocks.__file__))
    config['training_code_sha256'] = {path.name: hashlib.sha256(path.read_bytes()).hexdigest()
                                      for path in dict.fromkeys(code_paths)}
    if branch and config['branch_source']['training_code_sha256'] != config['training_code_sha256']:
        raise ValueError('WSD branch source was trained with different code.')
    digest = hashlib.sha256()
    for name, parameter in model.named_parameters():
        digest.update(name.encode())
        digest.update(parameter.detach().numpy().tobytes())
    config['initial_parameter_sha256'] = digest.hexdigest()
    tracking = None
    if config.get('raw_validation'):
        tracking = acts_config(plan, config['raw_validation'], args.out/'validation', config['validation_events'])
    tracker = PilotTracker(model, config, tracking, out=args.out)
    if rank == 0:
        (args.out/'config.json').write_text(json.dumps(config, indent=2)+'\n')
    trainer_holder = []
    offset = config.get('branch_source', {}).get('step', 0)
    train = DataLoader(CachedEvents(index['splits']['train']), batch_size=None, collate_fn=identity, num_workers=0,
                       sampler=EventOrder(config['steps'], config['events'], config['seed'], world, rank,
                                          lambda: trainer_holder[0].global_step + offset))
    validation_entries = index['splits']['validation'][:config['validation_events']]
    validation = DataLoader(CachedEvents(validation_entries[rank::world]), batch_size=None, collate_fn=identity,
                            num_workers=0)
    out = args.out.resolve()
    try:
        study = out.relative_to(paths.ROOT/'runs').parts[0]
    except ValueError:
        study = out.parent.name
    arguments = dict(entity=ENTITY, project=PROJECT, id=run_id(out, config), resume='allow', name=config['name'],
                     group=study, job_type='finder', dir=os.environ.get('WANDB_DIR', str(paths.ROOT/'wandb')),
                     config={**config, 'run_dir': str(out)})
    if rank == 0:  # WANDB_MODE (default disabled); online falls back to offline (wandb_log.init)
        run = wandb_log.init(arguments)
        run.define_metric('pilot/step')
        run.define_metric('*', step_metric='pilot/step')
        logger = WandbLogger(experiment=run)
    else:
        logger = WandbLogger(project=PROJECT)
    records = PilotRecords(out, int(config.get('keep_checkpoints_every', 1000)), args.max_wall_seconds, started,
                           config['validate_every'])
    # The event order restarts at the restored update by construction (EventOrder), not by dataloader state.
    warnings.filterwarnings('ignore', message="You're resuming from a checkpoint that ended before the epoch ended")
    # torchrun owns the processes (not SLURM, whose srun launches one task): take ranks from its environment.
    from lightning.pytorch.plugins.environments import LightningEnvironment, TorchElasticEnvironment
    environment = TorchElasticEnvironment() if world > 1 else LightningEnvironment()
    trainer = L.Trainer(accelerator='gpu', devices=world, strategy='ddp' if world > 1 else 'auto', plugins=[environment],
                        precision='bf16-mixed',
                        max_steps=config['steps']-offset, max_epochs=-1, val_check_interval=config['validate_every'],
                        check_val_every_n_epoch=None, num_sanity_val_steps=0, log_every_n_steps=50,
                        enable_checkpointing=False, enable_progress_bar=False, enable_model_summary=False,
                        use_distributed_sampler=False, logger=logger, callbacks=[records], default_root_dir=out)
    trainer_holder.append(trainer)
    trainer.fit(tracker, train, validation, ckpt_path=args.resume)
    if not trainer.is_global_zero:
        return
    step = tracker.step
    status = 'complete' if step == config['steps'] and not records.paused else 'paused'
    result = {'state': status, 'step': step, 'total_steps': config['steps'], 'plan_sha256': config['plan_sha256']}
    (args.out/'training_state.json').write_text(json.dumps(result)+'\n')
    logger.experiment.summary.update({f'training_state/{k}': v for k, v in result.items()})
    logger.experiment.finish()
    if status == 'complete':
        (args.out/'result.json').write_text(json.dumps(result)+'\n')


if __name__ == '__main__':
    main()
