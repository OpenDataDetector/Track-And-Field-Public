"""One pileup-curriculum stage: weights-only transfer from the previous stage, fresh Lion, scaled paper schedule.

Copy-and-adapt of train/fresh.py. The plan JSON carries a `curriculum`
block; everything outside it is the fresh recipe:

  "curriculum": {"initialize_from": "<previous stage>/checkpoint.pt", "lr_peak_scale": 0.33,
                 "warmup_pct": 0.1, "stage_index": 1,
                 "earlier_levels": [{"level": "pu0", "cache": "...", "raw_validation": "..."}]}

The model is built exactly as the fresh trainer builds it (build_fresh), then
`initialize_weights(..., expand_queries=True)` copies the source weights and
preserves the learned query prefix when the target capacity is larger. Optimizer,
scheduler and RNG are fresh. The OneCycle schedule keeps the paper initial/max/end
ratios, so lr_peak_scale multiplies all three learning rates together (with the
paper tracking.yaml and 0.33: initial 3.3e-6, peak 1.65e-5, end 3.3e-6; the
initial and end values are not held at their paper absolutes), and pct_start is
replaced by warmup_pct. This joint scaling is deliberate. After the stage completes, the finder-only backward-transfer
scoring runs in the same allocation when enough wall time remains; otherwise it
is marked deferred and the chain driver runs score/backward_transfer.py.

Plans without a `curriculum` block are refused: use mltr-train-fresh.
"""

import argparse
import gc
import hashlib
import json
import os
import time
from collections import OrderedDict
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import torch
from lion_pytorch import Lion
from tracking_core.schema import RunMeta

from ml_tracking.experiments.colliderml.checkpoint_format import contents
from ml_tracking.experiments.colliderml.initialization import initialize_weights
from ml_tracking.experiments.colliderml.paper_model import reference_config
from ml_tracking.experiments.colliderml.prediction_writer import CanonicalPredictionWriter

from .. import paths, process
from .fresh import build_fresh
from .loop import aggregate, metrics, move
from .schedule import event_index, restore_rng, rng_state

LEGACY_KEYS = ('checkpoint', 'initialize_from', 'source_checkpoint')


def validate_plan(plan):
    """Return the curriculum block or raise; the fresh trainer owns plans without one."""
    if any(plan.get(key) for key in LEGACY_KEYS):
        raise ValueError('Curriculum stages declare their source inside the curriculum block only.')
    curriculum = plan.get('curriculum')
    if not isinstance(curriculum, dict):
        raise ValueError('Plan has no curriculum block; use mltr-train-fresh for fresh runs.')
    required = {'initialize_from', 'lr_peak_scale', 'warmup_pct', 'stage_index'}
    if not required <= set(curriculum):
        raise ValueError(f'Curriculum block requires {sorted(required)}.')
    scale, warmup = curriculum['lr_peak_scale'], curriculum['warmup_pct']
    if not (isinstance(scale, int | float) and 0 < scale <= 1):
        raise ValueError('lr_peak_scale must lie in (0, 1].')
    if not (isinstance(warmup, int | float) and 0 < warmup < 1):
        raise ValueError('warmup_pct must lie in (0, 1).')
    if not (isinstance(curriculum['stage_index'], int) and curriculum['stage_index'] >= 1):
        raise ValueError('stage_index counts transfers from the fresh first stage and starts at 1.')
    for level in curriculum.get('earlier_levels', []):
        if not {'level', 'cache', 'raw_validation'} <= set(level):
            raise ValueError('Each earlier level needs level, cache and raw_validation.')
    return curriculum


def curriculum_scheduler(optimizer, total_steps, experiment, lr_peak_scale, warmup_pct):
    """Paper OneCycle with every learning rate scaled by lr_peak_scale and a longer warm-up.

    div_factor and final_div_factor are unchanged from schedule.paper_scheduler,
    so initial:max:end keep the paper ratios; only the absolute level and pct_start move.
    """
    paper = reference_config(f'{experiment}.yaml')['model']['lrs_config']
    config = {
        'initial': float(paper['initial']) * lr_peak_scale,
        'max': float(paper['max']) * lr_peak_scale,
        'end': float(paper['end']) * lr_peak_scale,
        'pct_start': float(warmup_pct),
        'lr_peak_scale': float(lr_peak_scale),
        'warmup_pct': float(warmup_pct),
        'paper': {key: float(paper[key]) for key in ('initial', 'max', 'end', 'pct_start')},
    }
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=config['max'],
        total_steps=total_steps,
        div_factor=float(paper['max']) / float(paper['initial']),
        final_div_factor=float(paper['initial']) / float(paper['end']),
        pct_start=config['pct_start'],
    )
    return scheduler, config


def source_config(checkpoint):
    state = torch.load(checkpoint, map_location='cpu', weights_only=False, mmap=True)
    config, step, _ = contents(state)
    del state
    return config, step


def stage_initialization(model, plan, config, curriculum):
    """Transfer weights and return the config fields that record the transfer."""
    checkpoint = Path(curriculum['initialize_from'])
    if not checkpoint.is_file():
        raise ValueError(f'Source checkpoint {checkpoint} does not exist.')
    source, step = source_config(checkpoint)
    if source.get('mode') != config['mode']:
        raise ValueError('Curriculum stage cannot change the model mode.')
    if source.get('encoder_mask') != config.get('encoder_mask'):
        raise ValueError('Curriculum stage cannot change the encoder_mask.')
    if step != source.get('steps'):
        raise ValueError('Curriculum stage requires the completed previous stage checkpoint.')
    if source.get('stage_index', 0) != curriculum['stage_index'] - 1:
        raise ValueError('stage_index must follow the source checkpoint stage.')
    provenance = initialize_weights(model, checkpoint, config, expand_queries=True)
    return {
        'initialization': provenance,
        'source_checkpoint_sha256': provenance['sha256'],
        'stage_index': curriculum['stage_index'],
        'source_total_updates': int(source.get('source_total_updates', 0)) + step,
        'source_plan_sha256': source.get('plan_sha256'),
        'source_name': source.get('name'),
        'source_repair': source.get('repair'),
        'source_pileup_collisions': source.get('pileup_collisions'),
    }


def parameter_digest(model):
    digest = hashlib.sha256()
    for name, parameter in model.named_parameters():
        digest.update(name.encode())
        digest.update(parameter.detach().cpu().numpy().tobytes())
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--resume', type=Path)
    parser.add_argument('--max-wall-seconds', type=float, default=8400)
    parser.add_argument(
        '--scoring-reserve-seconds',
        type=float,
        default=1500,
        help='Backward-transfer scoring runs in this allocation only if at least this much of --max-wall-seconds remains.',
    )
    parser.add_argument('--scoring-events', type=int, default=128)
    args = parser.parse_args()
    if not os.environ.get('SLURM_JOB_ID') or not torch.cuda.is_available():
        raise ValueError('A CUDA GPU is required.')
    started = time.monotonic()
    torch.set_num_threads(4)
    plan = paths.expand(json.loads(args.config.read_text()))
    curriculum = validate_plan(plan)
    plan_sha = hashlib.sha256(args.config.read_bytes()).hexdigest()
    index = json.loads(Path(plan['cache']).read_text())
    if index['scope'] != 'complete_events' or len(index['splits']['train']) != plan['events']:
        raise ValueError('Curriculum stage needs the exact complete-event training cohort.')
    config = {
        **plan,
        'cache_config': index['config'],
        'scope': 'complete_events',
        'fresh': False,
        'truth_scope': index['config'].get('truth_scope', 'standard'),
        'dim': 256,
        'encoder_layers': 12,
        'decoder_layers': 8,
        'backend': 'flash',
        'contiguous_decoder_masks': False,
        'plan_sha256': plan_sha,
        'job_id': os.environ['SLURM_JOB_ID'],
        'initialization': 'weights-only transfer from the previous curriculum stage; fresh optimizer, schedule and RNG',
    }
    args.out.mkdir(parents=True, exist_ok=True)
    if (args.out / 'checkpoint.pt').exists() and not args.resume:
        raise ValueError('Use explicit same-architecture resume for an existing run.')
    model = build_fresh(config)
    from ml_tracking.experiments.colliderml import (
        audited_losses,
        graph_attention,
        initialization,
        paper_model,
        repair_model,
    )

    code_paths = [
        Path(__file__),
        process.source('train.fresh'),
        process.source('train.schedule'),
        *(
            Path(module.__file__)
            for module in (initialization, audited_losses, graph_attention, paper_model, repair_model)
        ),
    ]
    config['training_code_sha256'] = {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in code_paths}
    scoring_path = process.source('score.backward_transfer')
    config['scoring_code_sha256'] = hashlib.sha256(scoring_path.read_bytes()).hexdigest()
    config['initial_parameter_sha256'] = parameter_digest(model)
    if args.resume:
        source = torch.load(args.resume, map_location='cpu', weights_only=False)
        if source['config']['plan_sha256'] != plan_sha:
            raise ValueError('Resume cannot change architecture, data, losses or schedule.')
        if source['config'].get('training_code_sha256') != config['training_code_sha256']:
            raise ValueError('Training implementation changed across allocations; review before resuming.')
        for key in (
            'initialization',
            'source_checkpoint_sha256',
            'stage_index',
            'source_total_updates',
            'source_plan_sha256',
            'source_name',
            'source_repair',
            'source_pileup_collisions',
            'transferred_parameter_sha256',
        ):
            config[key] = source['config'][key]
    else:
        config.update(stage_initialization(model, plan, config, curriculum))
        config['transferred_parameter_sha256'] = parameter_digest(model)
    model.cuda()
    optimizer = Lion(model.parameters(), lr=1e-5, weight_decay=1e-5)
    scheduler, schedule = curriculum_scheduler(
        optimizer, config['steps'], 'tracking', curriculum['lr_peak_scale'], curriculum['warmup_pct']
    )
    config.update(schedule='paper_scaled', schedule_config=schedule)
    step = 0
    if args.resume:
        model.load_state_dict(source['model'], strict=True)
        optimizer.load_state_dict(source['optimizer'])
        scheduler.load_state_dict(source['scheduler'])
        restore_rng(source['rng'])
        step = source['step']
        del source
    (args.out / 'config.json').write_text(json.dumps(config, indent=2) + '\n')
    loaded = OrderedDict()

    def batch(entry):
        path = entry['path']
        if path not in loaded:
            loaded[path] = torch.load(path, mmap=True, weights_only=True)
            if len(loaded) > 64:
                loaded.popitem(last=False)
        loaded.move_to_end(path)
        return move(loaded[path], 'cuda')

    def save():
        temporary = args.out / 'checkpoint.tmp'
        torch.save(
            {
                'config': config,
                'step': step,
                'model': model.state_dict(),
                'optimizer': optimizer.state_dict(),
                'scheduler': scheduler.state_dict(),
                'rng': rng_state(),
            },
            temporary,
        )
        temporary.replace(args.out / 'checkpoint.pt')

    def probe():
        saved_rng = rng_state()
        model.eval()
        result = {'step': step, 'elapsed_seconds_this_allocation': time.monotonic() - started}
        directory = args.out / 'validation-predictions' / f'step-{step:06d}'
        writer = CanonicalPredictionWriter(str(directory / 'object-0.3'), 0.3, 0.5)
        with torch.no_grad():
            for split in ('train', 'validation'):
                entries = index['splits'][split]
                entries = (
                    [entries[i] for i in np.linspace(0, len(entries) - 1, 8, dtype=int)]
                    if split == 'train'
                    else entries[:16]
                )
                rows = []
                for entry in entries:
                    inputs, targets = batch(entry)
                    with torch.autocast('cuda', dtype=torch.bfloat16):
                        outputs = model(inputs)
                        tracking = metrics(model, outputs, targets, object_threshold=0.3)
                        if split == 'validation':
                            writer.add_batch(model.predict({'final': outputs['final']}), (inputs, targets))
                        loss = aggregate(model.loss(outputs, targets)[0])
                    if not torch.isfinite(loss):
                        raise RuntimeError('Nonfinite probe loss.')
                    rows.append({'event_id': entry['event_id'], 'loss': float(loss), **tracking})
                    del inputs, targets, outputs, loss
                result[split] = {'loss': float(np.mean([row['loss'] for row in rows])), 'events': rows}
        writer.write(
            RunMeta(
                run_id=f"{config['name']}-step{step}",
                implementation='ml_tracking:' + config['mode'],
                config={
                    'step': step,
                    'plan_sha256': plan_sha,
                    'encoder_mask': config.get('encoder_mask'),
                    'stage_index': config['stage_index'],
                    'object_threshold': 0.3,
                    'mask_threshold': 0.5,
                },
                wrote_at=datetime.now(UTC).isoformat(),
            )
        )
        marker = directory / 'probe-ready.tmp'
        marker.write_text(json.dumps({'step': step, 'events': 16}) + '\n')
        marker.replace(directory / 'probe-ready.json')
        with (args.out / 'probes.jsonl').open('a') as stream:
            stream.write(json.dumps(result) + '\n')
        print(
            json.dumps(
                {'step': step, 'train_loss': result['train']['loss'], 'validation_loss': result['validation']['loss']}
            ),
            flush=True,
        )
        model.train()
        restore_rng(saved_rng)

    model.train()
    if step == 0:
        save()
        probe()
    with (args.out / 'metrics.jsonl').open('a') as stream:
        while step < config['steps']:
            entry = index['splits']['train'][event_index(step, config['events'], config['seed'])]
            inputs, targets = batch(entry)
            optimizer.zero_grad(set_to_none=True)
            tick = time.monotonic()
            with torch.autocast('cuda', dtype=torch.bfloat16):
                outputs = model(inputs)
                loss = aggregate(model.loss(outputs, targets)[0])
            if not torch.isfinite(loss):
                raise RuntimeError('Nonfinite training loss.')
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 0.1, error_if_nonfinite=True)
            lr = optimizer.param_groups[0]['lr']
            optimizer.step()
            scheduler.step()
            step += 1
            if step % 50 == 0:
                stream.write(
                    json.dumps(
                        {
                            'step': step,
                            'loss': float(loss.detach()),
                            'gradient_norm_before_clip': float(norm),
                            'lr': lr,
                            'event_id': entry['event_id'],
                            'step_seconds': time.monotonic() - tick,
                            'elapsed_seconds_this_allocation': time.monotonic() - started,
                        }
                    )
                    + '\n'
                )
                stream.flush()
            del inputs, targets, outputs, loss, norm
            if step % 50 == 0:
                gc.collect()
            pause = time.monotonic() - started > args.max_wall_seconds and step < config['steps']
            if step % 1000 == 0 or step == config['steps'] or pause:
                save()
                if step % 1000 == 0 or step == config['steps']:
                    probe()
            if pause:
                break
    status = 'complete' if step == config['steps'] else 'paused'
    result = {
        'state': status,
        'step': step,
        'total_steps': config['steps'],
        'plan_sha256': plan_sha,
        'stage_index': config['stage_index'],
    }
    if status == 'complete':
        result['backward_transfer'] = 'pending'
    (args.out / 'training_state.json').write_text(json.dumps(result) + '\n')
    if status != 'complete':
        return
    remaining = args.max_wall_seconds - (time.monotonic() - started)
    if remaining < args.scoring_reserve_seconds:
        result['backward_transfer'] = 'deferred'
        result['scoring_reason'] = (
            f'{remaining:.0f}s of the allocation left, below the {args.scoring_reserve_seconds:.0f}s reserve'
        )
    else:
        loaded.clear()
        gc.collect()
        torch.cuda.empty_cache()
        from ..score.backward_transfer import score_stage

        model.eval()
        score_stage(
            model,
            plan,
            args.out,
            events=args.scoring_events,
            device='cuda',
            provenance={
                'plan_sha256': plan_sha,
                'step': step,
                'job_id': config['job_id'],
                'scored_in': 'training allocation',
            },
        )
        result['backward_transfer'] = 'complete'
    (args.out / 'training_state.json').write_text(json.dumps(result) + '\n')
    (args.out / 'result.json').write_text(json.dumps(result) + '\n')


if __name__ == '__main__':
    main()
