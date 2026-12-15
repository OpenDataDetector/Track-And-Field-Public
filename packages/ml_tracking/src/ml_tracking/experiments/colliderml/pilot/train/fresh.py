"""Fresh immutable architecture training with a fixed paper schedule and resumable allocations."""

import argparse
import gc
import hashlib
import json
import os
import shutil
import time
from collections import OrderedDict
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import torch
from lion_pytorch import Lion
from tracking_core.schema import RunMeta

from ml_tracking.experiments.colliderml.paper_model import build_model, encoder_mask_arguments
from ml_tracking.experiments.colliderml.prediction_writer import CanonicalPredictionWriter
from ml_tracking.experiments.colliderml.repair_model import configure_repair

from .. import paths, process, wandb_log
from ..execution import execution_id
from .loop import aggregate, metrics, move
from .schedule import event_index, paper_scheduler, restore_rng, rng_state, wsd_scheduler


def build_fresh(config):
    torch.manual_seed(config['seed'])
    model = build_model(
        mode=config['mode'],
        num_queries=config['cache_config']['queries'],
        dim=256,
        encoder_layers=12,
        decoder_layers=8,
        backend='flash',
        contiguous_decoder_masks=False,
        # Optional plan keys for PU200 cost; defaults reproduce earlier plans.
        sparse_matching_costs=config.get('sparse_matching_costs', False),
        assignment_solver=config.get('assignment_solver', 'scipy'),
        **encoder_mask_arguments(config.get('encoder_mask'), config['mode']),
    )
    configure_repair(model, config['repair'])
    return model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--resume', type=Path)
    parser.add_argument('--max-wall-seconds', type=float, default=8400)
    args = parser.parse_args()
    job_id = execution_id()
    if not torch.cuda.is_available():
        raise ValueError('A CUDA GPU is required.')
    # Data parallel over events under torchrun: each rank trains on its own event per step and DDP averages
    # the gradients, so one update sees world_size events. Rank 0 alone writes checkpoints and probes.
    world = int(os.environ.get('WORLD_SIZE', 1))
    rank = int(os.environ.get('RANK', 0))
    if world > 1:
        import torch.distributed as dist

        torch.cuda.set_device(int(os.environ['LOCAL_RANK']))
        dist.init_process_group('nccl')
    started = time.monotonic()
    torch.set_num_threads(4)
    plan = paths.expand(json.loads(args.config.read_text()))
    if any(plan.get(key) for key in ('checkpoint', 'initialize_from', 'source_checkpoint')):
        raise ValueError('Fresh architecture trials cannot import pretrained tracker weights.')
    plan_sha = hashlib.sha256(args.config.read_bytes()).hexdigest()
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
        'dim': 256,
        'encoder_layers': 12,
        'decoder_layers': 8,
        'backend': 'flash',
        'contiguous_decoder_masks': False,
        'source_total_updates': 0,
        'plan_sha256': plan_sha,
        'job_id': job_id,
        'initialization': 'random before first update; attention schedule fixed for entire run',
    }
    args.out.mkdir(parents=True, exist_ok=True)
    if (args.out / 'checkpoint.pt').exists() and not args.resume:
        raise ValueError('Use explicit same-architecture resume for an existing run.')
    model = build_fresh(config)
    from ml_tracking.experiments.colliderml import audited_losses, graph_attention, paper_model, repair_model

    code_paths = [
        Path(__file__),
        process.source('train.schedule'),
        *(Path(module.__file__) for module in (audited_losses, graph_attention, paper_model, repair_model)),
    ]
    if config['repair'].get('relational_encoder'):
        from ml_tracking.experiments.colliderml import relational_encoder

        code_paths.append(Path(relational_encoder.__file__))
    if config['repair'].get('rotary_geometry') or config['repair'].get('geometric_flex'):
        from ml_tracking.experiments.colliderml import rotary_window

        code_paths.append(Path(rotary_window.__file__))
    if config['repair'].get('geometric_flex'):
        from ml_tracking.experiments.colliderml import geometric_flex

        code_paths.append(Path(geometric_flex.__file__))
    if config['repair'].get('parallel_matching'):
        from ml_tracking.experiments.colliderml import parallel_matching

        code_paths.append(Path(parallel_matching.__file__))
    config['training_code_sha256'] = {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in code_paths}
    digest = hashlib.sha256()
    for name, parameter in model.named_parameters():
        digest.update(name.encode())
        digest.update(parameter.detach().numpy().tobytes())
    config['initial_parameter_sha256'] = digest.hexdigest()
    model.cuda()
    trained = model
    if world > 1:
        from torch.nn.parallel import DistributedDataParallel

        trained = DistributedDataParallel(model, device_ids=[torch.cuda.current_device()])
    optimizer = Lion(model.parameters(), lr=1e-5, weight_decay=1e-5)
    scale = float(config.get('lr_scale', 1.0))
    wsd, branch = config.get('schedule_wsd'), config.get('wsd_branch')
    source = None
    if branch:
        # Decay branch of a WSD stable run: continue its weights, optimizer and event order from checkpoint step s.
        source = torch.load(branch['from'], map_location='cpu', weights_only=False)
        stable = source['config']
        if stable.get('training_code_sha256') != config['training_code_sha256']:
            raise ValueError('WSD branch source was trained with different code.')
        if stable.get('schedule_wsd', {}).get('decay_fraction', 1) != 0 or stable.get('lr_scale', 1.0) != scale:
            raise ValueError('WSD branches start from a stable (decay_fraction 0) run with the same lr_scale.')
        if any(
            stable.get(k) != config.get(k) for k in ('cache', 'seed', 'world_size', 'mode', 'encoder_mask', 'repair')
        ):
            raise ValueError('WSD branch must keep the stable run\'s data, seed, world size and model.')
        if not source['step'] < config['steps']:
            raise ValueError('Branch steps must extend past the source checkpoint step.')
        scheduler, schedule = wsd_scheduler(
            optimizer,
            config['steps'],
            'tracking',
            scale,
            warmup_steps=stable['schedule_config']['warmup_steps'],
            decay_start=source['step'],
        )
        config['branch_source'] = {
            'checkpoint': str(branch['from']),
            'step': source['step'],
            'plan': stable.get('name'),
        }
    elif wsd:
        scheduler, schedule = wsd_scheduler(
            optimizer,
            config['steps'],
            'tracking',
            scale,
            warmup_fraction=float(wsd.get('warmup_fraction', 0.015)),
            decay_fraction=float(wsd.get('decay_fraction', 0.2)),
        )
    else:
        scheduler, schedule = paper_scheduler(optimizer, config['steps'], 'tracking', scale=scale)
    config.update(schedule='wsd' if (wsd or branch) else 'paper', schedule_config=schedule)
    step = 0
    if source is not None and not args.resume:
        model.load_state_dict(source['model'], strict=True)
        optimizer.load_state_dict(source['optimizer'])
        for group in optimizer.param_groups:  # the loaded state carries the stable LR; the branch schedule sets it
            group['initial_lr'] = schedule['max']
        for _ in range(source['step']):
            scheduler.step()
        restore_rng(source['rng'])
        step = source['step']
        del source
    if args.resume:
        source = torch.load(args.resume, map_location='cpu', weights_only=False)
        if source['config']['plan_sha256'] != plan_sha:
            raise ValueError('Resume cannot change architecture, data, losses or schedule.')
        if source['config'].get('training_code_sha256') != config['training_code_sha256']:
            raise ValueError('Training implementation changed across allocations; review before resuming.')
        model.load_state_dict(source['model'], strict=True)
        optimizer.load_state_dict(source['optimizer'])
        scheduler.load_state_dict(source['scheduler'])
        restore_rng(source['rng'])
        step = source['step']
        del source
    if rank == 0:
        (args.out / 'config.json').write_text(json.dumps(config, indent=2) + '\n')
    logger = wandb_log.start(config, args.out, 'finder', rank)
    loaded = OrderedDict()

    def barrier():
        if world > 1:
            dist.barrier()

    def batch(entry):
        path = entry['path']
        if path not in loaded:
            loaded[path] = torch.load(path, mmap=True, weights_only=True)
            if len(loaded) > 64:
                loaded.popitem(last=False)
        loaded.move_to_end(path)
        return move(loaded[path], 'cuda')

    def save():
        if rank != 0:
            return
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
        keep = int(config.get('keep_checkpoints_every', 1000))
        if keep and step % keep == 0:
            (args.out / 'checkpoints').mkdir(exist_ok=True)
            shutil.copyfile(args.out / 'checkpoint.pt', args.out / 'checkpoints' / f'step-{step:06d}.pt')

    def probe():
        if rank != 0:
            return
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
        logger.probe(result)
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
        barrier()
    with open(args.out / 'metrics.jsonl' if rank == 0 else os.devnull, 'a') as stream:
        while step < config['steps']:
            entry = index['splits']['train'][event_index(step * world + rank, config['events'], config['seed'])]
            inputs, targets = batch(entry)
            optimizer.zero_grad(set_to_none=True)
            tick = time.monotonic()
            with torch.autocast('cuda', dtype=torch.bfloat16):
                outputs = trained(inputs)
                loss = aggregate(model.loss(outputs, targets)[0])
            if not torch.isfinite(loss):
                raise RuntimeError('Nonfinite training loss.')
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 0.1, error_if_nonfinite=True)
            lr = optimizer.param_groups[0]['lr']
            optimizer.step()
            scheduler.step()
            step += 1
            if step % 50 == 0 and rank == 0:
                row = {
                    'step': step,
                    'loss': float(loss.detach()),
                    'gradient_norm_before_clip': float(norm),
                    'lr': lr,
                    'event_id': entry['event_id'],
                    'step_seconds': time.monotonic() - tick,
                    'elapsed_seconds_this_allocation': time.monotonic() - started,
                }
                stream.write(json.dumps(row) + '\n')
                stream.flush()
                logger.train(row)
            del inputs, targets, outputs, loss, norm
            if step % 50 == 0:
                gc.collect()
            pause = time.monotonic() - started > args.max_wall_seconds and step < config['steps']
            if world > 1:  # every rank must stop at the same step
                flag = torch.tensor(float(pause), device='cuda')
                dist.all_reduce(flag, op=dist.ReduceOp.MAX)
                pause = bool(flag.item())
            keep_every = int(config.get('keep_checkpoints_every', 1000))
            if step % 1000 == 0 or step == config['steps'] or pause or (keep_every and step % keep_every == 0):
                save()
                if step % 1000 == 0 or step == config['steps']:
                    probe()
                barrier()
            if pause:
                break
    if world > 1:
        dist.destroy_process_group()
    if rank != 0:
        return
    status = 'complete' if step == config['steps'] else 'paused'
    result = {'state': status, 'step': step, 'total_steps': config['steps'], 'plan_sha256': plan_sha}
    (args.out / 'training_state.json').write_text(json.dumps(result) + '\n')
    logger.finish(result)
    if status == 'complete':
        (args.out / 'result.json').write_text(json.dumps(result) + '\n')


if __name__ == '__main__':
    main()
