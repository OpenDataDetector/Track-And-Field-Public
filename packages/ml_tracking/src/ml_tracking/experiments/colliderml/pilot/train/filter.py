"""Rebuild the pinned hit filter with deterministic event order and resumable state."""

import argparse
import json
import time
from collections import OrderedDict
from pathlib import Path

import numpy as np
import torch
from lion_pytorch import Lion

from ml_tracking.experiments.colliderml.paper_model import FILTER_ENCODERS, build_filter

from .. import wandb_log
from ..execution import execution_id
from ..paths import digest
from .loop import aggregate
from .schedule import event_index, paper_scheduler, restore_rng, rng_state


def train_step(model, batch, optimizer, device):
    inputs, targets = ({key: value.to(device) for key, value in part.items()} for part in batch)
    optimizer.zero_grad(set_to_none=True)
    with torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=device == 'cuda'):
        loss = aggregate(model.loss(model(inputs), targets)[0])
    if not torch.isfinite(loss):
        raise RuntimeError('Nonfinite filter loss.')
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 0.1, error_if_nonfinite=True)
    optimizer.step()
    return float(loss.detach()), float(norm)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--events', type=int, default=500)
    parser.add_argument('--steps', type=int, default=25000)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--window-size', type=int, default=1024)
    parser.add_argument(
        '--encoder',
        choices=FILTER_ENCODERS,
        default='window',
        help='window: hepattn phi-window encoder; edgegeo: edge-aware one-hop graph encoder (as in '
        'GraphMF); flexgeo: geometric attention with rotary encoding (as in RopeMF).',
    )
    parser.add_argument('--max-wall-seconds', type=float, default=7200)
    parser.add_argument('--resume', type=Path)
    parser.add_argument(
        '--probe-every',
        type=int,
        default=0,
        help='Every N updates, score --probe-events validation events and keep best.pt by kept@97%% recall.',
    )
    parser.add_argument('--probe-events', type=int, default=16)
    parser.add_argument('--cached-events', type=int, default=500, help='Training events kept decoded in memory.')
    args = parser.parse_args()
    job_id = execution_id()
    if not torch.cuda.is_available() or min(args.events, args.steps, args.max_wall_seconds) <= 0:
        raise ValueError('Need CUDA and positive event/update/time limits.')
    cache = json.loads(args.cache.read_text())
    entries = cache['splits']['train'][: args.events]
    if len(entries) != args.events or cache['scope'] != 'complete_events':
        raise ValueError('Filter requires the declared complete-event training cohort.')
    args.out.mkdir(parents=True, exist_ok=True)
    if (args.out / 'checkpoint.pt').exists() and not args.resume:
        raise ValueError('Use a new filter directory or explicitly resume.')
    config = {
        key: str(value) if isinstance(value, Path) else value
        for key, value in vars(args).items()
        if key not in {'resume', 'max_wall_seconds', 'probe_every', 'probe_events', 'cached_events'}
    }
    config.update(
        cache_sha256=digest(args.cache),
        training_code_sha256=digest(__file__),
        cache_config=cache['config'],
        event_ids=[row['event_id'] for row in entries],
    )
    torch.set_num_threads(4)
    torch.manual_seed(args.seed)
    model = build_filter(window_size=args.window_size, encoder=args.encoder).cuda().train()
    # Only the edge-aware encoder reads the event graph; window and flexgeo filters never see graph_edge_index.
    graph_key = 'graph_edge_index' if args.encoder == 'edgegeo' else None
    optimizer = Lion(model.parameters(), lr=1e-5, weight_decay=1e-5)
    scheduler, schedule = paper_scheduler(optimizer, args.steps, 'filtering')
    config['schedule'] = schedule
    step = 0
    if args.resume:
        state = torch.load(args.resume, map_location='cpu', weights_only=False)
        if state['config'] != config:
            raise ValueError('Filter resume configuration changed.')
        model.load_state_dict(state['model'], strict=True)
        optimizer.load_state_dict(state['optimizer'])
        scheduler.load_state_dict(state['scheduler'])
        restore_rng(state['rng'])
        step = state['step']
    (args.out / 'config.json').write_text(json.dumps(config, indent=2) + '\n')
    logger = wandb_log.start(config, args.out, 'filter')
    started = time.monotonic()
    loaded = OrderedDict()

    def save(name='checkpoint.pt'):
        path = args.out / (name + '.tmp')
        torch.save(
            {
                'config': config,
                'step': step,
                'model': model.state_dict(),
                'optimizer': optimizer.state_dict(),
                'scheduler': scheduler.state_dict(),
                'rng': rng_state(),
            },
            path,
        )
        path.replace(args.out / name)

    best_path = args.out / 'best.json'
    best = json.loads(best_path.read_text()) if best_path.exists() else {'kept@0.97': float('inf')}

    def probe():
        """Kept hit fraction at fixed signal-hit recall on held-out validation events (pooled)."""
        nonlocal best
        saved_rng = rng_state()
        model.eval()
        probabilities, truths = [], []
        with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
            for entry in cache['splits']['validation'][: args.probe_events]:
                inputs, targets = torch.load(entry['path'], mmap=True, weights_only=True)
                inputs = {k: v.cuda() for k, v in inputs.items() if k.startswith('sihit_') or k == graph_key}
                logits = model(inputs)['final']['hit_filter']['sihit_logit']
                probabilities.append(logits[0].float().sigmoid().cpu().numpy())
                truths.append(targets['sihit_on_valid_particle'][0].numpy())
        model.train()
        restore_rng(saved_rng)
        probability, truth = np.concatenate(probabilities), np.concatenate(truths)
        signal = np.sort(probability[truth])
        row = {'step': step}
        for recall in (0.95, 0.97, 0.99):
            cut = signal[int((1 - recall) * len(signal))]
            row[f'kept@{recall}'] = float((probability >= cut).mean())
        with (args.out / 'probes.jsonl').open('a') as stream:
            stream.write(json.dumps(row) + '\n')
        logger.probe(row)
        print(json.dumps({'probe': row}), flush=True)
        if row['kept@0.97'] < best['kept@0.97']:
            best = row
            save('best.pt')
            best_path.write_text(json.dumps(best) + '\n')

    with (args.out / 'metrics.jsonl').open('a') as log:
        while step < args.steps and time.monotonic() - started < args.max_wall_seconds:
            entry = entries[event_index(step, len(entries), args.seed)]
            path = entry['path']
            if path not in loaded:
                inputs, targets = torch.load(path, mmap=True, weights_only=True)
                loaded[path] = (
                    {k: v for k, v in inputs.items() if k.startswith('sihit_') or k == graph_key},
                    {k: v for k, v in targets.items() if k == 'sihit_on_valid_particle'},
                )
                if len(loaded) > args.cached_events:
                    loaded.popitem(last=False)
            tick = time.monotonic()
            loss, norm = train_step(model, loaded[path], optimizer, 'cuda')
            scheduler.step()
            step += 1
            if step % 50 == 0:
                row = {
                    'step': step,
                    'loss': loss,
                    'gradient_norm_before_clip': norm,
                    'step_seconds': time.monotonic() - tick,
                    'job_id': job_id,
                }
                log.write(json.dumps(row) + '\n')
                log.flush()
                logger.train(row)
                print(json.dumps(row), flush=True)
            if step % 1000 == 0:
                save()
            if args.probe_every and step % args.probe_every == 0:
                probe()
    save()
    state = {'state': 'complete' if step == args.steps else 'paused', 'step': step, 'total_steps': args.steps}
    (args.out / 'training_state.json').write_text(json.dumps(state) + '\n')
    logger.finish(state)


if __name__ == '__main__':
    main()
