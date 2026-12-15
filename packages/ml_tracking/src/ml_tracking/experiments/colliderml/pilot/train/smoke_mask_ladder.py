"""One-event forward+loss+backward smoke of every mask-ladder plan at the real width.

Builds each model exactly as train/fresh.py does (plan -> build_fresh), runs two
bf16 training steps on one cached event (the first warms compiled kernels), and reports
the second step's time and peak allocated memory, plus the k-hop edge counts and the one-layer
attention field (allowed keys per query: mean, min, max) of every plan's encoder mask.

Usage: python -m ml_tracking.experiments.colliderml.pilot.train.smoke_mask_ladder <plans dir> [--event validation-0000] [--seed 42]
"""

import argparse
import json
import os
import time
from pathlib import Path

import torch

from ml_tracking.experiments.colliderml.angle_window import angle_window_mask, field_statistics, graph_angle_mask
from ml_tracking.experiments.colliderml.graph_attention import graph_window_mask, khop_edges

from .fresh import build_fresh
from .loop import aggregate, move


def plan_field(mask, inputs, hits):
    """Allowed keys per query of one encoder layer for a plan-level encoder mask (mean, min, max)."""
    kind, edges, phi = mask['kind'], inputs['graph_edge_index'], inputs['sihit_phi'][0]
    if kind == 'full':
        return {'mean_keys': float(hits), 'min_keys': hits, 'max_keys': hits}
    if kind == 'window':
        keys = min(mask['size'] + 1, hits)  # +-size/2 ranks, periodic
        return {'mean_keys': float(keys), 'min_keys': keys, 'max_keys': keys}
    if kind == 'graph':
        # Count keys from the edge list: a dense N x N mask is 60 GB at PU200.
        reach = khop_edges(edges, hits, mask['hops'])
        counts = torch.bincount(reach[0], minlength=hits)
        return {'mean_keys': float(counts.float().mean()), 'min_keys': int(counts.min()), 'max_keys': int(counts.max())}
    if kind == 'graph_window':
        dense = graph_window_mask(khop_edges(edges, hits, mask['hops']), hits, mask['size'])
    elif kind == 'angle':
        dense = angle_window_mask(phi, mask['half_width'])
    elif kind == 'graph_angle':
        dense = graph_angle_mask(edges, phi, mask['half_width'], mask['hops'])
    else:
        raise ValueError(f'Unknown encoder mask kind {kind}.')
    statistics = field_statistics(dense)
    return {key: statistics[key] for key in ('mean_keys', 'min_keys', 'max_keys')}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('plans', type=Path)
    parser.add_argument('--event', default='validation-0000')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--hops', type=int, nargs='+', default=[1, 2, 4])
    parser.add_argument('--only', nargs='*', help='variant names; one process per variant gives clean peak memory')
    args = parser.parse_args()
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    plans = sorted(args.plans.glob(f'*_s{args.seed}.json'))
    if args.only:
        plans = [plan for plan in plans if plan.stem.rsplit('_s', 1)[0] in args.only]
    index = json.loads(Path(json.loads(plans[0].read_text())['cache']).read_text())
    entry = next(item for item in index['splits']['validation'] if Path(item['path']).stem == args.event)
    inputs, targets = move(torch.load(entry['path'], mmap=True, weights_only=True), device)
    hits = int(inputs['sihit_valid'].shape[1])
    edges = {k: int(khop_edges(inputs['graph_edge_index'], hits, k).shape[1]) for k in args.hops}
    print(
        json.dumps(
            {
                'event': entry['event_id'],
                'hits': hits,
                'module_map_edges': int(inputs['graph_edge_index'].shape[1]),
                'khop_edges_with_self': edges,
                'khop_edges_per_hit': {k: round(v / hits, 1) for k, v in edges.items()},
            }
        )
    )
    rows = []
    for plan_path in plans:
        plan = json.loads(plan_path.read_text())
        config = {**plan, 'cache_config': index['config']}
        model = build_fresh(config).to(device).train()
        durations = []
        for _ in range(2):
            if device == 'cuda':
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
            tick = time.monotonic()
            model.zero_grad(set_to_none=True)
            with torch.autocast(device, dtype=torch.bfloat16, enabled=device == 'cuda'):
                outputs = model(inputs)
                loss = aggregate(model.loss(outputs, targets)[0])
            loss.backward()
            if device == 'cuda':
                torch.cuda.synchronize()
            durations.append(time.monotonic() - tick)
            if not torch.isfinite(loss):
                raise RuntimeError(f'{plan["name"]}: nonfinite loss')
        field = plan_field(plan['encoder_mask'], inputs, hits)
        row = {
            'plan': plan['name'],
            'encoder_mask': plan['encoder_mask'],
            'loss': round(float(loss.detach()), 4),
            'warm_step_seconds': round(durations[-1], 3),
            'first_step_seconds': round(durations[0], 3),
            'peak_allocated_gb': round(torch.cuda.max_memory_allocated() / 2**30, 2) if device == 'cuda' else None,
            'field_keys_per_query': {k: round(v, 1) if isinstance(v, float) else v for k, v in field.items()},
            'encoder_last_field': round(model.encoder.last_field, 1)
            if getattr(model.encoder, 'last_field', None) is not None
            else None,
        }
        print(json.dumps(row), flush=True)
        rows.append(row)
        del model, outputs, loss
        if device == 'cuda':
            torch.cuda.empty_cache()
    print(
        json.dumps({'plans': len(rows), 'device': torch.cuda.get_device_name() if device == 'cuda' else 'cpu'}),
        flush=True,
    )
    # The inductor compile-worker pool can stall interpreter shutdown; everything is already reported.
    os._exit(0)


if __name__ == '__main__':
    main()
