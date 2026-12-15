"""Encoder-only training-step cost of the hit filter: window vs edge-aware graph (first vs current relational encoder).

One cached event per level; three bf16 forward+backward steps of the full filter (10 layers, width 256), warm
step time and peak allocated memory, plus the refactored-vs-original output difference on that event.

Usage: python -m ml_tracking.experiments.colliderml.pilot.diagnostics.encoder_bench --cache <unfiltered cache.json> [...] --out <json>
"""

import argparse
import json
import math
import time
from pathlib import Path

import torch

from ml_tracking.experiments.colliderml import relational_encoder
from ml_tracking.experiments.colliderml.paper_model import build_filter
from ml_tracking.experiments.colliderml.relational_encoder import aggregate_messages

from ..train.loop import aggregate


def original_update(module, x, edges, state):
    h = module.node_norm(x[0])
    receiver, sender = edges
    return state + module.net(torch.cat((h[receiver], h[sender], module.edge_norm(state)), dim=-1))


def original_messages(module, x, edge_index, edge_state, **kwargs):
    receiver, sender = edge_index
    attention = module.attention
    q, k, v = attention._prepare_qkv(x, None, None)
    q, k, v = (t[0].transpose(0, 1) for t in (q, k, v))
    scores = (q[receiver].float() * k[sender].float()).sum(-1) / math.sqrt(q.shape[-1])
    scores = scores + module.bias(edge_state).float()
    values = module.values(edge_state).reshape(-1, attention.num_heads, attention.head_dim)
    output = aggregate_messages(v[sender] + values, receiver, x.shape[1], scores)
    return attention.out_proj(output.reshape(1, x.shape[1], module.dim))


def as_original(model):
    for update in model.encoder.updates:
        update.forward = original_update.__get__(update)
    for layer in model.encoder.layers:
        layer.attn.fn.forward = original_messages.__get__(layer.attn.fn)
    return model


def measure(model, inputs, targets, steps=3):
    durations = []
    for _ in range(steps):
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        tick = time.monotonic()
        model.zero_grad(set_to_none=True)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            loss = aggregate(model.loss(model(inputs), targets)[0])
        loss.backward()
        torch.cuda.synchronize()
        durations.append(time.monotonic() - tick)
    return {
        'warm_step_seconds': round(min(durations[1:]), 4),
        'peak_allocated_gb': round(torch.cuda.max_memory_allocated() / 2**30, 2),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache', type=Path, nargs='+', required=True)
    parser.add_argument('--event', type=int, default=0, help='validation index')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    rows = []
    for cache in args.cache:
        entry = json.loads(cache.read_text())['splits']['validation'][args.event]
        raw_inputs, raw_targets = torch.load(entry['path'], weights_only=True, mmap=True)
        inputs = {k: v.cuda() for k, v in raw_inputs.items() if k.startswith('sihit_') or k == 'graph_edge_index'}
        targets = {k: v.cuda() for k, v in raw_targets.items() if k == 'sihit_on_valid_particle'}
        row = {
            'cache': str(cache),
            'event_id': entry['event_id'],
            'hits': int(inputs['sihit_valid'].shape[1]),
            'module_map_edges': int(inputs['graph_edge_index'].shape[1]),
        }
        torch.manual_seed(0)
        built = {'window': build_filter(), 'edgegeo_refactored': build_filter(encoder='edgegeo')}
        built['edgegeo_original'] = as_original(build_filter(encoder='edgegeo'))
        built['edgegeo_original'].load_state_dict(built['edgegeo_refactored'].state_dict())
        built['edgegeo_fused'] = build_filter(encoder='edgegeo')
        built['edgegeo_fused'].load_state_dict(built['edgegeo_refactored'].state_dict())
        outputs = {}
        for name, model in built.items():
            relational_encoder.FUSED = name == 'edgegeo_fused'
            model = model.cuda().train()
            try:
                row[name] = measure(model, inputs, targets)
                with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
                    outputs[name] = model(inputs)['final']['hit_filter']['sihit_logit'].float().cpu()
            except torch.OutOfMemoryError as error:
                row[name] = {'out_of_memory': str(error).split('.')[0]}
            model.cpu()
            del model
            torch.cuda.empty_cache()
        for other in ('edgegeo_refactored', 'edgegeo_fused'):
            if 'edgegeo_original' in outputs and other in outputs:
                row[f'{other}_logit_max_abs_diff'] = float((outputs['edgegeo_original'] - outputs[other]).abs().max())
        print(json.dumps(row), flush=True)
        rows.append(row)
    args.out.write_text(json.dumps({'device': torch.cuda.get_device_name(), 'rows': rows}, indent=2) + '\n')


if __name__ == '__main__':
    main()
