"""Full-event fresh architecture and loss checks before a long fixed-structure run."""

import argparse
import hashlib
import json
import time
from pathlib import Path

import torch

from ..execution import execution_id
from .fresh import build_fresh
from .loop import aggregate, move


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--configs', type=Path, nargs='+', required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    execution_id()
    torch.set_num_threads(4)
    results = []
    for path in args.configs:
        config = json.loads(path.read_text())
        cache = json.loads(Path(config['cache']).read_text())
        config['cache_config'] = cache['config']
        model = build_fresh(config)
        digest = hashlib.sha256()
        for name, parameter in model.named_parameters():
            digest.update(name.encode())
            digest.update(parameter.detach().numpy().tobytes())
        initial_hash = digest.hexdigest()
        model.cuda().train()
        entry = max(cache['splits']['train'] + cache['splits']['validation'], key=lambda row: row['hits'])
        inputs, targets = move(torch.load(entry['path'], weights_only=True), 'cuda')
        torch.cuda.reset_peak_memory_stats()
        tick = time.monotonic()
        with torch.autocast('cuda', dtype=torch.bfloat16):
            outputs = model(inputs)
            loss = aggregate(model.loss(outputs, targets)[0])
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 0.1, error_if_nonfinite=True)
        torch.cuda.synchronize()
        if not torch.isfinite(loss):
            raise RuntimeError('Nonfinite fresh smoke.')
        results.append(
            {
                'name': config['name'],
                'initial_parameter_sha256': initial_hash,
                'hits': entry['hits'],
                'queries': cache['config']['queries'],
                'loss': float(loss.detach()),
                'grad_norm': float(norm),
                'forward_backward_seconds_including_warmup': time.monotonic() - tick,
                'peak_memory_gb': torch.cuda.max_memory_allocated() / 1e9,
            }
        )
        del inputs, targets, outputs, loss, norm, model
        torch.cuda.empty_cache()
    if len({row['initial_parameter_sha256'] for row in results}) != 1:
        raise ValueError('Matched fresh architectures must share identical seeded parameter initialization.')
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({'status': 'passed', 'cases': results}, indent=2) + '\n')
    print(json.dumps(results), flush=True)


if __name__ == '__main__':
    main()
