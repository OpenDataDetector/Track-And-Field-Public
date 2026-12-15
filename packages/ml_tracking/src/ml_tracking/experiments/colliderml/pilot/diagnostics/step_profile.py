"""Where the time goes: per-stage GPU timing of trained trackers on cached validation events.

For each run directory (checkpoint.pt or checkpoints/last.ckpt) and each of --events validation events (after
--warmup events), in bf16 autocast:
  inference   input nets + encoder + decoder forward under no_grad, split by forward hooks on the encoder and
              decoder, plus predict();
  train step  forward, loss (including Hungarian matching; the matcher module is timed separately), backward.
Stages are timed with torch.cuda.synchronize() around each hook, so the sum is slightly above an unhooked step.
Reports medians per stage, peak memory, and hits per event. Weights are not updated.
"""

import argparse
import json
import statistics
import time
from pathlib import Path

import torch

from ..infer.checkpoint import checkpoint_of, load_model
from ..train.loop import aggregate, move


class StageClock:
    """Accumulate synchronized wall time of a module's forward calls (a module may run several times per step)."""

    def __init__(self, module):
        self.seconds, self.start = 0.0, None
        module.register_forward_pre_hook(self.begin)
        module.register_forward_hook(self.end)

    def begin(self, *_):
        torch.cuda.synchronize()
        self.start = time.perf_counter()

    def end(self, *_):
        torch.cuda.synchronize()
        self.seconds += time.perf_counter() - self.start

    def take(self):
        seconds, self.seconds = self.seconds, 0.0
        return seconds


def timed(function, *arguments):
    torch.cuda.synchronize()
    start = time.perf_counter()
    result = function(*arguments)
    torch.cuda.synchronize()
    return result, time.perf_counter() - start


def profile(run, events, warmup):
    # The train-step timing describes the run as trained, so keep its recorded decoder attention.
    model, config, step = load_model(checkpoint_of(run), 'cuda', decoder_masks='as-trained')
    cache = json.loads(Path(config['cache']).read_text())
    entries = cache['splits']['validation'][: warmup + events]
    clocks = {name: StageClock(getattr(model, name)) for name in ('encoder', 'decoder')}
    matcher = StageClock(model.matcher) if isinstance(getattr(model, 'matcher', None), torch.nn.Module) else None
    rows = []
    for index, entry in enumerate(entries):
        inputs, targets = move(torch.load(entry['path'], mmap=True, weights_only=True), 'cuda')
        row = {'event_id': entry['event_id'], 'hits': int(inputs['sihit_valid'].sum())}
        model.eval()
        torch.cuda.reset_peak_memory_stats()
        with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
            # An untimed pass first: compiled kernels (FlexAttention) compile once per event-size bucket, and that
            # compile time is not inference latency.
            model(inputs)
            clocks['encoder'].take(), clocks['decoder'].take()
            outputs, row['inference_forward_s'] = timed(model, inputs)
            row['inference_encoder_s'], row['inference_decoder_s'] = clocks['encoder'].take(), clocks['decoder'].take()
            _, row['inference_predict_s'] = timed(model.predict, {'final': outputs['final']})
        row['inference_peak_gb'] = torch.cuda.max_memory_allocated() / 1e9
        del outputs
        model.train()
        # Untimed training pass too: the grad-enabled forward and the backward compile their own FlexAttention
        # kernels per event-size bucket, which is not training step cost.
        with torch.autocast('cuda', dtype=torch.bfloat16):
            warm = aggregate(model.loss(model(inputs), targets)[0])
        warm.backward()
        model.zero_grad(set_to_none=True)
        del warm
        clocks['encoder'].take(), clocks['decoder'].take()
        if matcher:
            matcher.take()
        torch.cuda.reset_peak_memory_stats()
        with torch.autocast('cuda', dtype=torch.bfloat16):
            outputs, row['train_forward_s'] = timed(model, inputs)
            clocks['encoder'].take(), clocks['decoder'].take()
            loss, row['train_loss_s'] = timed(lambda o, t: aggregate(model.loss(o, t)[0]), outputs, targets)
            row['train_matcher_s'] = matcher.take() if matcher else None
        _, row['train_backward_s'] = timed(loss.backward)
        row['train_peak_gb'] = torch.cuda.max_memory_allocated() / 1e9
        model.zero_grad(set_to_none=True)
        del outputs, loss, inputs, targets
        if index >= warmup:
            rows.append(row)
    keys = [key for key in rows[0] if key.endswith(('_s', '_gb')) and rows[0][key] is not None] + ['hits']
    return {
        'run': str(run),
        'step': step,
        'encoder_mask': config.get('encoder_mask'),
        'repair': config.get('repair'),
        'events': len(rows),
        'median': {key: statistics.median(row[key] for row in rows) for key in keys},
        'rows': rows,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--runs', type=Path, nargs='+', required=True)
    parser.add_argument('--events', type=int, default=8)
    parser.add_argument('--warmup', type=int, default=2)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit('Requires a CUDA GPU.')
    # Several models and event-size buckets in one process exceed torch.compile's default recompile limit (8);
    # past it FlexAttention runs its dense eager path (O(hits^2) memory: 121 GiB at 71k hits).
    torch._dynamo.config.cache_size_limit = 256
    torch._dynamo.config.accumulated_cache_size_limit = 4096
    results = []
    for run in args.runs:
        results.append(profile(run, args.events, args.warmup))
        print(json.dumps({'run': run.name, **{k: round(v, 4) for k, v in results[-1]['median'].items()}}), flush=True)
        torch.cuda.empty_cache()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({'gpu': torch.cuda.get_device_name(), 'results': results}, indent=2) + '\n')


if __name__ == '__main__':
    main()
