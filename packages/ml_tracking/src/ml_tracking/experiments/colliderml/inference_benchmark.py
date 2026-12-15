"""Attention graph-list adapters using the shared PyTorch benchmark API."""

import argparse
import copy
import hashlib
import json
from pathlib import Path

import torch
from tracking_core.benchmarking import benchmark_latency, eval_numeric_stability


class AttentionPredictions(torch.nn.Module):
    def __init__(self, model, architecture):
        super().__init__()
        if architecture not in ('filter', 'edgegeo', 'flexgeo', 'vanilla'):
            raise ValueError('Unknown attention architecture.')
        self.model, self.architecture = model, architecture

    def forward(self, graph):
        output = self.model(graph)
        if self.architecture == 'filter':
            return output['final']['hit_filter']['sihit_logit'].float().sigmoid()
        return self.model.predict({'final': output['final']})

    def prepare_compilation(self):
        from .geometric_flex import GeometricFlexEncoder
        from .inference_compile import prepare_compilation

        geometric = any(isinstance(module, GeometricFlexEncoder) for module in self.modules())
        prepare_compilation(self, eager_topology=geometric)
        self.model = torch.compile(self.model, dynamic=True)


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        '--architecture',
        choices=['filter', 'edgegeo', 'flexgeo', 'vanilla'],
        required=True,
        help='filter: hit filter; edgegeo: GraphMF; flexgeo: RopeMF; vanilla: VanillaMF.',
    )
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--prepared', type=Path, help='Frozen keep-EVENT.pt selections for trackers.')
    parser.add_argument('--events', type=int, default=32)
    parser.add_argument('--compile', action='store_true')
    parser.add_argument('--precision', choices=['bf16', 'fp16', 'fp32'], default='bf16')
    parser.add_argument('--allow-tf32', action='store_true')
    parser.add_argument('--warmup', type=int, default=3)
    parser.add_argument('--repeats', type=int, default=20)
    parser.add_argument('--shuffle-seed', type=int, default=42)
    parser.add_argument('--compare', action='store_true')
    parser.add_argument('--numeric-repeats', type=int, default=3)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument(
        '--decoder-masks',
        choices=['contiguous', 'as-trained'],
        default='contiguous',
        help='Trackers: contiguous decoder attention masks (fused SDPA; same weights, outputs equal up '
        'to bf16 rounding) or the decoder attention recorded in the checkpoint config.',
    )
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args(argv)
    if min(args.events, args.warmup, args.repeats) < 1 or args.numeric_repeats < 2:
        parser.error('Positive event/sweep counts and at least two numerical repeats are required.')
    if args.architecture != 'filter' and args.prepared is None:
        parser.error('Trackers require explicit frozen --prepared filter selections.')
    if args.architecture == 'filter' and args.prepared is not None:
        parser.error('Filter benchmarks require the complete graph, without --prepared selections.')
    from .graph_data import adapt_graph, load_graph
    from .paper_model import filter_from_checkpoint
    from .pilot.infer.checkpoint import load_model

    entries = json.loads(args.manifest.read_text())['splits']['diagnostic'][: args.events]
    if len(entries) != args.events or len({e['event_id'] for e in entries}) != args.events:
        raise ValueError('Require the complete unique cohort.')
    args.out.mkdir(parents=True, exist_ok=False)
    if args.architecture == 'filter':
        model = filter_from_checkpoint(torch.load(args.checkpoint, map_location='cpu', weights_only=False)).eval()
    else:
        model, _, _ = load_model(args.checkpoint, 'cpu', decoder_masks=args.decoder_masks)
    graphs = []
    for entry in entries:
        keep = (
            torch.load(args.prepared / f'keep-{entry["event_id"]}.pt', map_location='cpu', weights_only=True)
            if args.prepared
            else None
        )
        graph, _ = adapt_graph(load_graph(entry['path']), keep_ids=keep, build_masks=False)
        graph['event_id'] = entry['event_id']
        graphs.append(graph)
    eager = AttentionPredictions(model, args.architecture).eval()
    candidate = copy.deepcopy(eager)
    if args.compile:
        candidate.prepare_compilation()
    settings = {
        'device': args.device,
        'autocast_dtype': {'bf16': torch.bfloat16, 'fp16': torch.float16}.get(args.precision),
        'allow_tf32': args.allow_tf32,
    }
    with torch._dynamo.config.patch(specialize_float=True):
        result = benchmark_latency(
            candidate, graphs, warmup=args.warmup, repeats=args.repeats, shuffle_seed=args.shuffle_seed, **settings
        )
        result['provenance'] = {
            'checkpoint_sha256': digest(args.checkpoint),
            'manifest_sha256': digest(args.manifest),
            'architecture': args.architecture,
            'compiled': args.compile,
            'decoder_masks': None if args.architecture == 'filter' else args.decoder_masks,
        }
        (args.out / 'result.json').write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
        if args.compare:
            numeric = eval_numeric_stability(eager, candidate, graphs, repeats=args.numeric_repeats, **settings)
            (args.out / 'numerical.json').write_text(json.dumps(numeric, indent=2, allow_nan=False) + '\n')


if __name__ == '__main__':
    main()
