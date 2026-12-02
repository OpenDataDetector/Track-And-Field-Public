"""Benchmark the Acorn GNN on a list of graphs using the shared PyTorch timer."""
import argparse
import copy
import json
from pathlib import Path

import torch
from tracking_core.benchmarking import benchmark_latency, eval_numeric_stability

from .benchmark_inputs import config_metadata, digest, load_graph, select_events


class AcornScores(torch.nn.Module):
    """The upstream GNN reads its configured fields from the complete graph."""
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, graph):
        return self.model(graph).sigmoid()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path)
    parser.add_argument('--manifest', type=Path)
    parser.add_argument('--graph-root', type=Path, default=Path('.'))
    parser.add_argument('--split', default='diagnostic')
    parser.add_argument('--events', type=int, default=32)
    parser.add_argument('--backend', choices=['eager', 'compile'], default='eager')
    parser.add_argument('--precision', choices=['fp32', 'tf32', 'fp16', 'bf16'], default='fp32')
    parser.add_argument('--allow-tf32', action='store_true', help='Allow TF32 independently of autocast precision.')
    parser.add_argument('--warmup', type=int, default=3)
    parser.add_argument('--repeats', type=int, default=20)
    parser.add_argument('--shuffle-seed', type=int, default=42)
    parser.add_argument('--compare', action='store_true')
    parser.add_argument('--numeric-repeats', type=int, default=3)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--out', type=Path)
    parser.add_argument('--inspect-environment', action='store_true')
    args = parser.parse_args(argv)
    if args.inspect_environment:
        print(json.dumps({'torch': torch.__version__, 'cuda': torch.version.cuda,
                          'cuda_available': torch.cuda.is_available()}))
        return
    if any(value is None for value in (args.checkpoint, args.manifest, args.out)):
        parser.error('--checkpoint, --manifest and --out are required.')
    if min(args.events, args.warmup, args.repeats) < 1 or args.numeric_repeats < 2:
        parser.error('Positive event/sweep counts and at least two numerical repeats are required.')
    entries = select_events(json.loads(args.manifest.read_text()), args.split, args.events)
    args.out.mkdir(parents=True, exist_ok=False)
    from acorn.stages.edge_classifier.edge_classifier_stage import GraphDataset
    from acorn.stages.edge_classifier.models.interaction_gnn import InteractionGNN2

    state = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
    config = dict(state['hyper_parameters'])
    if config.get('hard_cuts'):
        raise ValueError('Truth-dependent preprocessing is forbidden.')
    config['checkpointing'] = False
    model = InteractionGNN2(config)
    model.load_state_dict(state['state_dict'], strict=True)
    del state
    processor = GraphDataset('.', num_events=0, stage='predict', hparams=config, preprocess=True)
    graphs = []
    for entry in entries:
        graph = load_graph(entry, args.graph_root)
        ids, edges = graph.hit_id.clone(), graph.edge_index.clone()
        graph = processor.preprocess_event(graph)
        if not torch.equal(ids, graph.hit_id) or not torch.equal(edges, graph.edge_index):
            raise ValueError('Preprocessing changed hit or edge identity.')
        graphs.append(graph)
    model = AcornScores(model).eval()
    candidate = torch.compile(copy.deepcopy(model), dynamic=True) if args.backend == 'compile' else copy.deepcopy(model)
    settings = {'device': args.device, 'autocast_dtype': {'fp16': torch.float16, 'bf16': torch.bfloat16}.get(args.precision),
                'allow_tf32': args.allow_tf32 or args.precision == 'tf32',
                'event_ids': [entry['event_id'] for entry in entries]}
    result = benchmark_latency(candidate, graphs, warmup=args.warmup, repeats=args.repeats,
                               shuffle_seed=args.shuffle_seed, **settings)
    result['provenance'] = {'checkpoint_sha256': digest(args.checkpoint), 'manifest_sha256': digest(args.manifest),
                            'backend': args.backend, 'model_config': config_metadata(config)}
    (args.out / 'result.json').write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    if args.compare:
        numeric = eval_numeric_stability(model, candidate, graphs, repeats=args.numeric_repeats, **settings)
        (args.out / 'numerical.json').write_text(json.dumps(numeric, indent=2, allow_nan=False) + '\n')


if __name__ == '__main__':
    main()
