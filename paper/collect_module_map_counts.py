"""Extract paired truth-edge counts from saved graphs using Acorn's reader and cuts."""
import argparse
import hashlib
import json
import os
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from figscripts.figures.module_map_plots import edge_counts, validate_pair


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def select_ids(candidates, count, explicit):
    ids = sorted(candidates['new_cuts'])[:count] if explicit is None else [str(i) for i in explicit]
    if count < 1 or len(ids) != count or len(set(ids)) != count:
        raise ValueError('Requested cohort must contain the specified number of distinct events')
    if not all(i in files for files in candidates.values() for i in ids):
        raise ValueError('Requested common cohort is unavailable')
    return ids


def collect_one(task):
    event_id, paths, selection, bins, acorn = task
    sys.path.insert(0, acorn)
    import torch
    from acorn.stages.graph_construction.graph_construction_stage import EventDataset
    from acorn.utils.mapping_utils import get_condition_lambda

    torch.set_num_threads(1)
    result = {}
    for name, path in paths.items():
        path = Path(path)
        dataset = EventDataset(str(path.parent.parent), path.parent.name, 0,
                               hparams={'variable_with_prefix': True})
        dataset.evt_ids = [event_id]
        event = dataset.get(0)
        mask = torch.ones(event.track_to_edge_map.shape[0], dtype=torch.bool)
        for key, value in selection.items():
            mask &= get_condition_lambda(key, value)(event)
        pt = event.track_particle_pt[mask].cpu().numpy()
        kept = (event.track_to_edge_map[mask] >= 0).cpu().numpy()
        edges = event.hit_id[event.track_edges[:, mask]].cpu().numpy()
        truth = hashlib.sha256()
        for array in (edges, pt):
            truth.update(str((array.shape, array.dtype.str)).encode())
            truth.update(array.tobytes())
        counts = edge_counts(pt, kept, bins)
        counts.update(event_id=event_id, truth_sha256=truth.hexdigest(),
                      target_total=len(pt), target_kept=int(kept.sum()),
                      graph_edges=int(event.edge_index.shape[1]),
                      source={'path': str(path), 'bytes': path.stat().st_size,
                              'mtime_ns': path.stat().st_mtime_ns})
        result[name] = counts
        del event, dataset
    validate_pair(result['meanrms4'], result['new_cuts'])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--acorn', required=True, type=Path)
    parser.add_argument('--meanrms4', required=True, type=Path, help='Graph-construction root with testset/')
    parser.add_argument('--new-cuts', required=True, type=Path)
    parser.add_argument('--selection', required=True, type=Path, help='Acorn evaluation YAML')
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--events', type=int, default=1000)
    parser.add_argument('--split', choices=['testset', 'valset'], default='testset')
    parser.add_argument('--event-ids', type=Path, help='JSON list of exact event IDs, preserving order')
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--shard', type=int, default=0, help='Process every --shards-th event from this offset')
    parser.add_argument('--shards', type=int, default=1,
                        help='With more than one shard, the output directory is shared, finished events are skipped '
                             'and condense_module_map_counts.py combines the per-event files')
    parser.add_argument('--acorn-revision', help='Acorn commit when --acorn is an exported tree, not a git checkout')
    args = parser.parse_args()
    import yaml

    selection = yaml.safe_load(args.selection.read_text())['target_tracks']
    roots = {'meanrms4': args.meanrms4, 'new_cuts': args.new_cuts}
    candidates = {}
    for name, root in roots.items():
        files = {p.name.removeprefix('event').split('.')[0].removesuffix('-graph'): str(p)
                 for p in (root / args.split).glob('event*.pyg*')}
        candidates[name] = files
    ids = select_ids(candidates, args.events, json.loads(args.event_ids.read_text()) if args.event_ids else None)
    bins = np.logspace(0, np.log10(50), 10).tolist()
    sharded = args.shards > 1
    args.output.mkdir(parents=True, exist_ok=sharded)
    (args.output / 'events').mkdir(exist_ok=sharded)
    revision = args.acorn_revision or subprocess.check_output(
        ['git', '-C', str(args.acorn), 'rev-parse', 'HEAD'], text=True).strip()
    manifest = {'schema_version': 1, 'event_ids': ids, 'pt_bins_gev': bins,
                'selection_yaml': args.selection.read_text(), 'selection_sha256': digest(args.selection),
                'split': args.split,
                'cohort': 'Explicit event manifest' if args.event_ids else 'First lexicographically sorted event IDs',
                'event_ids_sha256': digest(args.event_ids) if args.event_ids else None,
                'acorn_revision': revision,
                'source_hashes': {str(p): digest(p) for p in [Path(__file__), Path(__file__).parent / 'figscripts/figures/module_map_plots.py',
                    args.acorn / 'acorn/stages/graph_construction/graph_construction_stage.py',
                    args.acorn / 'acorn/utils/mapping_utils.py', args.acorn / 'acorn/utils/loading_utils.py']},
                'graph_identity_note': 'Source paths/sizes/mtimes and selected truth fingerprints retained; graph files are not content-hashed.',
                'workers': args.workers, 'shards': args.shards, 'pid': os.getpid()}
    manifest_path = args.output / ('manifest.json' if not sharded else f'manifest-shard{args.shard}.json')
    manifest_path.write_text(json.dumps(manifest, indent=2))
    todo = [i for i in ids[args.shard::args.shards] if not (args.output / 'events' / f'{i}.json').exists()]
    tasks = [(i, {name: files[i] for name, files in candidates.items()}, selection, bins, str(args.acorn)) for i in todo]
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for row in pool.map(collect_one, tasks):
            event_id = row['meanrms4']['event_id']
            partial = args.output / 'events' / f'.{event_id}.json.part'
            partial.write_text(json.dumps(row))
            partial.rename(args.output / 'events' / f'{event_id}.json')
            rows.append(row)
            if len(rows) % 10 == 0 or len(rows) == 1:
                print(f'Paired events verified: {len(rows)}/{len(todo)}', flush=True)
    if sharded:
        return
    payload = dict(manifest, events=rows)
    (args.output / 'counts.json').write_text(json.dumps(payload, indent=2))
    summary = {}
    for name in roots:
        selected = [r[name] for r in rows]
        summary[name] = {'efficiency': sum(r['target_kept'] for r in selected) / sum(r['target_total'] for r in selected),
                         'mean_edges': float(np.mean([r['graph_edges'] for r in selected]))}
    (args.output / 'complete.json').write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary), flush=True)


if __name__ == '__main__':
    main()
