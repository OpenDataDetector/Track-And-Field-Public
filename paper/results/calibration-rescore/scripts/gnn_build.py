"""GNN calibration scan, track building on CPU (2026-12-04). Runs in the pinned Acorn image with Acorn 7e10a43 first on
PYTHONPATH (as runs/gnn-pu200-paper/scripts/gnn_cpu.sh).

Edge scores: $SCRATCH/gnn-pu200-paper/infer/paper/cc0.5/event<id>/edge_scores.pt, written by the repo's
baselines/acorn/adapter/infer_graphs.py with the release checkpoint step-002424000-epoch-0030.ckpt (sha256 9fd81165...)
on the new-cut graphs of manifests/newcuts-paper1000-v1/manifest-16-val1000.json (2026-11-27, ledger a21662ae68).
Builders, per scan point of results/calibration/points.csv:
  fastwalk  baselines/acorn/adapter/rebuild_tracks.build with its WALK set to (walk_min, walk_add) and score_cut_cc,
            exactly as runs/gnn-pu0-acorn/scripts/rebuild_walk.py (used for the paper's c078)
  cc        rebuild_tracks.build, builder cc, score_cut = score_cut_cc of the point
  ccjr      Acorn CCandJunctionRemoval.build_tracks, unchanged, with score_cut = junction_cut = score_cut_cc and
            min_chain_length 7 (the scan's settings); the per-event track lists are captured from its save_tracks call.
Output: OUT/gnn_labels/<point>/<event>.npz (hit_id, label; label -1 = no track), one file per (point, event).
Worker: python gnn_build.py <tasks.txt> <deadline unix seconds>; claims with mkdir, a claim older than 40 min is retaken.
"""
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch_geometric.data import Data

OUT = Path(os.path.expandvars('$SCRATCH/scratch/sprint_1204/calib_rescore'))
SCORES = Path(os.path.expandvars('$SCRATCH/gnn-pu200-paper/infer/paper/cc0.5'))
GRAPHS = Path(os.path.expandvars('$DATA_ROOT/full_odd_new_cuts/graph_construction'))


def ccjr_labels(path, scores_path, cut, event_id):
    from acorn.stages.track_building.models.cc_and_junction_removal import CCandJunctionRemoval

    from adapter.rebuild_tracks import load_graph
    graph = load_graph(path)
    assert int(graph.event_id) == event_id
    scores = torch.load(scores_path, map_location='cpu', weights_only=False)['edge_scores'].float()
    assert len(scores) == graph.edge_index.shape[1]
    ids = graph.hit_id.clone()
    event = Data(hit_id=ids, hit_x=graph.hit_x, hit_r=graph.hit_r, hit_z=graph.hit_z, edge_index=graph.edge_index,
                 edge_scores=scores, num_nodes=len(ids), event_id=event_id)
    event.config = []
    model = CCandJunctionRemoval({'stage': 'track_building', 'model': 'CCandJunctionRemoval', 'score_cut': cut,
                                  'junction_cut': cut, 'min_chain_length': 7, 'stage_dir': str(OUT / 'tmp_ccjr'),
                                  'save_tracks': True, 'save_graph': False})
    captured = []
    model.save_tracks = lambda event, tracks, output_dir: captured.append(tracks)
    model.build_tracks([event], f'w{os.getpid()}')
    labels = np.full(len(ids), -1, dtype=np.int64)
    position = {int(h): i for i, h in enumerate(ids.tolist())}
    for track_id, hits in enumerate(captured[0].tolist()):
        for hit in hits:
            labels[position[int(hit)]] = track_id
    return ids.numpy(), labels


def run(task, entries):
    from adapter import rebuild_tracks
    point, builder, cc, wmin, wadd, event_id = task
    event_id = int(event_id)
    entry = entries[event_id]
    path = Path(entry['path']) if Path(entry['path']).is_absolute() else GRAPHS / entry['source_split'] / Path(
        entry['path']).name
    scores_path = SCORES / f'event{event_id}' / 'edge_scores.pt'
    if builder == 'ccjr':
        return ccjr_labels(path, scores_path, float(cc), event_id)
    if builder == 'fastwalk':
        rebuild_tracks.WALK = {'min': float(wmin), 'add': float(wadd)}
        args = ('fastwalk', path, scores_path, float(cc), 0.5, event_id)
    else:
        args = ('cc', path, scores_path, 0.01, float(cc), event_id)
    got, ids, labels, _ = rebuild_tracks.build(args)
    assert got == event_id
    return np.asarray(ids, dtype=np.int64), np.asarray(labels, dtype=np.int64)


def main():
    import json
    tasks = [line.split() for line in Path(sys.argv[1]).read_text().splitlines() if line.strip()]
    deadline = float(sys.argv[2])
    manifest = json.loads(Path(os.path.expandvars('$DATA_ROOT/manifests/newcuts-paper1000-v1/'
                               'manifest-16-val1000.json')).read_text())
    entries = {int(e['event_id']): e for e in manifest['splits']['validation']}
    torch.set_num_threads(1)
    for task in tasks:
        if time.time() > deadline:
            break
        point, event_id = task[0], task[5]
        out = OUT / 'gnn_labels' / point / f'{event_id}.npz'
        if out.exists():
            continue
        claim = OUT / 'gnn_claims' / point / event_id
        claim.parent.mkdir(parents=True, exist_ok=True)
        try:
            claim.mkdir()
        except FileExistsError:
            if time.time() - claim.stat().st_mtime < 2400:
                continue
        start = time.time()
        try:
            ids, labels = run(task, entries)
        except Exception as error:  # noqa: BLE001 - log and go on
            with open(OUT / 'logs' / 'GNN_FAILED', 'a') as log:
                log.write(f'{" ".join(task)} {type(error).__name__}: {error}\n')
            continue
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_suffix('.tmp.npz')
        np.savez_compressed(tmp, hit_id=ids, label=labels.astype(np.int32))
        tmp.rename(out)
        print(f'{point} {event_id} {time.time() - start:.1f}s {int((labels >= 0).sum())} labelled', flush=True)


if __name__ == '__main__':
    main()
