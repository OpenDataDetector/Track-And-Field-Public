"""Rebuild Acorn tracks from saved GNN edge scores with the pinned walkthrough track builders (CPU).

infer_graphs.py stores each event's InteractionGNN2 edge scores (`event<id>/edge_scores.pt`). This reruns only
the track-building stage on those scores with Acorn's own code, so builders can be compared on identical edge
scores without GPU time:
  fastwalk  FastWalkthrough (examples/fastwalkthrough): CC on edges > score_cut_cc, cycles removed, simple paths
            kept, walkthrough from min/add cuts, lookback, walk_mode 2
  ccwalk    CCandWalk (examples/ACAT_2025, ATLAS Rel.24): the same cuts, score-guided walk, guidance mode 2
  cc        ConnectedComponents at --score-cut (the baseline's builder)
Defaults are the Acorn example settings (score_cut_cc 0.01, walk min 0.1, add 0.6). The paper's GNN uses
FastWalkthrough with --score-cut-cc 0.075 --walk-min 0.2 --walk-add 0.6 (paper/results/appendix/acorn-track-builder.json).
"""
import argparse
import gzip
import hashlib
import io
import json
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import torch
from torch_geometric.data import Data

WALK = {"min": 0.1, "add": 0.6}


def load_graph(path):
    with gzip.open(path, "rb") as stream:
        graph = torch.load(io.BytesIO(stream.read()), map_location="cpu", weights_only=False)
    return Data(**graph) if isinstance(graph, dict) else graph


def build(task):
    from acorn.stages.track_building.models import cc_and_walk_utils, fast_walkthrough_utils
    from acorn.stages.track_building.models.connected_components import ConnectedComponents
    builder, path, scores_path, score_cut_cc, score_cut, walk, event_id = task
    graph = load_graph(path)
    if int(graph.event_id) != event_id:
        raise RuntimeError("Manifest and graph event IDs disagree.")
    saved = torch.load(scores_path, map_location="cpu", weights_only=False)
    scores = saved["edge_scores"].float()
    if len(scores) != graph.edge_index.shape[1]:
        raise RuntimeError("Saved edge scores do not match the graph.")
    ids = graph.hit_id.clone()
    tick = time.process_time()
    labels = torch.full((len(ids),), -1, dtype=torch.long)
    if builder == "cc":
        cc = ConnectedComponents({"stage": "track_building", "model": "ConnectedComponents", "variable_with_prefix": True})
        out = cc._build_event(Data(hit_x=graph.hit_x, hit_id=ids, edge_index=graph.edge_index, edge_scores=scores),
                              score_cut=score_cut)
        labels = out.hit_track_labels.cpu().long()
    else:
        work = Data(edge_index=graph.edge_index, hit_id=ids, hit_x=graph.hit_x, num_nodes=len(ids), hit_r=graph.hit_r, hit_z=graph.hit_z,
                    edge_scores=scores)
        tracks = {}
        if builder == "fastwalk":  # FastWalkthrough._build_tracks_one_evt
            filtered = fast_walkthrough_utils.filter_graph(work, "edge_scores", score_cut_cc)
            filtered = cc_and_walk_utils.remove_cycles(filtered)
            tracks["cc"], filtered = fast_walkthrough_utils.get_simple_path(filtered)
            tracks["walk"] = fast_walkthrough_utils.walk_through(filtered, "edge_scores", walk["min"], walk["add"],
                                                                 False, 2, True)
        else:  # CCandWalk._build_tracks_one_evt with score_guided_walk, guidance_mode_walk 2
            work = cc_and_walk_utils.remove_cycles(work)
            G = cc_and_walk_utils.filter_graph(work, "edge_scores", score_cut_cc)
            G = cc_and_walk_utils.topological_sort_graph(G)
            tracks["cc"] = cc_and_walk_utils.get_simple_path(G)
            tracks["walk"] = cc_and_walk_utils.walk_through_score_guided(G, "edge_scores", walk["min"], walk["add"], 2)
        position = {int(h): i for i, h in enumerate(ids.tolist())}
        for track_id, track in enumerate(cc_and_walk_utils.join_track_lists(tracks)):
            for hit in track:
                labels[position[int(hit)]] = track_id
    return event_id, ids.tolist(), labels.tolist(), time.process_time() - tick


def main():
    from tracking_core.schema import RunMeta, write_predictions

    from adapter.convert import GraphTracks, graphs_to_predictions
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--graph-root", type=Path, required=True)
    parser.add_argument("--scores-from", type=Path, required=True, help="infer_graphs.py output with event*/edge_scores.pt")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--builder", choices=["fastwalk", "ccwalk", "cc"], required=True)
    parser.add_argument("--split", default="validation")
    parser.add_argument("--events", type=int, default=128)
    parser.add_argument("--score-cut-cc", type=float, default=0.01)
    parser.add_argument("--score-cut", type=float, default=0.5, help="cc builder only")
    parser.add_argument("--walk-min", type=float, default=WALK["min"], help="fastwalk and ccwalk: walk minimum score")
    parser.add_argument("--walk-add", type=float, default=WALK["add"], help="fastwalk and ccwalk: walk add score")
    parser.add_argument("--workers", type=int, default=32)
    args = parser.parse_args()
    walk = {"min": args.walk_min, "add": args.walk_add}
    manifest = json.loads(args.manifest.read_text())
    entries = manifest["splits"][args.split][:args.events]
    tasks = []
    for entry in entries:
        path = Path(entry["path"]) if Path(entry["path"]).is_absolute() else args.graph_root / entry["source_split"] / Path(entry["path"]).name
        tasks.append((args.builder, path, args.scores_from / f'event{entry["event_id"]}' / "edge_scores.pt",
                      args.score_cut_cc, args.score_cut, walk, entry["event_id"]))
    config = {"builder": args.builder, "score_cut_cc": args.score_cut_cc, "score_cut_walk": walk,
              "score_cut": args.score_cut, "scores_from": str(args.scores_from), "split": args.split,
              "manifest_sha256": hashlib.sha256(args.manifest.read_bytes()).hexdigest()}
    args.out.mkdir(parents=True, exist_ok=False)
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")  # noqa: UP017 - pinned container Python
    timing = []
    with ProcessPoolExecutor(args.workers) as pool:
        for event_id, ids, labels, seconds in pool.map(build, tasks):
            event_dir = args.out / f"event{event_id}"
            event_dir.mkdir()
            write_predictions(graphs_to_predictions([GraphTracks(event_id, ids, labels)]), event_dir,
                              RunMeta(run_id=run_id, implementation=f"baselines:acorn:{args.builder}", config=config,
                                      wrote_at=datetime.now(timezone.utc).isoformat()))  # noqa: UP017
            timing.append({"event_id": event_id, "track_building_cpu_seconds": seconds})
            print(json.dumps(timing[-1]), flush=True)
    (args.out / "timing.json").write_text(json.dumps({"config": config, "events": timing}, indent=2) + "\n")


if __name__ == "__main__":
    main()
