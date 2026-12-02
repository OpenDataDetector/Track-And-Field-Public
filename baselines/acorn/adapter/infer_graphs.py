"""Run the pinned Acorn model/CC code directly on manifest-selected saved graphs."""
import argparse
import gzip
import hashlib
import io
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path

import torch
from acorn.stages.edge_classifier.edge_classifier_stage import GraphDataset
from acorn.stages.edge_classifier.models.interaction_gnn import InteractionGNN2
from acorn.stages.track_building.models.connected_components import ConnectedComponents
from torch_geometric.data import Data
from tracking_core.schema import RunMeta, write_predictions

from adapter.convert import GraphTracks, graphs_to_predictions


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--graph-root", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--split", default="validation")
    parser.add_argument("--events", type=int, default=4)
    parser.add_argument("--score-cut", type=float, default=0.5)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("Acorn inference must run in a GPU allocation.")
    if os.environ.get("PILOT_SINGLE_GPU") == "1" and torch.cuda.device_count() != 1:
        raise RuntimeError("Reference batch GPU isolation failed.")
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    manifest = json.loads(args.manifest.read_text())
    entries = manifest["splits"][args.split][:args.events]
    if not entries:
        raise ValueError("No manifest-selected events.")
    paths = [Path(entry["path"]) if Path(entry["path"]).is_absolute()
             else args.graph_root / entry["source_split"] / Path(entry["path"]).name for entry in entries]
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    hparams = dict(state["hyper_parameters"])
    if hparams.get("hard_cuts"):
        raise RuntimeError("Truth-dependent hard cuts are not allowed in inference.")
    hparams["checkpointing"] = False
    model = InteractionGNN2(hparams)
    model.load_state_dict(state["state_dict"], strict=True)
    model = model.cuda().eval()
    processor = GraphDataset(str(paths[0].parent), num_events=0,
                             stage="predict", hparams=hparams, preprocess=True)
    builder = ConnectedComponents({"stage": "track_building", "model": "ConnectedComponents",
                                   "stage_dir": str(args.out), "variable_with_prefix": True})
    args.out.mkdir(parents=True, exist_ok=True)
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")  # noqa: UP017 - pinned container Python
    checkpoint_hash = hashlib.sha256(args.checkpoint.read_bytes()).hexdigest()
    config = {"checkpoint": str(args.checkpoint), "checkpoint_sha256": checkpoint_hash,
              "score_cut": args.score_cut, "source_mode": "precomputed_candidate_graphs",
              "graph_construction_time": "not included", "split": args.split,
              "checkpointing_during_inference": False, "torch": torch.__version__}
    config.update(target_vertices=manifest.get("target_vertices"),
                  event_scope=manifest.get("scope", "full_pileup_source_events"),
                  manifest_sha256=hashlib.sha256(args.manifest.read_bytes()).hexdigest())
    timing = []
    for entry, path in zip(entries, paths, strict=True):
        tick = time.monotonic()
        if entry.get("graph_sha256") and hashlib.sha256(path.read_bytes()).hexdigest() != entry["graph_sha256"]:
            raise ValueError("Derived graph differs from the frozen manifest checksum.")
        with gzip.open(path, "rb") as stream:
            graph = torch.load(io.BytesIO(stream.read()), map_location="cpu", weights_only=False)
        if isinstance(graph, dict):
            graph = Data(**graph)
        if int(graph.event_id) != entry["event_id"]:
            raise RuntimeError("Manifest and graph event IDs disagree.")
        original_ids = graph.hit_id.clone()
        original_x = graph.hit_x.clone()
        original_edges = graph.edge_index.clone()
        loaded = time.monotonic()
        graph = processor.preprocess_event(graph)
        if not torch.equal(original_ids, graph.hit_id) or not torch.equal(original_edges, graph.edge_index):
            raise RuntimeError("Inference preprocessing changed the candidate graph/hit set.")
        processed = time.monotonic()
        gpu_graph = Data(edge_index=graph.edge_index.cuda(), num_nodes=graph.num_nodes)
        for key in hparams["node_features"] + hparams["edge_features"]:
            gpu_graph[key] = graph[key].cuda()
        torch.cuda.synchronize()
        transferred = time.monotonic()
        torch.cuda.reset_peak_memory_stats()
        with torch.no_grad():
            scores = model(gpu_graph).sigmoid()
        torch.cuda.synchronize()
        inferred = time.monotonic()
        cc_graph = Data(hit_x=original_x, hit_id=original_ids,
                        edge_index=original_edges, edge_scores=scores.cpu())
        cc_graph = builder._build_event(cc_graph, score_cut=args.score_cut)
        clustered = time.monotonic()
        event_dir = args.out / f'event{entry["event_id"]}'
        event_dir.mkdir()
        torch.save({"edge_scores": scores.cpu(), "event_id": entry["event_id"]}, event_dir / "edge_scores.pt")
        prediction = graphs_to_predictions([GraphTracks(
            entry["event_id"], original_ids.tolist(), cc_graph.hit_track_labels.cpu().tolist())])
        write_predictions(prediction, event_dir, RunMeta(run_id=run_id, implementation="baselines:acorn:saved_graphs",
                                                        config=config, wrote_at=datetime.now(timezone.utc).isoformat()))  # noqa: UP017
        record = {"event_id": entry["event_id"], "hits": len(original_ids), "edges": len(scores),
                  "load_seconds": loaded - tick, "preprocess_seconds": processed - loaded,
                  "transfer_seconds": transferred - processed, "gnn_seconds": inferred - transferred,
                  "track_building_seconds": clustered - inferred,
                  "peak_gpu_memory_gb": torch.cuda.max_memory_allocated() / 1e9}
        timing.append(record)
        (args.out / "timing.json").write_text(json.dumps({"config": config, "events": timing}, indent=2) + "\n")
        print(json.dumps(record), flush=True)
        del graph, gpu_graph, cc_graph, scores


if __name__ == "__main__":
    main()
