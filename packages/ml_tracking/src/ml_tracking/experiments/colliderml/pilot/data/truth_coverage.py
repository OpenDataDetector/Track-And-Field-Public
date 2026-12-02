"""Compare graph-derived training targets to complete raw-event truth associations."""
import argparse
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from ml_tracking.experiments.colliderml.graph_data import adapt_graph, load_graph


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--fixture", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    hits = {row["event_id"]: row for row in pq.read_table(args.fixture / "hits").to_pylist()}
    particles = {row["event_id"]: row for row in pq.read_table(args.fixture / "particles").to_pylist()}
    manifest = json.loads(args.manifest.read_text())
    paths = {int(entry["event_id"]): entry["path"] for entries in manifest["splits"].values() for entry in entries}
    result = []
    for event_id, hit in hits.items():
        graph = load_graph(paths[event_id])
        inputs, targets = adapt_graph(graph, sparse_masks=True)
        raw_ids = np.asarray(hit["particle_id"], dtype=np.int64)
        raw_particle = particles[event_id]
        particle_ids = np.asarray(raw_particle["particle_id"], dtype=np.int64)
        pt = np.hypot(raw_particle["px"], raw_particle["py"])
        eta = np.arcsinh(np.asarray(raw_particle["pz"]) / np.maximum(pt, 1e-12))
        hit_particles, counts = np.unique(raw_ids, return_counts=True)
        selected = np.unique(particle_ids[(pt >= 1) & (np.abs(eta) <= 3)
                                         & np.isin(particle_ids, hit_particles[counts >= 5])])
        graph_ids = targets["particle_id"][targets["particle_valid"]].numpy()
        indptr = targets["particle_sihit_indptr"].numpy()
        indices = targets["particle_sihit_indices"].numpy()
        assigned_raw_hits = inputs["sihit_original_hit_id"][0].numpy()[indices]
        graph_label_ids = np.repeat(targets["particle_id"][0].numpy(), np.diff(indptr))
        exact_labels = raw_ids[assigned_raw_hits] == graph_label_ids
        covered = np.zeros(len(raw_ids), dtype=bool)
        covered[assigned_raw_hits[exact_labels]] = True
        selected_raw_hits = np.isin(raw_ids, selected)
        coordinate_errors = {axis: float(np.max(np.abs(np.asarray(hit[axis], dtype=np.float32)
                                                       - graph["hit_" + axis].numpy())))
                             for axis in ("x", "y", "z")}
        item = {"event_id": event_id, "raw_hits": len(raw_ids),
                "coordinate_max_error_mm": coordinate_errors,
                "raw_selected_particles": len(selected), "graph_selected_particles": len(graph_ids),
                "raw_particles_missing_in_graph_targets": np.setdiff1d(selected, graph_ids).tolist(),
                "graph_particles_outside_raw_selection": np.setdiff1d(graph_ids, selected).tolist(),
                "raw_selected_hits": int(selected_raw_hits.sum()),
                "correctly_covered_selected_hits": int((selected_raw_hits & covered).sum()),
                "uncovered_selected_hits": int((selected_raw_hits & ~covered).sum()),
                "wrong_particle_labels": int((~exact_labels).sum())}
        result.append(item)
        print(json.dumps(item), flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
