"""Stage exact raw events and a clearly labelled truth-assignment plumbing fixture."""

import argparse
import hashlib
import json
import os
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq
from tracking_core.schema import RunMeta, write_predictions

from .source import read_events

SOURCE = Path(os.environ.get("COLLIDERML_SOURCE_ROOT", "colliderml/simulation/full_pileup/ttbar/v1/parquet"))


def extract(folder, event_id):
    rows = list(read_events(SOURCE, folder, {event_id}))
    _, table, path = rows[0]
    return table, path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--events", type=int, nargs="+", default=[1])
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if (args.out / "fixture.json").exists():
        raise SystemExit("Refusing to overwrite a frozen raw fixture.")
    if len(set(args.events)) != len(args.events):
        raise SystemExit("Repeated event IDs.")
    pa.set_cpu_count(4)
    args.out.mkdir(parents=True, exist_ok=True)
    collected = {"hits": [], "particles": [], "tracks": []}
    provenance = []
    frames = []
    for event_id in args.events:
        rows = {}
        for kind, folder in (
            ("hits", "reco/tracker_hits"),
            ("particles", "truth/particles"),
            ("tracks", "reco/tracks"),
        ):
            table, path = extract(folder, event_id)
            collected[kind].append(table)
            rows[kind] = table.to_pylist()[0]
            provenance.append({"kind": kind, "event_id": event_id, "source": str(path)})
        hits, particles = rows["hits"], rows["particles"]
        hit_pid = np.asarray(hits["particle_id"], dtype=np.int64)
        particle_id = np.asarray(particles["particle_id"], dtype=np.int64)
        pt = np.hypot(particles["px"], particles["py"])
        eta = np.arcsinh(np.asarray(particles["pz"]) / np.maximum(pt, 1e-12))
        ids, counts = np.unique(hit_pid, return_counts=True)
        eligible_hit_ids = ids[counts >= 5]
        selected = np.unique(particle_id[(pt >= 1) & (np.abs(eta) <= 3) & np.isin(particle_id, eligible_hit_ids)])
        labels = np.full(len(hit_pid), -1, dtype=np.int64)
        matched = np.isin(hit_pid, selected)
        labels[matched] = np.searchsorted(selected, hit_pid[matched])
        frames.append(
            pl.DataFrame(
                {
                    "event_id": np.full(len(hit_pid), event_id, dtype=np.uint64),
                    "hit_id": np.arange(len(hit_pid), dtype=np.uint64),
                    "predicted_track_id": labels,
                    "score": np.where(matched, 1.0, np.nan).astype(np.float32),
                }
            )
        )
        print(json.dumps({"event_id": event_id, "hits": len(hit_pid), "oracle_particles": len(selected)}), flush=True)
    files = {}
    for kind, tables in collected.items():
        directory = args.out / kind
        directory.mkdir(exist_ok=True)
        path = directory / "events.parquet"
        pq.write_table(pa.concat_tables(tables), path, compression="zstd")
        files[kind] = {"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    write_predictions(
        pl.concat(frames),
        args.out / "oracle",
        RunMeta(
            run_id="oracle-plumbing-check",
            implementation="diagnostic:truth_assignment",
            config={"purpose": "Evaluator plumbing only; not a model result", "events": args.events},
            wrote_at=datetime.now(UTC).isoformat(),
        ),
    )
    manifest = {
        "event_ids": args.events,
        "event_id_remap": dict(enumerate(args.events)),
        "files": files,
        "sources": provenance,
        "oracle_is_not_model_prediction": True,
    }
    (args.out / "fixture.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Staged {args.out}", flush=True)


if __name__ == "__main__":
    main()
