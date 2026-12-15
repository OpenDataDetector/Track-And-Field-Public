"""Prepare explicit split/vertex subsets, reading each source shard once per table."""

import argparse
import atexit
import fcntl
import gzip
import json
import multiprocessing
import os
import socket
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

os.environ["POLARS_MAX_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

import numpy as np  # noqa: E402
import polars as pl  # noqa: E402
import pyarrow as pa  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402
import torch  # noqa: E402
from ml_tracking.experiments.colliderml.graph_data import adapt_graph, load_graph  # noqa: E402
from ml_tracking.experiments.colliderml.vertex_subset import (  # noqa: E402
    select_collision_particles,
    select_hit_rows,
    selected_node_positions,
    subset_graph,
)

from ..paths import digest  # noqa: E402
from .raw_fixture import SOURCE  # noqa: E402
from .source import read_events, resolve_graph_path  # noqa: E402


def rows(folder, event_ids):
    for event_id, table, path in read_events(SOURCE, folder, event_ids):
        yield event_id, pl.from_arrow(table), path


def prepare_group(task):
    entries, out = task[:2]
    vertices = task[2] if len(task) > 2 else 1
    torch.set_num_threads(1)
    pa.set_cpu_count(1)
    out = Path(out)
    records, remaining = [], {}
    for entry in entries:
        root = out / "events" / f"event{entry['event_id']}"
        marker = root / "complete.json"
        if marker.exists():
            record = json.loads(marker.read_text())
            if (
                record.get('target_vertices', 1) != vertices
                or record["source_graph"] != entry["path"]
                or digest(record["path"]) != record["graph_sha256"]
            ):
                raise ValueError("Existing derived event has different provenance.")
            if any(digest(root / name) != checksum for name, checksum in record["raw_sha256"].items()):
                raise ValueError("Existing raw derived data checksum differs.")
            records.append(record)
        else:
            root.mkdir(parents=True, exist_ok=True)
            remaining[entry["event_id"]] = entry
    if not remaining:
        return records
    audits = {}
    for event_id, particles, source in rows("truth/particles", set(remaining)):
        selected, audit = select_collision_particles(particles, vertices)
        root = out / "events" / f"event{event_id}"
        pq.write_table(selected.to_arrow(), root / "particles.parquet", compression="zstd")
        audits[event_id] = {**audit, "source_particles_path": str(source)}
    for event_id, hits, source in rows("reco/tracker_hits", set(remaining)):
        entry = remaining[event_id]
        root = out / "events" / f"event{event_id}"
        particles = pl.read_parquet(root / "particles.parquet")
        selected_hits, positions = select_hit_rows(hits, particles)
        graph = load_graph(entry["path"])
        raw_count = hits["particle_id"].list.len().item()
        nodes, coverage = selected_node_positions(graph, raw_count, positions)
        derived = subset_graph(graph, nodes, vertices)
        for axis in ("x", "y", "z"):
            if not np.array_equal(derived["hit_" + axis].numpy(), selected_hits[axis].item().to_numpy()):
                raise ValueError("Derived graph/raw coordinates differ.")
        _, targets = adapt_graph(derived, sparse_masks=True)
        path = root / f"event{event_id}.pyg.gz"
        with gzip.open(path, "wb") as stream:
            torch.save(derived, stream)
        pq.write_table(selected_hits.to_arrow(), root / "hits.parquet", compression="zstd")
        np.save(root / "source_hit_ids.npy", derived["source_hit_id"].numpy())
        record = {
            "event_id": event_id,
            "source_split": entry.get('logical_split', 'train'),
            "source_index": entry["source_index"],
            "path": str(path),
            "source_graph": entry["path"],
            "source_graph_sha256": digest(entry["path"]),
            "graph_sha256": digest(path),
            "source_hits": str(source),
            "raw_source_hits": raw_count,
            "hits": len(positions),
            "edges": derived["edge_index"].shape[1],
            "targets": int(targets["raw_selected_particles"].item()),
            **audits[event_id],
            **coverage,
            "preparation_script_sha256": digest(__file__),
            "raw_sha256": {
                name: digest(root / name) for name in ("hits.parquet", "particles.parquet", "source_hit_ids.npy")
            },
        }
        temporary = root / "complete.tmp"
        temporary.write_text(json.dumps(record, indent=2) + "\n")
        temporary.replace(root / "complete.json")
        records.append(record)
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--start", type=int, required=True)
    parser.add_argument("--stop", type=int, required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument('--vertices', type=int, default=1, help='Total primary vertices including hard scatter.')
    parser.add_argument('--split', choices=['train', 'validation', 'test'], default='train')
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text())
    if (
        not 0 <= args.start < args.stop <= len(manifest["splits"][args.split])
        or not 1 <= args.workers <= 4
        or args.vertices < 1
    ):
        raise ValueError("Invalid bounded training range or worker count.")
    plan = {
        "source_manifest": str(args.manifest.resolve()),
        "source_manifest_sha256": digest(args.manifest),
        "start": args.start,
        "stop": args.stop,
        "target_vertices": args.vertices,
        "split": args.split,
        "detector": "full",
        "script_sha256": digest(__file__),
    }
    plan.update(source_root=str(SOURCE), graph_root=os.environ.get("COLLIDERML_GRAPH_ROOT"))
    args.out.mkdir(parents=True, exist_ok=True)
    lock = (args.out / ".preparation.lock").open("a")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError as error:
        if error.errno != 524:  # ENOTSUPP: CFS on compute nodes has no flock; fall back to an exclusive marker
            raise
        marker = args.out / ".preparation.owner"
        descriptor = os.open(marker, os.O_CREAT | os.O_EXCL | os.O_WRONLY)  # FileExistsError if another run owns it
        os.write(descriptor, f"{socket.gethostname()} {os.getpid()}\n".encode())
        os.close(descriptor)
        atexit.register(marker.unlink, missing_ok=True)
    plan_path = args.out / "plan.json"
    if plan_path.exists() and json.loads(plan_path.read_text()) != plan:
        raise ValueError("Refusing to mix a different preparation plan.")
    plan_path.write_text(json.dumps(plan, indent=2) + "\n")
    groups = {}
    for index in range(args.start, args.stop):
        entry = dict(manifest["splits"][args.split][index], source_index=index, logical_split=args.split)
        entry["path"] = str(resolve_graph_path(entry["path"]))
        groups.setdefault(entry["event_id"] // 100, []).append(entry)
    records = []
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        futures = [pool.submit(prepare_group, (entries, str(args.out), args.vertices)) for entries in groups.values()]
        with (args.out / "events.jsonl").open("w") as journal:
            try:
                for future in as_completed(futures):
                    for record in future.result():
                        records.append(record)
                        journal.write(json.dumps(record) + "\n")
                    journal.flush()
                    print(
                        json.dumps({"completed_events": len(records), "requested_events": args.stop - args.start}),
                        flush=True,
                    )
            except BaseException:
                for future in futures:
                    future.cancel()
                raise
    records.sort(key=lambda entry: entry["source_index"])
    (args.out / "ready.json").write_text(json.dumps({"plan": plan, "events": records}, indent=2) + "\n")


if __name__ == "__main__":
    main()
