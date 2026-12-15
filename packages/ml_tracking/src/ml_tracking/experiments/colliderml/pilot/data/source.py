"""Read identical PU200 events from simulation or ColliderML Release layouts."""

import os
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

TABLES = {"truth/particles": "particles", "reco/tracker_hits": "tracker_hits", "reco/tracks": "tracks"}


def source_shard(root, folder, event_id):
    root = Path(root)
    first = event_id // 100 * 100
    candidates = list((root / folder).glob(f"*events{first}-{first + 99}.parquet"))
    release = root / f"ttbar_pu200_{TABLES[folder]}"
    candidates += list(release.glob(f"train-{event_id // 100:05d}-of-*.parquet"))
    candidates += list((release / "data").glob(f"train-{event_id // 100:05d}-of-*.parquet"))
    # scripts/download_data.py and the colliderml package: <root>/<config>/data/<config>/train-*.parquet
    candidates += list((release / "data" / release.name).glob(f"train-{event_id // 100:05d}-of-*.parquet"))
    if len(candidates) != 1:
        raise ValueError(
            f"Expected exactly one {folder} source shard for event {event_id} under {root}; found {candidates}."
        )
    return candidates[0]


def read_events(root, folder, event_ids):
    wanted = set(event_ids)
    if not wanted or len({event // 100 for event in wanted}) != 1:
        raise ValueError("Select a nonempty set of events from one 100-event shard.")
    path = source_shard(root, folder, min(wanted))
    found = set()
    for batch in pq.ParquetFile(path).iter_batches(batch_size=1):
        event_id = batch.column(batch.schema.get_field_index("event_id"))[0].as_py()
        if event_id in wanted:
            if event_id in found:
                raise ValueError(f"Duplicate source event {event_id} in {path}.")
            found.add(event_id)
            yield event_id, pa.Table.from_batches([batch]), path
    if found != wanted:
        raise ValueError(f"Missing selected events {sorted(wanted - found)} in {path}.")


def resolve_graph_path(path):
    path = Path(path)
    root = os.environ.get("COLLIDERML_GRAPH_ROOT")
    if root:
        if path.parent.name not in {"trainset", "valset", "testset"}:
            raise ValueError(f"Unknown graph split in {path}.")
        path = Path(root) / path.parent.name / path.name
    return path
