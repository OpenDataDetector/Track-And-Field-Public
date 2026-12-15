"""Download the ColliderML Release 1 shards that hold selected events, for selected object tables only.

ColliderML Release 1 (huggingface.co/datasets/CERN/ColliderML-Release-1) stores each `<channel>_<pileup>_<object>`
table as 1000 parquet shards, `data/<config>/train-NNNNN-of-01000.parquet`; shard k holds events 100k to 100k+99 in
one row group, so one shard (100 events) is the smallest download. `colliderml.load(config, max_events=N)` downloads
every shard of every object table before it applies N: for ttbar_pu200 that is about 0.7 TB of tracker hits, 0.8 TB
of particles and the calorimeter tables. This script lists the shards that hold the requested events, prints their
size from the Hugging Face file listing, and downloads only those, into the layout `colliderml` reads:
`$COLLIDERML_DATA_DIR/CERN__ColliderML-Release-1/<config>/data/<config>/train-NNNNN-of-01000.parquet`.

    # the 8 PU200 test events of the end-to-end check (3 shards per table)
    python scripts/download_data.py --config-ids ttbar_pu200 --events 10237 10296 10309 10332 10344 10414 10476 10489
    # the first 20 of the 10,000 PU200 test events of the paper; --dry-run prints the plan only
    python scripts/download_data.py --config-ids ttbar_pu200 --events-file configs/events/ttbar_pu200_test.json \
        --limit 20 --dry-run
    # the first 1000 events (shards 0 to 9) of the PU0 tables
    python scripts/download_data.py --config-ids ttbar_pu0 --max-events 1000

A download above 50 GB needs a larger `--max-gb` (the 10,000 PU200 test events need about 1500 GB). `--trim`
rewrites each downloaded shard with the requested events only; a later request for other events of a trimmed shard
downloads that shard again.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

DATASET = "CERN/ColliderML-Release-1"
EVENTS_PER_SHARD = 100
DEFAULT_OBJECTS = ("tracker_hits", "particles", "tracks")
DEFAULT_MAX_GB = 50.0


def config_dir(data_dir, config):
    return Path(data_dir) / DATASET.replace("/", "__") / config


def shard_name(config, shard, total=1000):
    return f"data/{config}/train-{shard:05d}-of-{total:05d}.parquet"


def select(args):
    """(sorted distinct event IDs or None, shard numbers). With --max-events: whole shards from event 0."""
    events = list(args.events or [])
    if args.events_file:
        record = json.loads(Path(args.events_file).read_text())
        events += record["event_ids"] if isinstance(record, dict) else record
    if args.limit is not None:
        events = events[: args.limit]
    if args.max_events is not None:
        if events:
            raise SystemExit("Give either --max-events or an event selection, not both.")
        return None, list(range(-(-args.max_events // EVENTS_PER_SHARD)))
    if not events:
        raise SystemExit("Select events: --events, --events-file [--limit] or --max-events.")
    events = sorted({int(event) for event in events})
    return events, sorted({event // EVENTS_PER_SHARD for event in events})


def remote_sizes(config, revision):
    """{shard file: size in bytes} of one table, from the Hugging Face listing (no download)."""
    from huggingface_hub import HfApi

    entries = HfApi().list_repo_tree(DATASET, path_in_repo=f"data/{config}", repo_type="dataset", revision=revision)
    return {entry.path: entry.size for entry in entries if entry.path.endswith(".parquet")}


def plan(args, sizes_of=None):
    events, shards = select(args)
    sizes_of = sizes_of or remote_sizes
    rows = []
    for channel in args.config_ids:
        for obj in args.objects:
            config = f"{channel}_{obj}"
            sizes = sizes_of(config, args.revision)
            if not sizes:
                raise SystemExit(f"No table {config} in {DATASET}.")
            files = [shard_name(config, shard, len(sizes)) for shard in shards]
            missing = [name for name in files if name not in sizes]
            if missing:
                raise SystemExit(f"{config}: no shard {missing[0]} in {DATASET} ({len(sizes)} shards).")
            rows.append(
                {
                    "config": config,
                    "files": files,
                    "bytes": sum(sizes[name] for name in files),
                    "per_event": sum(sizes.values()) / (len(sizes) * EVENTS_PER_SHARD),
                    "table_bytes": sum(sizes.values()),
                }
            )
    return events, shards, rows


def print_plan(events, shards, rows, out=sys.stdout):
    gb = 1e9
    count = len(events) if events is not None else len(shards) * EVENTS_PER_SHARD
    print(
        f"{count} events in {len(shards)} shards of {EVENTS_PER_SHARD} events (one shard is the smallest download)",
        file=out,
    )
    print(f"{'table':34s} {'MB/event':>9s} {'shards':>7s} {'download GB':>12s} {'whole table GB':>15s}", file=out)
    for row in rows:
        print(
            f"{row['config']:34s} {row['per_event'] / 1e6:9.1f} {len(row['files']):7d} {row['bytes'] / gb:12.2f} "
            f"{row['table_bytes'] / gb:15.1f}",
            file=out,
        )
    total = sum(row["bytes"] for row in rows)
    kept = sum(row["per_event"] for row in rows) * count
    print(
        f"total download {total / gb:.2f} GB ({sum(row['per_event'] for row in rows) / 1e6:.1f} MB per event in "
        f"these tables); with --trim about {kept / gb:.2f} GB stay on disk",
        file=out,
    )
    return total


def trim(path, events):
    """Keep only `events` in a downloaded shard; the kept event IDs go to `<shard>.events.json`."""
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    table = pq.read_table(path)
    kept = table.filter(pc.is_in(table["event_id"], value_set=pa.array(events, table["event_id"].type)))
    temporary = path.with_suffix(".trim.tmp")
    pq.write_table(kept, temporary, compression="zstd")
    os.replace(temporary, path)
    Path(str(path) + ".events.json").write_text(json.dumps(sorted(kept["event_id"].to_pylist())) + "\n")


def available(path, events):
    """A local shard that holds the requested events (whole, or trimmed to a superset of them)."""
    if not path.is_file():
        return False
    sidecar = Path(str(path) + ".events.json")
    if not sidecar.is_file():
        return True
    return events is not None and set(events) <= set(json.loads(sidecar.read_text()))


def download(args, events, rows):
    from huggingface_hub import HfApi, hf_hub_download

    revision = args.revision or HfApi().dataset_info(DATASET).sha
    started, fetched = time.monotonic(), 0
    for row in rows:
        target = config_dir(args.data_dir, row["config"])
        target.mkdir(parents=True, exist_ok=True)
        for name in row["files"]:
            local = target / name
            if available(local, events):
                continue
            local.unlink(missing_ok=True)
            Path(str(local) + ".events.json").unlink(missing_ok=True)
            tick = time.monotonic()
            hf_hub_download(DATASET, name, repo_type="dataset", revision=revision, local_dir=str(target))
            seconds, size = time.monotonic() - tick, local.stat().st_size
            fetched += size
            print(
                f"{name}  {size / 1e9:.2f} GB  {seconds:.0f} s  {size / 1e6 / max(seconds, 1e-3):.0f} MB/s", flush=True
            )
            if args.trim and events is not None:
                shard = int(Path(name).stem.split("-")[1])
                trim(local, [event for event in events if event // EVENTS_PER_SHARD == shard])
        metadata = {
            "dataset_id": DATASET,
            "config": row["config"],
            "split": "train",
            "revision": revision,
            "shards": sorted(str(path.relative_to(target)) for path in (target / "data").rglob("*.parquet")),
            "timestamp_unix": int(time.time()),
        }
        (target / "metadata.json").write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n")
    seconds = time.monotonic() - started
    print(f"downloaded {fetched / 1e9:.2f} GB in {seconds:.0f} s (revision {revision})")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--config-ids",
        nargs="+",
        default=["ttbar_pu200"],
        help="<channel>_<pileup> datasets, e.g. ttbar_pu200 ttbar_pu0",
    )
    parser.add_argument(
        "--objects",
        nargs="+",
        default=list(DEFAULT_OBJECTS),
        help="object tables; the default is what the pipelines and the evaluation read (calo_hits is not needed)",
    )
    parser.add_argument("--events", type=int, nargs="*", help="event IDs")
    parser.add_argument("--events-file", type=Path, help="JSON list of event IDs, or an object with `event_ids`")
    parser.add_argument("--limit", type=int, help="the first N events of --events and --events-file")
    parser.add_argument("--max-events", type=int, help="the first N events (whole shards from event 0)")
    parser.add_argument(
        "--data-dir", type=Path, default=Path(os.environ.get("COLLIDERML_DATA_DIR", "local_data/colliderml"))
    )
    parser.add_argument("--revision", help="dataset revision (default: the current one, recorded in metadata.json)")
    parser.add_argument("--trim", action="store_true", help="keep only the requested events in each shard")
    parser.add_argument("--dry-run", action="store_true", help="print the plan and the sizes; download nothing")
    parser.add_argument(
        "--max-gb",
        type=float,
        default=DEFAULT_MAX_GB,
        help=f"refuse a download larger than this many GB (default {DEFAULT_MAX_GB:g}); the 10,000 "
        "PU200 test events need about 1500 GB",
    )
    args = parser.parse_args(argv)
    events, shards, rows = plan(args)
    total = print_plan(events, shards, rows)
    if args.dry_run:
        return 0
    if total > args.max_gb * 1e9:
        print(
            f"refusing to download {total / 1e9:.1f} GB (above --max-gb {args.max_gb:g}); check the free space and "
            f"rerun with --max-gb {int(total / 1e9) + 1}",
            file=sys.stderr,
        )
        return 2
    download(args, events, rows)
    return 0


if __name__ == "__main__":
    sys.exit(main())
