"""Prepare bounded CPU fixtures before reserving GPU time."""

import argparse
import hashlib
import json
from pathlib import Path

import torch
from ml_tracking.experiments.colliderml.graph_data import AcornGraphDataset


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--queries", type=int, default=128)
    parser.add_argument("--max-hits", type=int)
    parser.add_argument("--train-events", type=int, default=8)
    parser.add_argument("--validation-events", type=int, default=4)
    parser.add_argument("--filter-only", action="store_true")
    parser.add_argument("--filter-dir")
    parser.add_argument("--truth-scope", choices=["standard", "acorn_training"], default="standard")
    parser.add_argument("--sparse-masks", action="store_true")
    parser.add_argument(
        "--part", help="SPLIT:START:STOP; build only these source indices into parts/ (CPU nodes, in parallel)."
    )
    parser.add_argument("--merge", action="store_true", help="Combine parts/ into cache.json after checking coverage.")
    args = parser.parse_args()
    if (args.out / "cache.json").exists():
        raise SystemExit("Cache is immutable; choose a new output directory.")
    args.out.mkdir(parents=True, exist_ok=True)
    config = {
        key: str(value) if isinstance(value, Path) else value
        for key, value in vars(args).items()
        if key not in ("part", "merge")
    }
    manifest = json.loads(args.manifest.read_text())
    config.update(
        target_vertices=manifest.get("target_vertices"), event_scope=manifest.get("scope", "full_pileup_source_events")
    )
    index = {
        "config": config,
        "manifest_sha256": hashlib.sha256(args.manifest.read_bytes()).hexdigest(),
        "scope": "diagnostic_crop" if args.max_hits else "complete_events",
        "splits": {},
    }
    counts = {"train": args.train_events, "validation": args.validation_events}
    if args.merge:
        for split, count in counts.items():
            records = []
            for path in sorted((args.out / "parts").glob(f"{split}-*.json")):
                part = json.loads(path.read_text())
                if part["config"] != config:
                    raise ValueError(f"{path} was built with a different configuration.")
                records += part["records"]
            records.sort(key=lambda row: row["index"])
            if [row["index"] for row in records] != list(range(count)):
                raise ValueError(f"{split}: parts cover {len(records)} of {count} events, or overlap.")
            index["splits"][split] = [{k: v for k, v in row.items() if k != "index"} for row in records]
        (args.out / "cache.json").write_text(json.dumps(index, indent=2) + "\n")
        print(f"Prepared {args.out / 'cache.json'} from parts", flush=True)
        return
    selected = None
    if args.part:
        split, start, stop = args.part.split(":")
        selected = (split, int(start), int(stop))
    for split, count in counts.items():
        if selected is not None and split != selected[0]:
            continue
        dataset = AcornGraphDataset(
            args.manifest,
            split,
            num_queries=args.queries,
            max_hits=args.max_hits,
            build_masks=not args.filter_only,
            cache_events=0,
            filter_dir=args.filter_dir,
            truth_scope=args.truth_scope,
            sparse_masks=args.sparse_masks,
        )
        index["splits"][split] = []
        indices = range(min(count, len(dataset)))
        if selected is not None:
            indices = range(selected[1], min(selected[2], len(indices)))
        for i in indices:
            inputs, targets = dataset[i]
            path = args.out / f"{split}-{i:04d}.pt"
            torch.save((inputs, targets), path)
            record = {
                "path": str(path),
                "event_id": int(targets["event_id"].item()),
                "hits": int(inputs["sihit_valid"].sum()),
                "raw_hits": inputs["raw_hit_ids"].shape[-1],
                "edges": inputs["graph_edge_index"].shape[-1],
                "targets": int(targets["num_selected_particles"].item()),
                "raw_targets": int(targets["raw_selected_particles"].item()),
            }
            index["splits"][split].append({**record, "index": i} if selected is not None else record)
            print(json.dumps(record), flush=True)
    if selected is not None:
        (args.out / "parts").mkdir(exist_ok=True)
        part = args.out / "parts" / f"{selected[0]}-{selected[1]:05d}-{selected[2]:05d}.json"
        part.write_text(json.dumps({"config": config, "records": index["splits"][selected[0]]}) + "\n")
        return
    (args.out / "cache.json").write_text(json.dumps(index, indent=2) + "\n")
    print(f"Prepared {args.out / 'cache.json'}", flush=True)


if __name__ == "__main__":
    main()
