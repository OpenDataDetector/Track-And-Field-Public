"""Build the per-event module-map graphs of the paper from ColliderML Release 1 and a released module map.

The graphs that GraphMF, GraphMF-kNN, their edge-aware hit filter and the GNN read were made in two Acorn stages
(OpenDataDetector/acorn, tag `colliderml-paper-gnn`):

1. data reading (`ColliderMLReader`): one row per tracker hit with its particle, the hit and particle features, and the
   truth track edges between consecutive modules of each particle;
2. graph construction (`PyMMGGraphBuilder`): candidate edges from the module map with PyMMG on the GPU, applied to the
   hit positions of ColliderML (the strip centres for strip hits), with the 14 doublet and triplet cuts of the map;
   hits on modules outside the map are left out of the call; then the truth label of each edge.

This module is a port of both stages for the settings of the paper's graphs, without Acorn and torch-geometric. The
module map comes from the release (`models/manifest.json`, kind `module-map`); PyMMG is an external CUDA extension
(`docs/graph_building.md` gives the pinned build). The data-reading part runs without PyMMG (`--no-edges`).

    mltr-build-graphs --module-map modulemap.newcuts.selected996-clean \
        --events-file configs/events/ttbar_pu200_test.json --limit 8 --out work/graphs/pu200-test

writes `<out>/testset/event<id>.pyg.gz` (a dict of tensors, as Acorn's graphs with `variable_with_prefix`) and
`<out>/manifest.json`, which `mltr-infer --split test`, `mltr-prepare-shards` and `scripts/run_acorn_graphs.sh` read.
With `--raw` it also writes `<out>/raw/testset/`, the raw fixture of the same events for `mltr-evaluate --raw`.
"""

import argparse
import gzip
import hashlib
import io
import json
import os
import time
from itertools import product
from pathlib import Path

import numpy as np

# Features of the paper's graphs (Acorn data-reading configuration stored in each graph under `config`).
HIT_FEATURES = (
    "hit_id",
    "hit_x",
    "hit_y",
    "hit_z",
    "hit_true_x",
    "hit_true_y",
    "hit_true_z",
    "hit_r",
    "hit_phi",
    "hit_eta",
    "hit_detector",
    "hit_volume_id",
    "hit_layer_id",
    "hit_module_id",
)
ENDPOINT_FEATURES = tuple(f"hit_{end}_{axis}" for end in ("top", "bottom") for axis in ("x", "y", "z", "r", "phi"))
TRACK_FEATURES = (
    "track_particle_id",
    "track_particle_pt",
    "track_particle_eta",
    "track_particle_d0",
    "track_particle_z0",
    "track_particle_nhits",
    "track_particle_pdg_id",
    "track_particle_radius",
    "track_particle_primary",
)
MODULE_COLUMNS = ["hit_module_id"]
# Half length of the readout cell along the local v (strip) axis in mm, per ODD gen1 volume (Acorn colliderml_geometry).
STRIP_HALF_LENGTH_MM = {16: 0.0, 17: 0.0, 18: 0.0, 23: 0.25, 24: 0.25, 25: 0.25, 28: 78.0, 29: 54.0, 30: 78.0}
# Triplet cuts that the module map may carry beyond MMG's original ten; PyMMG must apply every one the map has.
NATIVE_TRIPLET_CUTS = ("circle_d0", "curvature", "delta_curvature", "z_residual")
# mltr-infer checks that the manifest and the tracker use the same vertex selection; the PU200 trackers were trained
# on events with up to 1000 collisions kept, which keeps every collision of a ColliderML PU200 event.
FULL_EVENT_TARGET_VERTICES = 1000


def module_id(volume, layer, surface):
    """ACTS-style geometry ID of a ColliderML hit: (volume << 48) | (layer << 32) | surface."""
    return (np.asarray(volume, np.int64) << 48) | (np.asarray(layer, np.int64) << 32) | np.asarray(surface, np.int64)


def explode(table):
    """One row per list entry of a one-event ColliderML table (pyarrow), as Acorn's `load_explode_parquet`."""
    import polars as pl

    frame = pl.from_arrow(table)
    lists = [name for name in frame.columns if name != "event_id" and frame[name].dtype == pl.List]
    return (frame.explode(lists) if lists else frame).to_pandas()


def strip_endpoint_table(detector_csv, half_lengths=STRIP_HALF_LENGTH_MM):
    """Per-module half vectors along the local v (strip) axis from an ODD gen1 detector CSV (ACTS CSV geometry writer:
    volume_id, layer_id, module_id, bounds_type, bound_param*, rot_xv, rot_yv, rot_zv). Port of Acorn's
    `build_strip_endpoint_table` without its geometry consistency checks."""
    import pandas as pd

    detector = pd.read_csv(detector_csv)
    sensitive = detector[detector["bounds_type"].isin([6, 7])]
    half = sensitive["volume_id"].map(half_lengths)
    if half.isna().any():
        raise ValueError(f"No strip half length for volumes {sorted(sensitive.volume_id[half.isna()].unique())}")
    vector = sensitive[["rot_xv", "rot_yv", "rot_zv"]].to_numpy(float) * half.to_numpy(float)[:, None]
    return pd.DataFrame(
        {
            "module_id": module_id(sensitive.volume_id, sensitive.layer_id, sensitive.module_id),
            "half_dx": vector[:, 0],
            "half_dy": vector[:, 1],
            "half_dz": vector[:, 2],
        }
    )


def hit_frame(hits, particles, endpoints=None):
    """Hits and particles of one event after Acorn's ColliderML reader selection; None for an empty event."""
    if hits is None or len(hits) == 0 or particles is None or len(particles) == 0:
        return None, None
    hits = hits.copy()
    hits["hit_id"] = np.arange(len(hits), dtype=np.int64)
    particles = particles[particles["particle_id"].isin(hits["particle_id"])].copy()
    if len(particles) == 0:
        return None, None
    # Hits whose particle is missing from the particle table are dropped, as in the reader.
    unmatched = ~hits["particle_id"].isin(particles["particle_id"]) & (hits["particle_id"] != 0)
    hits = hits[~unmatched].copy()
    for column in hits.select_dtypes(include=["uint8", "uint16", "uint32"]).columns:
        hits[column] = hits[column].astype("int32")
    hits["module_id"] = module_id(hits.volume_id.values, hits.layer_id.values, hits.surface_id.values)
    if endpoints is not None:
        rows = len(hits)
        hits = hits.merge(endpoints, on="module_id", how="left")
        if len(hits) != rows or hits["half_dx"].isna().any():
            raise ValueError("Hits on modules missing from the strip endpoint table.")
        for axis in ("x", "y", "z"):
            hits[f"top_{axis}"] = hits[axis] + hits[f"half_d{axis}"]
            hits[f"bottom_{axis}"] = hits[axis] - hits[f"half_d{axis}"]
        hits = hits.drop(columns=["half_dx", "half_dy", "half_dz"])
    particles["pt"] = np.sqrt(particles["px"] ** 2 + particles["py"] ** 2)
    particles["pt"] = np.where(particles["pt"] > 1e-4, particles["pt"], np.ones_like(particles["pt"]) * 1e-4)
    cos_theta = particles["pz"] / np.sqrt(particles["pt"] ** 2 + particles["pz"] ** 2)
    particles["eta"] = np.arctanh(np.clip(cos_theta, -1 + 1e-7, 1 - 1e-7))
    particles["d0"] = particles["perigee_d0"].fillna(0.0)
    particles["z0"] = particles["perigee_z0"].fillna(0.0)
    particles["radius"] = np.sqrt(particles["vx"] ** 2 + particles["vy"] ** 2)
    return hits, particles


def prefixed(frame, prefix):
    return frame.rename(
        columns={name: f"{prefix}_{name}" for name in frame.columns if not name.startswith(prefix + "_")}
    )


def merge_truth(hits, particles):
    """Acorn's `_merge_particles_to_hits`: particle features on every hit, noise hits with particle 0."""
    particles = prefixed(particles.rename(columns={"particle_id": "id"}), "particle")
    hits = prefixed(hits, "hit")
    hits["particle_nhits"] = hits.groupby("hit_particle_id")["hit_particle_id"].transform("count")
    names = {name.replace("track_", "") for name in TRACK_FEATURES} | {"particle_vx", "particle_vy", "particle_vz"}
    columns = sorted(names & set(particles.columns))
    hits = hits.merge(particles[columns], left_on="hit_particle_id", right_on="particle_id", how="left")
    hits["hit_particle_id"] = hits["hit_particle_id"].fillna(0).astype(int)
    hits["particle_id"] = hits["particle_id"].fillna(0).astype(int)
    hits.loc[hits.hit_particle_id == 0, "particle_nhits"] = -1
    return hits


def node_features(hits):
    """Acorn's `_add_handengineered_features` for the paper's features, then `_clean_noise_duplicates`.

    The columns keep the float32 of ColliderML: the paper's graphs have float32 positions, r, phi and eta (the
    conversion to 64 bits in later Acorn revisions was not in the reader that wrote them). numpy's float32 arctan2,
    log and tan can differ from the paper's values in the last bit (hit_phi, hit_eta, track_particle_eta). The
    MaskFormer trackers and their filters compute their inputs from hit_x, hit_y and hit_z, which are exact; the Acorn
    GNN takes cos and sin of hit_phi."""
    import pandas as pd

    hits["hit_r"] = np.sqrt(hits["hit_x"] ** 2 + hits["hit_y"] ** 2)
    hits["hit_phi"] = np.arctan2(hits["hit_y"], hits["hit_x"])
    theta = np.arctan2(hits["hit_r"], hits["hit_z"])
    hits["hit_eta"] = -1.0 * np.log(np.tan(theta / 2.0))
    for end in ("top", "bottom"):
        if f"hit_{end}_x" in hits.columns:
            hits[f"hit_{end}_r"] = np.sqrt(hits[f"hit_{end}_x"] ** 2 + hits[f"hit_{end}_y"] ** 2)
            hits[f"hit_{end}_phi"] = np.arctan2(hits[f"hit_{end}_y"], hits[f"hit_{end}_x"])
    noise = hits[hits.hit_particle_id == 0].drop_duplicates(subset="hit_id")
    signal = hits[hits.hit_particle_id != 0]
    hits = pd.concat([signal, noise[~noise.hit_id.isin(signal.hit_id)]], ignore_index=True)
    return hits.sort_values("hit_id").reset_index(drop=True)


def truth_tracks(hits, event_id):
    """Acorn's `_build_true_tracks`: edges between the hits of consecutive modules of each particle, ordered by the
    distance from the production vertex; duplicate hits and edges removed. Returns (track_edges [2, T] int64,
    track features, hits) or None."""
    import polars as pl

    hits = hits.assign(
        R=np.sqrt(
            (hits.hit_x - hits.particle_vx) ** 2
            + (hits.hit_y - hits.particle_vy) ** 2
            + (hits.hit_z - hits.particle_vz) ** 2
        )
    )
    signal = hits[hits.hit_particle_id != 0].sort_values("R").reset_index(drop=False)
    groups = (
        pl.from_pandas(
            signal[["index", "hit_particle_id"] + MODULE_COLUMNS].dropna(subset=["hit_particle_id"] + MODULE_COLUMNS)
        )
        .group_by(["hit_particle_id"] + MODULE_COLUMNS, maintain_order=True)
        .agg(pl.col("index"))
        .sort("hit_particle_id")
        .group_by("hit_particle_id", maintain_order=True)
        .agg(pl.col("index"))
    )
    pairs = [
        edge
        for row in groups["index"].to_list()
        for first, second in zip(row[:-1], row[1:], strict=False)
        for edge in product(first, second)
    ]
    if not pairs:
        return None
    index_edges = np.array(pairs).T
    track_edges = hits.hit_id.values[index_edges]
    if (hits[hits.hit_id.isin(track_edges.flatten())].hit_particle_id == 0).any():
        raise ValueError(f"Truth track edges on noise hits (event {event_id}).")
    features = {}
    for name in TRACK_FEATURES:
        column = name.removeprefix("track_")
        if column not in hits.columns:
            continue
        values = hits[column].values[index_edges]
        if values.dtype == object:
            # Noise hits (particle 0) leave NaN in boolean particle columns; truth edges hold signal hits only.
            values = np.array(values.tolist())
        if not (values[0] == values[1]).all():
            raise ValueError(f"Track feature {column} differs along a truth edge (event {event_id}).")
        features[name] = values[0]
    unique_ids = np.unique(hits.hit_id)
    mapping = np.zeros(unique_ids.max() + 1, dtype=int)
    mapping[unique_ids] = np.arange(len(unique_ids))
    hits = hits.drop_duplicates(subset="hit_id").sort_values("hit_id")
    track_edges = mapping[track_edges]
    unique_edges, first = np.unique(track_edges, axis=1, return_index=True)
    if track_edges.shape[1] - unique_edges.shape[1] >= 100:
        raise ValueError(f"Too many shared truth edges (event {event_id}).")
    return unique_edges, {name: value[first] for name, value in features.items()}, hits


def event_graph(hits, particles, event_id, endpoints=None):
    """The data-reading graph of one event (no candidate edges yet): a dict of tensors, or None."""
    import torch

    hits, particles = hit_frame(hits, particles, endpoints)
    if hits is None:
        return None
    hits = node_features(merge_truth(hits, particles))
    tracks = truth_tracks(hits, event_id)
    if tracks is None or hits.size == 0:
        return None
    track_edges, features, hits = tracks
    names = HIT_FEATURES + (ENDPOINT_FEATURES if endpoints is not None else ())
    graph = {name: torch.from_numpy(np.ascontiguousarray(hits[name].values)) for name in names}
    graph["track_edges"] = torch.from_numpy(track_edges)
    graph.update({name: torch.from_numpy(np.ascontiguousarray(value)) for name, value in features.items()})
    graph["event_id"] = str(event_id)
    graph["num_nodes"] = len(hits)
    return graph


def label_edges(edge_index, track_edges):
    """`edge_y` (candidate edge is a truth edge) and `track_to_edge_map` (index of each truth edge among the
    candidates, -1 if missing), as Acorn's `graph_intersection` for unique candidate and truth edges."""
    import torch

    edges, truth = edge_index.long(), track_edges.long()
    size = int(max(edges.max() if edges.numel() else 0, truth.max() if truth.numel() else 0)) + 1
    edge_key = (edges[0] * size + edges[1]).numpy()
    truth_key = (truth[0] * size + truth[1]).numpy()
    if len(np.unique(edge_key)) != len(edge_key):
        raise ValueError("Duplicate candidate edges.")
    order = np.argsort(edge_key, kind="stable")
    position = np.searchsorted(edge_key, truth_key, sorter=order)
    position = np.minimum(position, len(edge_key) - 1) if len(edge_key) else position
    found = (edge_key[order[position]] == truth_key) if len(edge_key) else np.zeros(len(truth_key), dtype=bool)
    truth_to_edge = np.where(found, order[position] if len(edge_key) else -1, -1).astype(np.int64)
    edge_y = np.zeros(len(edge_key), dtype=bool)
    edge_y[truth_to_edge[found]] = True
    return torch.from_numpy(edge_y), torch.from_numpy(truth_to_edge)


def map_files(prefix):
    prefix = str(prefix)
    return Path(prefix + ".doublets.root"), Path(prefix + ".triplets.root")


def map_cuts(triplets):
    """Native triplet cuts present in a module map (both `_min` and `_max` branches)."""
    import uproot

    with uproot.open(triplets) as source:
        branches = set(source["TreeModuleTriplet"].keys())
    present = []
    for name in NATIVE_TRIPLET_CUTS:
        found = [name + suffix in branches for suffix in ("_min", "_max")]
        if any(found) and not all(found):
            raise ValueError(f"Incomplete module-map bounds for {name}.")
        if all(found):
            present.append(name)
    return present


def covered_modules(triplets):
    """Module IDs that appear in the module map (any position of a triplet)."""
    import uproot

    with uproot.open(f"{triplets}:TreeModuleTriplet") as tree:
        columns = tree.arrays(["Module1", "Module2", "Module3"], library="np")
    return np.unique(np.concatenate([columns[name].astype(np.int64) for name in ("Module1", "Module2", "Module3")]))


def resolve_module_map(spec, out):
    """A module-map path prefix (`<prefix>.doublets.root`, `<prefix>.triplets.root`) or a released asset ID such as
    `modulemap.newcuts.selected996-clean` (its `.doublets` and `.triplets` records, fetched and verified by
    tracking_core.released_models)."""
    doublets, triplets = map_files(spec)
    if doublets.is_file() and triplets.is_file():
        return str(spec), None
    from tracking_core.released_models import Manifest

    manifest = Manifest()
    paths = [manifest.resolve(f"{spec}.{kind}", download=True) for kind in ("doublets", "triplets")]
    records = {kind: manifest.artifacts[f"{spec}.{kind}"] for kind in ("doublets", "triplets")}
    prefix = str(paths[0])[: -len(".doublets.root")]
    if map_files(prefix)[1] != paths[1]:
        # PyMMG takes one prefix: link both files side by side.
        folder = Path(out) / "module_map"
        folder.mkdir(parents=True, exist_ok=True)
        for path in paths:
            link = folder / path.name
            if not link.exists():
                link.symlink_to(path.resolve())
        prefix = str(folder / paths[0].name[: -len(".doublets.root")])
    return prefix, {
        "asset": spec,
        **{kind: {"filename": record["filename"], "sha256": record["sha256"]} for kind, record in records.items()},
    }


class ModuleMapEdges:
    """Candidate edges of the module map with PyMMG on one CUDA device, as Acorn's `PyMMGGraphBuilder`: hits on
    modules that are not in the map are left out of the call (PyMMG can fail on them, and they cannot form an edge),
    and the returned indices refer to all hits of the event."""

    def __init__(self, prefix, device=0, blocks=512):
        try:
            import pymmg
        except ImportError as error:
            raise SystemExit("PyMMG is not installed; docs/graph_building.md gives the pinned build.") from error
        doublets, triplets = map_files(prefix)
        missing = set(map_cuts(triplets)) - set(getattr(pymmg, "supported_triplet_cuts", ()))
        if missing:
            raise SystemExit(
                f"The installed PyMMG does not apply the module-map cuts {sorted(missing)}; build it "
                "against ModuleMapGraph with native triplet cuts (docs/graph_building.md)."
            )
        self.covered = covered_modules(triplets)
        self.builder = pymmg.GraphBuilder(str(prefix), device=device, nb_blocks=blocks)
        print("\x1b[0m", end="", flush=True)  # MMG leaves the terminal colour set

    def __call__(self, graph):
        import torch

        covered = torch.isin(graph["hit_module_id"], torch.from_numpy(self.covered))
        positions = torch.nonzero(covered, as_tuple=True)[0]
        edges = self.builder.build_edge_index(
            hit_id=graph["hit_id"][covered],
            hit_module_id=graph["hit_module_id"][covered],
            hit_x=graph["hit_x"][covered],
            hit_y=graph["hit_y"][covered],
            hit_z=graph["hit_z"][covered],
            nb_hits=int(covered.sum()),
        )
        return positions[edges]


def save_graph(graph, path):
    """gzip (level 1) of `torch.save(graph)`, written atomically, as Acorn's `save_pyg`."""
    import torch

    buffer = io.BytesIO()
    torch.save(graph, buffer)
    temporary = Path(str(path) + ".tmp")
    with gzip.open(temporary, "wb", compresslevel=1) as stream:
        stream.write(buffer.getvalue())
    os.replace(temporary, path)


def sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def select_events(args):
    events = list(args.events or [])
    if args.events_file:
        record = json.loads(Path(args.events_file).read_text())
        events += record["event_ids"] if isinstance(record, dict) else record
    if args.limit is not None:
        events = events[: args.limit]
    if not events or len(set(events)) != len(events):
        raise SystemExit("Select a nonempty list of distinct events (--events, --events-file, --limit).")
    return [int(event) for event in events]


def shard_groups(events):
    groups = {}
    for event in events:
        groups.setdefault(event // 100, []).append(event)
    return groups


def truth_oracle(hits, particles, event_id):
    """Truth assignment of one event's hits, as the raw fixtures of the paper (pileup_ladder): particles with pT >= 1
    GeV, |eta| <= 3 and at least 5 hits; the evaluation checks predictions against these hit IDs."""
    import polars as pl

    hit_particle = np.asarray(hits["particle_id"][0].as_py(), dtype=np.uint64).astype(np.int64)
    particle = {name: np.asarray(particles[name][0].as_py()) for name in ("particle_id", "px", "py", "pz")}
    particle_id = particle["particle_id"].astype(np.uint64).astype(np.int64)
    pt = np.hypot(particle["px"], particle["py"])
    eta = np.arcsinh(particle["pz"] / np.maximum(pt, 1e-12))
    ids, counts = np.unique(hit_particle, return_counts=True)
    selected = np.sort(particle_id[(pt >= 1) & (np.abs(eta) <= 3) & np.isin(particle_id, ids[counts >= 5])])
    keep = np.isin(hit_particle, selected) & (hit_particle != 0)
    labels = np.full(len(hit_particle), -1, dtype=np.int64)
    labels[keep] = np.searchsorted(selected, hit_particle[keep])
    return pl.DataFrame(
        {
            "event_id": np.full(len(hit_particle), event_id, dtype=np.uint64),
            "hit_id": np.arange(len(hit_particle), dtype=np.uint64),
            "predicted_track_id": labels,
            "score": np.where(keep, 1.0, np.nan).astype(np.float32),
        }
    )


class RawFixture:
    """`<out>/raw/<split>/`: the source rows of the built events (hits/, particles/), their truth oracle and
    `event_mapping.json`, the layout `mltr-evaluate --raw` reads."""

    def __init__(self, directory):
        self.directory = directory
        self.writers, self.oracle, self.events = {}, [], []

    def add(self, event_id, hits, particles):
        import pyarrow.parquet as pq

        for kind, table in (("hits", hits), ("particles", particles)):
            if kind not in self.writers:
                (self.directory / kind).mkdir(parents=True, exist_ok=True)
                self.writers[kind] = pq.ParquetWriter(
                    self.directory / kind / "events.parquet", table.schema, compression="zstd"
                )
            self.writers[kind].write_table(table)
        self.oracle.append(truth_oracle(hits, particles, event_id))
        self.events.append(event_id)

    def close(self, run_id):
        from datetime import UTC, datetime

        import polars as pl
        from tracking_core.schema import RunMeta, write_predictions

        for writer in self.writers.values():
            writer.close()
        (self.directory / "event_mapping.json").write_text(json.dumps(dict(enumerate(self.events)), indent=2) + "\n")
        write_predictions(
            pl.concat(self.oracle),
            self.directory / "oracle",
            RunMeta(
                run_id=run_id,
                implementation="diagnostic:truth_oracle",
                config={"events": len(self.events)},
                wrote_at=datetime.now(UTC).isoformat(),
            ),
        )
        return self.directory


def build(args):
    import torch

    from .source import read_events

    torch.set_num_threads(args.threads)
    events = select_events(args)
    out = args.out
    folder = out / args.split
    folder.mkdir(parents=True, exist_ok=True)
    raw = None
    if args.raw:
        if (out / "raw" / args.split).exists() and not args.overwrite:
            raise SystemExit(f"{out / 'raw' / args.split} exists; give --overwrite to write it again.")
        raw = RawFixture(out / "raw" / args.split)
    endpoints = strip_endpoint_table(args.detector_csv) if args.detector_csv else None
    edges = map_record = None
    if not args.no_edges:
        prefix, map_record = resolve_module_map(args.module_map, out)
        edges = ModuleMapEdges(prefix, device=args.device)
        map_record = map_record or {"prefix": prefix}
        map_record.update(cuts=map_cuts(map_files(prefix)[1]))
    config = {
        "builder": "ml_tracking mltr-build-graphs",
        "source_root": str(args.source),
        "module_map": map_record,
        "strip_endpoints": bool(args.detector_csv),
        "hit_features": list(HIT_FEATURES),
        "track_features": list(TRACK_FEATURES),
    }
    entries, done = [], 0
    for shard_events in shard_groups(events).values():
        pending = [event for event in shard_events if args.overwrite or not (folder / f"event{event}.pyg.gz").exists()]
        tables = {}
        if pending or raw is not None:
            for folder_name, key in (("truth/particles", "particles"), ("reco/tracker_hits", "hits")):
                for event_id, table, _ in read_events(args.source, folder_name, set(shard_events if raw else pending)):
                    tables.setdefault(event_id, {})[key] = table
        for event in shard_events:
            path = folder / f"event{event}.pyg.gz"
            if event in pending and event in tables:
                tick = time.perf_counter()
                graph = event_graph(
                    explode(tables[event]["hits"]), explode(tables[event]["particles"]), event, endpoints
                )
                if graph is None:
                    print(json.dumps({"event_id": event, "skipped": "no truth tracks"}), flush=True)
                    continue
                read_seconds = time.perf_counter() - tick
                tick = time.perf_counter()
                if edges is not None:
                    graph["edge_index"] = edges(graph)
                    graph["edge_y"], graph["track_to_edge_map"] = label_edges(graph["edge_index"], graph["track_edges"])
                graph["config"] = [config]
                save_graph(graph, path)
                print(
                    json.dumps(
                        {
                            "event_id": event,
                            "hits": graph["num_nodes"],
                            "edges": int(graph["edge_index"].shape[1]) if "edge_index" in graph else None,
                            "read_seconds": round(read_seconds, 2),
                            "edge_seconds": round(time.perf_counter() - tick, 2),
                        }
                    ),
                    flush=True,
                )
            if path.exists():
                entries.append(
                    {
                        "event_id": event,
                        "path": str(path.resolve()),
                        "source_split": args.split,
                        "graph_sha256": sha256(path),
                    }
                )
                done += 1
                if raw is not None:
                    if event not in tables:
                        raise SystemExit(f"Event {event} has a graph but no source rows under {args.source}.")
                    raw.add(event, tables[event]["hits"], tables[event]["particles"])
    manifest = {
        "scope": "complete_events",
        "target_vertices": FULL_EVENT_TARGET_VERTICES,
        "pileup_level": "PU200",
        "detector": "full",
        "builder": config,
        "splits": {args.split.removesuffix("set"): entries},
    }
    if raw is not None:
        manifest["raw_validation"] = str(raw.close(f"{args.split}-truth-oracle").resolve())
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({"events": done, "requested": len(events), "manifest": str(out / "manifest.json")}), flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--module-map",
        default="modulemap.newcuts.selected996-clean",
        help="released module-map asset ID or a path prefix of <prefix>.{doublets,triplets}.root",
    )
    parser.add_argument(
        "--source",
        type=Path,
        default=Path(os.environ.get("COLLIDERML_SOURCE_ROOT", ".")),
        help="ColliderML Release 1 root with ttbar_pu200_{tracker_hits,particles} (default $COLLIDERML_SOURCE_ROOT)",
    )
    parser.add_argument("--events", type=int, nargs="*")
    parser.add_argument("--events-file", type=Path, help="JSON list, or object with `event_ids`")
    parser.add_argument("--limit", type=int, help="first N events of the selection")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--split", default="testset", choices=["trainset", "valset", "testset"])
    parser.add_argument(
        "--detector-csv",
        type=Path,
        help="ODD gen1 detector CSV: adds the strip end points hit_{top,bottom}_* (not read by the released models)",
    )
    parser.add_argument("--no-edges", action="store_true", help="data reading only (no PyMMG)")
    parser.add_argument(
        "--raw",
        action="store_true",
        help="also write <out>/raw/<split>/, the raw fixture of these events for mltr-evaluate --raw",
    )
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--overwrite", action="store_true")
    build(parser.parse_args(argv))


if __name__ == "__main__":
    main()
