"""Adapt persisted Acorn ColliderML graphs to the existing ColliderML model contract."""

import gzip
import io
import json
from collections import OrderedDict
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

FEATURES = ("x", "y", "z", "r", "eta", "phi", "u", "v", "s")


def load_graph(path):
    """One persisted event graph (gzip-compressed torch file of the graph cache) as a dict of tensors."""
    # torch's zip reader seeks repeatedly. Inflate gzip once rather than on each seek.
    with gzip.open(path, "rb") as stream:
        payload = stream.read()
    graph = torch.load(io.BytesIO(payload), map_location="cpu", weights_only=False)
    return graph.to_dict() if hasattr(graph, "to_dict") else graph


def remap_edges(edges, retained, original_size):
    """Edges (2, E) renumbered to the positions of `retained` hits; edges touching a dropped hit are removed."""
    inverse = torch.full((original_size,), -1, dtype=torch.long)
    inverse[retained] = torch.arange(len(retained))
    mapped = inverse[edges.long()]
    return mapped[:, (mapped >= 0).all(dim=0)]


def adapt_graph(
    graph, num_queries=2100, max_hits=None, keep_ids=None, build_masks=True, truth_scope="standard", sparse_masks=False
):
    """Standard scope matches the shared evaluator; legacy Acorn weights are explicit."""
    n = len(graph["hit_id"])
    hit_ids = graph["hit_id"].long()
    if len(torch.unique(hit_ids)) != n:
        raise ValueError("Duplicate original hit IDs.")
    truth_edges = graph["track_edges"].long()
    edges = graph["edge_index"].long()
    if edges.numel() and (int(edges.min()) < 0 or int(edges.max()) >= n):
        raise ValueError("Candidate edge index outside node range.")
    if truth_edges.shape[1] != len(graph["track_particle_id"]):
        raise ValueError("Truth attributes must align with truth edges.")
    if truth_edges.numel() and (int(truth_edges.min()) < 0 or int(truth_edges.max()) >= n):
        raise ValueError("Truth edge index outside node range.")
    chosen = (graph["track_particle_pt"] >= 1.0) & (graph["track_particle_eta"].abs() <= 3.0)
    if truth_scope == "standard":
        chosen &= graph["track_particle_nhits"] >= 5
    elif truth_scope == "acorn_training":
        chosen &= (
            (graph["track_particle_nhits"] >= 3)
            & graph["track_particle_primary"].bool()
            & (graph["track_particle_pdg_id"].abs() != 11)
            & (graph["track_particle_radius"] >= 0)
            & (graph["track_particle_radius"] <= 260)
        )
    else:
        raise ValueError(f"Unknown truth scope: {truth_scope}")
    particle = graph["track_particle_id"][chosen].long().numpy()
    selected_edges = truth_edges[:, chosen].numpy()
    pairs = np.unique(np.column_stack([selected_edges.reshape(-1), np.tile(particle, 2)]), axis=0)
    all_selected_particles = np.unique(pairs[:, 1]) if len(pairs) else np.empty(0, dtype=np.int64)

    retained = torch.arange(n) if keep_ids is None else torch.as_tensor(keep_ids, dtype=torch.long)
    if len(torch.unique(retained)) != len(retained) or (len(retained) and (retained.min() < 0 or retained.max() >= n)):
        raise ValueError("Retained node indices must be unique and in range.")
    if max_hits is not None:
        # Geometry-only crop for correctness/scaling diagnostics, never a physics result.
        retained = retained[torch.argsort(graph["hit_phi"][retained], stable=True)[:max_hits]]
    inverse = np.full(n, -1, dtype=np.int64)
    inverse[retained.numpy()] = np.arange(len(retained))
    if len(pairs):
        pairs = pairs[inverse[pairs[:, 0]] >= 0]
        pairs[:, 0] = inverse[pairs[:, 0]]
    ids, counts = (
        np.unique(pairs[:, 1], return_counts=True)
        if len(pairs)
        else (np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64))
    )
    ids = ids[counts >= 3]
    pairs = pairs[np.isin(pairs[:, 1], ids)]
    if build_masks and len(ids) > num_queries:
        raise ValueError(f"{len(ids)} targets exceed {num_queries} queries; refusing silent truncation.")

    # Match the official TrackML loader's numerical coordinate scale (mm * 0.01).
    x, y, z = (graph[f"hit_{field}"][retained].float() * 0.01 for field in ("x", "y", "z"))
    r2 = x.square() + y.square()
    r = r2.sqrt()
    features = {
        "x": x,
        "y": y,
        "z": z,
        "r": r,
        "s": (r2 + z.square()).sqrt(),
        "phi": torch.atan2(y, x),
        "eta": torch.asinh(z / r.clamp_min(1e-8)),
        "u": x / r2.clamp_min(1e-8),
        "v": y / r2.clamp_min(1e-8),
    }
    inputs = {f"sihit_{key}": value.unsqueeze(0) for key, value in features.items()}
    inputs["sihit_valid"] = torch.ones((1, len(retained)), dtype=torch.bool)
    inputs["sihit_original_hit_id"] = hit_ids[retained].unsqueeze(0)
    inputs["raw_hit_ids"] = hit_ids.unsqueeze(0)
    inputs["graph_edge_index"] = remap_edges(edges, retained, n)
    targets = {
        "event_id": torch.tensor([int(graph["event_id"])]),
        "sihit_valid": inputs["sihit_valid"],
        "sihit_on_valid_particle": torch.zeros((1, len(retained)), dtype=torch.bool),
        "raw_selected_particles": torch.tensor([len(all_selected_particles)]),
        "num_selected_particles": torch.tensor([len(ids)]),
    }
    if len(pairs):
        targets["sihit_on_valid_particle"][0, torch.from_numpy(pairs[:, 0])] = True
    if build_masks:
        if sparse_masks:
            row = np.searchsorted(ids, pairs[:, 1])
            order = np.lexsort((pairs[:, 0], row))
            counts = np.bincount(row, minlength=num_queries)
            targets["particle_sihit_indptr"] = torch.from_numpy(np.r_[0, counts.cumsum()])
            targets["particle_sihit_indices"] = torch.from_numpy(pairs[order, 0])
            targets["particle_sihit_shape"] = torch.tensor([1, num_queries, len(retained)])
        else:
            masks = torch.zeros((1, num_queries, len(retained)), dtype=torch.bool)
            if len(pairs):
                masks[0, torch.from_numpy(np.searchsorted(ids, pairs[:, 1])), torch.from_numpy(pairs[:, 0])] = True
            targets["particle_sihit_valid"] = masks
        targets["particle_valid"] = (torch.arange(num_queries) < len(ids)).unsqueeze(0)
        padded_ids = torch.full((1, num_queries), -1, dtype=torch.long)
        padded_ids[0, : len(ids)] = torch.from_numpy(ids)
        targets["particle_id"] = padded_ids
    return inputs, targets


class AcornGraphDataset(Dataset):
    """Events of one split of a graph-cache manifest as (inputs, targets) of adapt_graph.

    Args:
        manifest: cache manifest JSON with `splits[split]` entries holding each event's graph `path`.
        filter_dir: hit-filter selections, `event<id>.npy` arrays of kept hit IDs (none: every hit).
        cache_events: number of adapted events kept in memory (0: none).
        The other arguments are passed to adapt_graph.
    """

    def __init__(
        self,
        manifest,
        split,
        num_queries=2100,
        max_hits=None,
        cache_events=2,
        build_masks=True,
        filter_dir=None,
        truth_scope="standard",
        sparse_masks=False,
    ):
        manifest = json.loads(Path(manifest).read_text())
        self.paths = [Path(entry["path"]) for entry in manifest["splits"][split]]
        self.options = dict(
            num_queries=num_queries,
            max_hits=max_hits,
            build_masks=build_masks,
            truth_scope=truth_scope,
            sparse_masks=sparse_masks,
        )
        self.cache_events = cache_events
        self.cache = OrderedDict()
        self.filter_dir = Path(filter_dir) if filter_dir else None

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        if index not in self.cache:
            graph = load_graph(self.paths[index])
            keep = None
            if self.filter_dir:
                keep = np.load(self.filter_dir / f'event{int(graph["event_id"])}.npy')
            item = adapt_graph(graph, keep_ids=keep, **self.options)
            if not self.cache_events:
                return item
            self.cache[index] = item
            while len(self.cache) > self.cache_events:
                self.cache.popitem(last=False)
        self.cache.move_to_end(index)
        return self.cache[index]


def single_event_collate(items):
    """DataLoader collate for batch size one: the single (inputs, targets) item unchanged."""
    if len(items) != 1:
        raise ValueError("The initial graph adapter supports batch size one.")
    return items[0]


def materialize_masks(targets):
    """Expand compact cache truth only at the model boundary, on its device."""
    if "particle_sihit_indptr" not in targets:
        return targets
    targets = dict(targets)
    indptr = targets.pop("particle_sihit_indptr")
    indices = targets.pop("particle_sihit_indices")
    shape = tuple(targets.pop("particle_sihit_shape").tolist())
    if len(shape) != 3 or shape[0] != 1 or len(indptr) != shape[1] + 1:
        raise ValueError("Compact truth cache requires one event and consistent row pointers.")
    rows = torch.repeat_interleave(
        torch.arange(shape[1], device=indices.device), indptr.diff(), output_size=len(indices)
    )
    masks = torch.zeros(shape, dtype=torch.bool, device=indices.device)
    masks[0, rows, indices] = True
    targets["particle_sihit_valid"] = masks
    return targets
