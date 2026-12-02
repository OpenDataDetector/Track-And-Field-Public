"""Time build_candidates after scoring and GPU upload. Validate membership outside the timer."""

import hashlib

import numpy as np
import torch
from torch_geometric.data import Data
from tracking_core.benchmarking import benchmark_latency


class Candidates(torch.nn.Module):
    def __init__(self, builder):
        super().__init__()
        self.builder = builder

    def forward(self, graph):
        return self.builder.build_candidates(graph)


def membership(output):
    """Canonical per-hit membership for labels, or unordered groups of hit IDs."""
    if isinstance(output, torch.Tensor):
        values = output.detach().cpu().numpy()
        assigned = values >= 0
        _, inverse = np.unique(values[assigned], return_inverse=True)
        minimum = np.full(len(values), len(values))
        np.minimum.at(minimum, inverse, np.flatnonzero(assigned))
        result = np.full(len(values), -1)
        result[assigned] = minimum[inverse]
        return hashlib.sha256(result.tobytes()).hexdigest()
    groups = []
    for group in output.values():
        if hasattr(group, "grouped_hit_ids"):
            hits = group.grouped_hit_ids.detach().cpu()
            group = hits.split(group.counts.cpu().tolist())
        for track in group:
            groups.append(tuple(sorted(map(int, track.tolist() if torch.is_tensor(track) else track))))
    return sorted(groups)


def measure(graphs, scores, name, **timing):
    from acorn.cuda_ext import connected_components_available
    from acorn.stages.track_building import CCandJunctionRemoval, ConnectedComponents, FastWalkthrough

    reference, inputs = {}, []
    if not connected_components_available():
        raise RuntimeError("Acorn native connected-components extension is required")
    cls = {"cc": ConnectedComponents, "ccjr": CCandJunctionRemoval, "fastwalk": FastWalkthrough}[name]
    cfg = dict(
        score_cut=0.8,
        junction_cut=0.8,
        min_chain_length=7,
        score_cut_cc=0.03,
        score_cut_walk={"min": 0.2, "add": 0.6},
        walk_mode=2,
        reuse_hits=False,
        lookback=True,
    )
    model = Candidates(cls(dict(cfg, use_gpu=True, cc_backend="custom_cuda")))
    baseline = cls(dict(cfg, use_gpu=False, cc_backend="scipy"))
    provenance = dict(
        backend="custom_cuda",
        cuts=cfg,
        scores_receipt=hashlib.sha256((scores / "receipt.json").read_bytes()).hexdigest(),
    )
    for eid, graph in graphs:
        g = Data(
            **{k: graph[k] for k in ("hit_id", "hit_r", "hit_z", "hit_x", "edge_index")},
            edge_scores=torch.load(scores / f"scores-{eid}.pt", map_location="cpu", weights_only=True),
            num_nodes=len(graph["hit_id"]),
        )
        reference[eid] = membership(baseline.build_candidates(g))
        inputs.append(g)

    def validate(eid, output):
        if eid in reference and membership(output) != reference.pop(eid):
            raise ValueError(f"{name}: reference mismatch on event {eid}")

    result = benchmark_latency(model, inputs, validate_output=validate, **timing)
    if reference:
        raise ValueError(f"{name}: reference validation did not cover the cohort")
    result["scope"] = (
        "Scored GPU graph to track groups, including residual graph transfer and CPU walk"
        if name == "fastwalk"
        else "Scored GPU graph to per-hit labels on GPU"
    )
    result["provenance"] = provenance
    return result
