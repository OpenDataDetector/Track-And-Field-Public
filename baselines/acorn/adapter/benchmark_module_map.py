"""Time the deployed host-input, host-output PyMMG graph builder."""

from importlib.metadata import version

import numpy as np
import torch
from tracking_core.benchmarking import benchmark_latency


class ModuleMap(torch.nn.Module):
    def __init__(self, prefix):
        super().__init__()
        from pymmg import GraphBuilder

        self.builder = GraphBuilder(str(prefix))

    def forward(self, hits):
        return self.builder.build_edge_index(**hits)


def measure(graphs, map_prefix, **timing):
    import pymmg
    import uproot

    with uproot.open(map_prefix.with_suffix(".triplets.root")) as f:
        tree = f["TreeModuleTriplet"]
        modules = np.unique(np.concatenate([tree[f"Module{i}"].array(library="np") for i in (1, 2, 3)]))
    model = ModuleMap(map_prefix)
    provenance = dict(
        backend="PyMMG",
        pymmg_version=version("pymodulemapgraph"),
        supported_triplet_cuts=list(pymmg.supported_triplet_cuts),
        map_artifacts=[f"modulemap.newcuts.selected996-clean.{kind}" for kind in ("doublets", "triplets")],
    )
    index_maps, reference, inputs = {}, {}, []
    for eid, graph in graphs:
        covered = np.flatnonzero(np.isin(graph["hit_module_id"].numpy(), modules))
        inputs.append({k: graph[k][covered] for k in ("hit_id", "hit_module_id", "hit_x", "hit_y", "hit_z")})
        inputs[-1]["nb_hits"] = len(covered)
        n = len(graph["hit_id"])
        src, dst = graph["edge_index"].long().numpy()
        reference[eid] = np.sort(src * n + dst)
        index_maps[eid] = covered, n

    def validate(eid, output):
        if eid not in reference:
            return
        indices, n = index_maps[eid]
        if output.device.type != "cpu" or output.ndim != 2 or output.shape[0] != 2:
            raise ValueError("Expected host edge_index from ModuleMap")
        edges = output.numpy()
        if edges.size and (edges.min() < 0 or edges.max() >= len(indices)):
            raise ValueError("ModuleMap returned invalid edge endpoints")
        src, dst = indices[edges]
        matches = np.array_equal(np.sort(src * n + dst), reference.pop(eid))
        if not matches:
            raise ValueError(f"modulemap: reference mismatch on event {eid}")

    result = benchmark_latency(model, inputs, input_device="cpu", validate_output=validate, **timing)
    if reference:
        raise ValueError("modulemap: reference validation did not cover the cohort")
    result["scope"] = "PyMMG build_edge_index including transfers and CPU edge return"
    result["provenance"] = provenance
    return result
