"""Select complete primary-collision ancestry for a pileup curriculum."""

import numpy as np
import polars as pl
import torch
from colliderml.physics import assign_primary_ancestor, subsample_pileup


def select_collision_particles(particles, target_vertices):
    if particles.height != 1:
        raise ValueError("Select one source event at a time.")
    labeled = assign_primary_ancestor(particles)
    row = labeled.row(0, named=True)
    ids = np.asarray(row["particle_id"], dtype=np.int64)
    vertices = np.asarray(row["vertex_primary"], dtype=np.int64)
    ancestors = np.asarray(row["primary_ancestor_id"], dtype=np.int64)
    if len(np.unique(ids)) != len(ids) or (vertices < 1).any():
        raise ValueError("Require unique particle IDs and one-based primary vertices.")
    vertex_by_id = dict(zip(ids.tolist(), vertices.tolist(), strict=True))
    if any(vertex_by_id[int(ancestor)] != int(vertex) for ancestor, vertex in zip(ancestors, vertices, strict=True)):
        raise ValueError("Decay ancestry crosses primary-collision labels.")
    parents = row["parent_id"]
    if any(
        parent in vertex_by_id and vertex_by_id[parent] != vertex_by_id[pid]
        for pid, parent in zip(ids.tolist(), parents, strict=True)
    ):
        raise ValueError("A stored parent belongs to a different primary collision.")
    selected = subsample_pileup({"particles": labeled}, target_vertices=target_vertices)["particles"]
    return selected, {
        "source_vertices": len(np.unique(vertices)),
        "source_particles": len(ids),
        "kept_particles": selected["particle_id"].list.len().item(),
        "target_vertices": target_vertices,
        "hard_scatter_vertex": 1,
        "missing_parent_links": sum(
            parent not in vertex_by_id for parent in parents if parent is not None and parent >= 0
        ),
    }


def select_hit_rows(hits, selected_particles):
    """Vectorized join after native particle selection; preserve every hit field."""
    if hits.height != 1 or hits["event_id"].item() != selected_particles["event_id"].item():
        raise ValueError("Particle/hit event IDs differ.")
    ids = selected_particles["particle_id"].item().to_numpy()
    hit_particles = hits["particle_id"].item().to_numpy()
    positions = np.flatnonzero(np.isin(hit_particles, ids))
    list_columns = [name for name, dtype in hits.schema.items() if isinstance(dtype, pl.List)]
    if any(hits[name].list.len().item() != len(hit_particles) for name in list_columns):
        raise ValueError("Hit list fields are not aligned.")
    # Applying the native function to the particle table and a vectorized hit
    # join has the same membership semantics without rebuilding a Python set
    # for every hit in the installed utility's per-hit membership callback.
    selected = hits.with_columns(pl.col(name).list.gather(positions.tolist()) for name in list_columns)
    return selected, positions


def selected_node_positions(graph, raw_count, selected_positions):
    ids, order = graph["hit_id"].long().sort()
    if len(ids.unique()) != len(ids) or (len(ids) and (ids.min() < 0 or ids.max() >= raw_count)):
        raise ValueError("Source graph hit IDs are not unique valid raw indices.")
    selected = torch.as_tensor(selected_positions, dtype=torch.long)
    indices = torch.searchsorted(ids, selected)
    covered = indices < len(ids)
    covered[covered.clone()] &= ids[indices[covered]] == selected[covered]
    if not bool(covered.all()):
        raise ValueError(f"Selected collision hits absent from source graph: {selected[~covered][:20].tolist()}")
    return order[indices], {
        "source_graph_hits": len(ids),
        "source_graph_missing_raw_hits": raw_count - len(ids),
        "selected_collision_missing_hits": 0,
    }


def subset_graph(graph, positions, target_vertices):
    positions = torch.as_tensor(positions, dtype=torch.long)
    n = len(graph["hit_id"])
    if len(positions.unique()) != len(positions) or (
        positions.numel() and (positions.min() < 0 or positions.max() >= n)
    ):
        raise ValueError("Invalid source node positions.")
    inverse = torch.full((n,), -1, dtype=torch.long)
    inverse[positions] = torch.arange(len(positions))
    mapped_edges = inverse[graph["edge_index"].long()]
    mapped_truth = inverse[graph["track_edges"].long()]
    edge_keep = (mapped_edges >= 0).all(0)
    truth_keep = (mapped_truth >= 0).all(0)
    result = {}
    special = {"edge_index", "track_edges", "track_to_edge_map", "num_nodes", "config"}
    for name, value in graph.items():
        if name in special:
            continue
        if name.startswith("hit_"):
            if not isinstance(value, torch.Tensor) or len(value) != n:
                raise ValueError(f"Unsupported node field {name}.")
            result[name] = value[positions]
        elif name.startswith("edge_"):
            if not isinstance(value, torch.Tensor) or len(value) != len(edge_keep):
                raise ValueError(f"Unsupported candidate-edge field {name}.")
            result[name] = value[edge_keep]
        elif name.startswith("track_particle_"):
            if not isinstance(value, torch.Tensor) or len(value) != len(truth_keep):
                raise ValueError(f"Unsupported truth-edge field {name}.")
            result[name] = value[truth_keep]
        else:
            result[name] = value
    result["source_hit_id"] = graph["hit_id"][positions].clone()
    # Native raw-table conversion uses row index as measurement/hit ID. Give
    # the derived event contiguous IDs and preserve original IDs separately.
    result["hit_id"] = torch.arange(len(positions), dtype=graph["hit_id"].dtype)
    result["edge_index"] = mapped_edges[:, edge_keep]
    result["track_edges"] = mapped_truth[:, truth_keep]
    if "track_to_edge_map" in graph:
        old = graph["track_to_edge_map"][truth_keep].long()
        edge_inverse = torch.full((len(edge_keep),), -1, dtype=torch.long)
        edge_inverse[edge_keep] = torch.arange(int(edge_keep.sum()))
        new = torch.full_like(old, -1)
        valid = old >= 0
        new[valid] = edge_inverse[old[valid]]
        if (new[valid] < 0).any():
            raise ValueError("Surviving truth edge lost its mapped candidate edge.")
        result["track_to_edge_map"] = new
    result["num_nodes"] = len(positions)
    result["config"] = list(graph.get("config", [])) + [
        {
            "stage": "vertex_subsampling",
            "target_vertices": target_vertices,
            "selection": "colliderml.physics.subsample_pileup; all hits from selected collisions",
            "graph_operation": "induced subgraph of supplied candidates; graph construction not rerun",
            "hit_id_mapping": "derived contiguous hit_id -> preserved source_hit_id",
        }
    ]
    return result
