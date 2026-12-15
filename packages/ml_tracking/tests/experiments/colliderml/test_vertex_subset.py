import numpy as np
import polars as pl
import pytest
import torch
from colliderml.physics import subsample_pileup
from ml_tracking.experiments.colliderml.vertex_subset import (
    select_collision_particles,
    select_hit_rows,
    selected_node_positions,
    subset_graph,
)


def test_hard_scatter_retains_decay_descendants_and_all_their_hits():
    particles = pl.DataFrame(
        {
            "event_id": [7],
            "particle_id": [[10, 11, 12, 20, 21]],
            "parent_id": [[-1, 10, 11, -1, 20]],
            "vertex_primary": [[1, 1, 1, 2, 2]],
            "primary": [[True, False, False, True, False]],
            "px": [[5.0, 0.1, 0.01, 2.0, 0.2]],
        }
    )
    hits = pl.DataFrame({"event_id": [7], "particle_id": [[11, 20, 12, 21, 10]], "x": [[1.0, 2.0, 3.0, 4.0, 5.0]]})
    selected, audit = select_collision_particles(particles, 1)
    subset, positions = select_hit_rows(hits, selected)
    native = subsample_pileup({"particles": particles, "tracker_hits": hits}, target_vertices=1)
    assert selected["particle_id"].item().to_list() == [10, 11, 12]
    assert selected["primary_ancestor_id"].item().to_list() == [10, 10, 10]
    assert subset.equals(native["tracker_hits"])
    np.testing.assert_array_equal(positions, [0, 2, 4])
    assert audit["source_vertices"] == 2
    expanded, _ = select_collision_particles(particles, 2)
    assert expanded["particle_id"].item().to_list() == [10, 11, 12, 20, 21]


def test_induced_graph_remaps_edges_truth_and_preserves_original_hit_ids():
    graph = {
        "hit_id": torch.arange(100, 105),
        "hit_x": torch.arange(5.0),
        "event_id": 7,
        "edge_index": torch.tensor([[0, 0, 1, 2, 3, 4], [2, 1, 3, 4, 4, 0]]),
        "edge_y": torch.tensor([True, False, True, True, False, True]),
        "track_edges": torch.tensor([[0, 1, 2, 4], [2, 3, 4, 0]]),
        "track_particle_id": torch.tensor([11, 20, 12, 10]),
        "track_to_edge_map": torch.tensor([0, 2, 3, 5]),
        "num_nodes": 5,
        "config": [],
    }
    subset = subset_graph(graph, [0, 2, 4], 1)
    assert subset["source_hit_id"].tolist() == [100, 102, 104]
    assert subset["hit_id"].tolist() == [0, 1, 2]
    assert subset["edge_index"].tolist() == [[0, 1, 2], [1, 2, 0]]
    assert torch.equal(subset["edge_index"], subset["track_edges"])
    assert subset["track_to_edge_map"].tolist() == [0, 1, 2]
    assert subset["track_particle_id"].tolist() == [11, 12, 10]
    assert graph["hit_id"].tolist() == list(range(100, 105))


def test_source_gaps_outside_selected_collision_preserve_node_mapping():
    graph = {"hit_id": torch.tensor([5, 0, 3, 2])}
    positions, coverage = selected_node_positions(graph, 6, [2, 5])
    assert positions.tolist() == [3, 0]
    assert coverage["source_graph_missing_raw_hits"] == 2
    assert coverage["selected_collision_missing_hits"] == 0
    with pytest.raises(ValueError, match="Selected collision hits absent"):
        selected_node_positions(graph, 6, [1, 5])
