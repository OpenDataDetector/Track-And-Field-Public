"""mltr-build-graphs: data reading, truth tracks, edge labels and the PyMMG call, on a synthetic ColliderML event."""

import gzip
import io
import json
import sys
import types

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch
from ml_tracking.experiments.colliderml.pilot.data import graph_build

F32, U64 = pa.list_(pa.float32()), pa.list_(pa.uint64())
VOLUME, LAYERS = 16, (2, 4, 6)


def hit_table(event_id=101):
    # Particle 7: one hit on each of three layers, inside out. Particle 8: two hits on layer 4 (one module) and one on
    # layer 6. One noise hit, one hit of a particle missing from the particle table.
    rows = [
        (7, 2, 30.0),
        (8, 4, 61.0),
        (7, 4, 60.0),
        (0, 6, 90.0),
        (8, 4, 62.0),
        (7, 6, 91.0),
        (9, 2, 31.0),
        (8, 6, 92.0),
    ]
    pid, layer, radius = zip(*rows, strict=True)
    x = [np.float32(value) for value in radius]
    return pa.table(
        {
            "event_id": pa.array([event_id], pa.uint32()),
            "x": pa.array([x], F32),
            "y": pa.array([[0.5] * len(rows)], F32),
            "z": pa.array([[10.0] * len(rows)], F32),
            "true_x": pa.array([x], F32),
            "true_y": pa.array([[0.5] * len(rows)], F32),
            "true_z": pa.array([[10.0] * len(rows)], F32),
            "time": pa.array([[0.0] * len(rows)], F32),
            "particle_id": pa.array([list(pid)], U64),
            "detector": pa.array([[1] * len(rows)], pa.list_(pa.uint8())),
            "volume_id": pa.array([[VOLUME] * len(rows)], pa.list_(pa.uint8())),
            "layer_id": pa.array([list(layer)], pa.list_(pa.uint16())),
            "surface_id": pa.array([[1] * len(rows)], pa.list_(pa.uint32())),
        }
    )


def particle_table(event_id=101):
    values = {
        "vx": [0.0, 0.0],
        "vy": [0.0, 0.0],
        "vz": [0.0, 0.0],
        "px": [3.0, 0.5],
        "py": [4.0, 0.0],
        "pz": [1.0, 2.0],
        "mass": [0.1, 0.1],
        "energy": [5.0, 2.0],
        "charge": [1.0, -1.0],
        "time": [0.0, 0.0],
        "perigee_d0": [0.1, None],
        "perigee_z0": [0.2, None],
    }
    table = {
        "event_id": pa.array([event_id], pa.uint32()),
        "particle_id": pa.array([[7, 8]], U64),
        "pdg_id": pa.array([[211, -13]], pa.list_(pa.int64())),
        "vertex_primary": pa.array([[1, 2]], pa.list_(pa.uint16())),
        "parent_id": pa.array([[-1, -1]], pa.list_(pa.int64())),
        "primary": pa.array([[True, False]], pa.list_(pa.bool_())),
    }
    table.update({name: pa.array([value], F32) for name, value in values.items()})
    return pa.table(table)


def module(layer):
    return (VOLUME << 48) | (layer << 32) | 1


def test_event_graph_follows_the_acorn_reader():
    graph = graph_build.event_graph(graph_build.explode(hit_table()), graph_build.explode(particle_table()), 101)
    # The hit of the missing particle (index 6) is dropped; hit IDs keep the original positions.
    assert graph["hit_id"].tolist() == [0, 1, 2, 3, 4, 5, 7]
    assert graph["num_nodes"] == 7 and graph["event_id"] == "101"
    assert graph["hit_x"].dtype == torch.float32 and graph["hit_detector"].dtype == torch.int32
    assert graph["hit_module_id"].tolist() == [module(layer) for layer in (2, 4, 4, 6, 4, 6, 6)]
    # Truth edges between consecutive modules, as node indices; both layer-4 hits of particle 8 connect to layer 6.
    edges = {tuple(edge) for edge in graph["track_edges"].T.tolist()}
    assert edges == {(0, 2), (2, 5), (1, 6), (4, 6)}
    by_edge = dict(zip(map(tuple, graph["track_edges"].T.tolist()), graph["track_particle_id"].tolist(), strict=True))
    assert by_edge[(0, 2)] == 7 and by_edge[(1, 6)] == 8
    assert set(graph["track_particle_nhits"].tolist()) == {3}
    pt = dict(zip(graph["track_particle_id"].tolist(), graph["track_particle_pt"].tolist(), strict=True))
    assert pt[7] == pytest.approx(5.0)
    d0 = dict(zip(graph["track_particle_id"].tolist(), graph["track_particle_d0"].tolist(), strict=True))
    assert d0[8] == 0.0  # missing perigee parameters become 0
    assert graph["hit_r"][0].item() == pytest.approx(np.hypot(30.0, 0.5))
    assert "hit_top_x" not in graph


def test_endpoints_from_a_detector_table(tmp_path):
    csv = tmp_path / "detectors.csv"
    lines = ["volume_id,layer_id,module_id,bounds_type,rot_xv,rot_yv,rot_zv"]
    lines += [f"{VOLUME},{layer},1,6,0,0,1" for layer in LAYERS]
    csv.write_text("\n".join(lines) + "\n")
    half = {**graph_build.STRIP_HALF_LENGTH_MM, VOLUME: 2.0}
    table = graph_build.strip_endpoint_table(csv, half)
    graph = graph_build.event_graph(
        graph_build.explode(hit_table()), graph_build.explode(particle_table()), 101, endpoints=table
    )
    assert torch.allclose(graph["hit_top_z"], graph["hit_z"].double() + 2.0)
    assert torch.allclose(graph["hit_bottom_r"], graph["hit_r"].double(), atol=1e-4)


def test_label_edges_matches_a_direct_lookup():
    rng = np.random.default_rng(3)
    edges = torch.from_numpy(np.unique(rng.integers(0, 40, size=(2, 300)), axis=1))
    truth = torch.cat([edges[:, ::7], torch.tensor([[41, 42], [43, 44]])], dim=1)
    edge_y, truth_map = graph_build.label_edges(edges, truth)
    candidates = {tuple(edge): index for index, edge in enumerate(edges.T.tolist())}
    expected = [candidates.get(tuple(edge), -1) for edge in truth.T.tolist()]
    assert truth_map.tolist() == expected
    assert edge_y.sum().item() == sum(index >= 0 for index in expected)
    assert all(edge_y[index] for index in expected if index >= 0)


def test_duplicate_candidate_edges_are_refused():
    with pytest.raises(ValueError, match="Duplicate"):
        graph_build.label_edges(torch.tensor([[0, 0], [1, 1]]), torch.tensor([[0], [1]]))


class FakeBuilder:
    """Connects every pair of consecutive hits it receives (positions within the call)."""

    def __init__(self, *args, **kwargs):
        self.calls = []

    def build_edge_index(self, hit_id, hit_module_id, hit_x, hit_y, hit_z, nb_hits):
        self.calls.append(hit_id.tolist())
        return torch.stack([torch.arange(nb_hits - 1), torch.arange(1, nb_hits)])


def test_hits_outside_the_map_are_left_out_and_indices_refer_to_all_hits():
    graph = graph_build.event_graph(graph_build.explode(hit_table()), graph_build.explode(particle_table()), 101)
    edges = graph_build.ModuleMapEdges.__new__(graph_build.ModuleMapEdges)
    edges.covered = np.array([module(2), module(6)])
    edges.builder = FakeBuilder()
    result = edges(graph)
    assert edges.builder.calls == [[0, 3, 5, 7]]  # hit IDs on layers 2 and 6
    assert result.tolist() == [[0, 3, 5], [3, 5, 6]]  # node positions of those hits


def write_release(root, event_id=101):
    for table, name in ((hit_table(event_id), "tracker_hits"), (particle_table(event_id), "particles")):
        path = root / f"ttbar_pu200_{name}" / "data" / f"ttbar_pu200_{name}" / "train-00001-of-01000.parquet"
        path.parent.mkdir(parents=True)
        pq.write_table(table, path)


def load(path):
    with gzip.open(path, "rb") as stream:
        return torch.load(io.BytesIO(stream.read()), weights_only=False)


def test_command_writes_graphs_and_a_manifest(tmp_path, monkeypatch):
    write_release(tmp_path / "data")
    prefix = tmp_path / "map" / "mm"
    prefix.parent.mkdir()
    for suffix in (".doublets.root", ".triplets.root"):
        prefix.with_name("mm" + suffix).touch()
    monkeypatch.setitem(
        sys.modules, "pymmg", types.SimpleNamespace(GraphBuilder=FakeBuilder, supported_triplet_cuts=["curvature"])
    )
    monkeypatch.setattr(graph_build, "map_cuts", lambda triplets: ["curvature"])
    monkeypatch.setattr(graph_build, "covered_modules", lambda triplets: np.array([module(layer) for layer in LAYERS]))
    out = tmp_path / "graphs"
    graph_build.main(
        [
            "--module-map",
            str(prefix),
            "--source",
            str(tmp_path / "data"),
            "--events",
            "101",
            "--out",
            str(out),
            "--threads",
            "1",
        ]
    )
    manifest = json.loads((out / "manifest.json").read_text())
    assert manifest["target_vertices"] == graph_build.FULL_EVENT_TARGET_VERTICES
    [entry] = manifest["splits"]["test"]
    graph = load(entry["path"])
    assert entry["event_id"] == 101 and graph["edge_index"].shape == (2, 6)
    assert graph["edge_y"].dtype == torch.bool and len(graph["track_to_edge_map"]) == graph["track_edges"].shape[1]
    assert graph["config"][0]["module_map"]["cuts"] == ["curvature"]


def test_a_map_cut_the_installed_pymmg_does_not_apply_is_refused(tmp_path, monkeypatch):
    monkeypatch.setitem(
        sys.modules, "pymmg", types.SimpleNamespace(GraphBuilder=FakeBuilder, supported_triplet_cuts=[])
    )
    monkeypatch.setattr(graph_build, "map_cuts", lambda triplets: ["circle_d0"])
    with pytest.raises(SystemExit, match="circle_d0"):
        graph_build.ModuleMapEdges(tmp_path / "mm")


def test_data_reading_alone_needs_no_pymmg(tmp_path, monkeypatch):
    write_release(tmp_path / "data")
    monkeypatch.setitem(sys.modules, "pymmg", None)
    out = tmp_path / "graphs"
    graph_build.main(["--no-edges", "--source", str(tmp_path / "data"), "--events", "101", "--out", str(out)])
    graph = load(out / "testset" / "event101.pyg.gz")
    assert "edge_index" not in graph and graph["track_edges"].shape == (2, 4)


def test_raw_fixture_holds_the_source_rows_and_a_truth_oracle(tmp_path, monkeypatch):
    from tracking_core.schema import read_predictions

    write_release(tmp_path / "data")
    out = tmp_path / "graphs"
    graph_build.main(["--no-edges", "--raw", "--source", str(tmp_path / "data"), "--events", "101", "--out", str(out)])
    raw = out / "raw" / "testset"
    assert json.loads((out / "manifest.json").read_text())["raw_validation"] == str(raw.resolve())
    assert json.loads((raw / "event_mapping.json").read_text()) == {"0": 101}
    assert pq.read_table(raw / "hits" / "events.parquet").equals(hit_table())
    assert pq.read_table(raw / "particles" / "events.parquet").equals(particle_table())
    oracle, _ = read_predictions(raw / "oracle")
    # Every particle has fewer than 5 hits, so the oracle selects none: one row per raw hit, all unassigned.
    assert oracle["hit_id"].to_list() == list(range(8)) and set(oracle["predicted_track_id"]) == {-1}
    with pytest.raises(SystemExit, match="exists"):
        graph_build.main(
            ["--no-edges", "--raw", "--source", str(tmp_path / "data"), "--events", "101", "--out", str(out)]
        )


def test_truth_oracle_selects_particles_as_the_paper_fixtures():
    hits = pa.table({"particle_id": pa.array([[5, 5, 5, 5, 5, 6, 6, 6, 6, 6, 0]], U64)})
    particles = pa.table(
        {
            "particle_id": pa.array([[5, 6]], U64),
            "px": pa.array([[2.0, 0.5]], F32),
            "py": pa.array([[0.0, 0.0]], F32),
            "pz": pa.array([[1.0, 1.0]], F32),
        }
    )
    oracle = graph_build.truth_oracle(hits, particles, 3)
    # Particle 6 has pT 0.5 GeV (below 1), the last hit is noise.
    assert oracle["predicted_track_id"].to_list() == [0] * 5 + [-1] * 6
    assert oracle["event_id"].to_list() == [3] * 11
