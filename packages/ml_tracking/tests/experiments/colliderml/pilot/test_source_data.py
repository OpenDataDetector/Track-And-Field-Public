"""The same event selection must work with both installed PU200 layouts."""
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from ml_tracking.experiments.colliderml.pilot.data.source import read_events, resolve_graph_path


@pytest.mark.parametrize("layout", ["simulation", "release", "download"])
def test_read_selected_events_and_preserve_nested_values(tmp_path, layout):
    relative = {"simulation": "truth/particles/sample-events100-199.parquet",
                "release": "ttbar_pu200_particles/train-00001-of-01000.parquet",
                "download": "ttbar_pu200_particles/data/ttbar_pu200_particles/train-00001-of-01000.parquet"}[layout]
    path = tmp_path / relative
    path.parent.mkdir(parents=True)
    pq.write_table(pa.table({"event_id": [100, 101, 102], "particle_id": [[9, 8], [7], [6, 5]]}), path)
    rows = list(read_events(tmp_path, "truth/particles", {102, 100}))
    assert [event for event, _, _ in rows] == [100, 102]
    assert rows[1][1].to_pylist() == [{"event_id": 102, "particle_id": [6, 5]}]
    assert all(source == path for _, _, source in rows)


def test_missing_selected_event_fails(tmp_path):
    path = tmp_path / "reco/tracker_hits/events0-99.parquet"
    path.parent.mkdir(parents=True)
    pq.write_table(pa.table({"event_id": [1]}), path)
    with pytest.raises(ValueError, match="Missing"):
        list(read_events(tmp_path, "reco/tracker_hits", {2}))


def test_ambiguous_layout_fails(tmp_path):
    for relative in ("truth/particles/events0-99.parquet", "ttbar_pu200_particles/train-00000-of-01000.parquet"):
        path = tmp_path / relative
        path.parent.mkdir(parents=True)
        pq.write_table(pa.table({"event_id": [1]}), path)
    with pytest.raises(ValueError, match="exactly one"):
        list(read_events(tmp_path, "truth/particles", {1}))


def test_graph_override_preserves_split_and_filename(tmp_path, monkeypatch):
    monkeypatch.setenv("COLLIDERML_GRAPH_ROOT", str(tmp_path))
    path = tmp_path / "testset/event75936.pyg.gz"
    path.parent.mkdir()
    path.touch()
    assert resolve_graph_path("/old/graph_construction/testset/event75936.pyg.gz") == path
    with pytest.raises(ValueError, match="split"):
        resolve_graph_path("/old/unknown/event1.pyg.gz")


def test_graph_without_override_is_unchanged(tmp_path, monkeypatch):
    monkeypatch.delenv("COLLIDERML_GRAPH_ROOT", raising=False)
    path = tmp_path / "event1.pyg.gz"
    assert resolve_graph_path(path) == path
