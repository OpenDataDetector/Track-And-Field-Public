"""scripts/download_data.py: event selection, shard plan and trimming, without network access."""

import importlib.util
import io
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("download_data", ROOT / "scripts/download_data.py")
download_data = importlib.util.module_from_spec(spec)
spec.loader.exec_module(download_data)


def arguments(**overrides):
    values = {
        "events": None,
        "events_file": None,
        "limit": None,
        "max_events": None,
        "config_ids": ["ttbar_pu200"],
        "objects": ["tracker_hits", "particles"],
        "revision": None,
    }
    return SimpleNamespace(**{**values, **overrides})


def fake_sizes(config, revision):
    per_shard = {"ttbar_pu200_tracker_hits": 700, "ttbar_pu200_particles": 800}[config]
    return {download_data.shard_name(config, shard, 20): per_shard for shard in range(20)}


def test_selection_maps_events_to_their_shards():
    events, shards = download_data.select(arguments(events=[1050, 120, 199, 120]))
    assert events == [120, 199, 1050]
    assert shards == [1, 10]


def test_events_file_and_limit(tmp_path):
    record = tmp_path / "events.json"
    record.write_text(json.dumps({"event_ids": [300, 301, 950]}))
    assert download_data.select(arguments(events_file=record, limit=2)) == ([300, 301], [3])
    record.write_text(json.dumps([5, 7]))
    assert download_data.select(arguments(events_file=record)) == ([5, 7], [0])


def test_max_events_takes_whole_shards_from_event_zero():
    assert download_data.select(arguments(max_events=5)) == (None, [0])
    assert download_data.select(arguments(max_events=250)) == (None, [0, 1, 2])
    with pytest.raises(SystemExit):
        download_data.select(arguments(max_events=5, events=[3]))
    with pytest.raises(SystemExit):
        download_data.select(arguments())


def test_plan_counts_only_the_needed_shards_of_the_requested_tables():
    events, shards, rows = download_data.plan(arguments(events=[10, 250, 260]), sizes_of=fake_sizes)
    assert shards == [0, 2]
    assert [row["config"] for row in rows] == ["ttbar_pu200_tracker_hits", "ttbar_pu200_particles"]
    assert rows[0]["files"] == [
        "data/ttbar_pu200_tracker_hits/train-00000-of-00020.parquet",
        "data/ttbar_pu200_tracker_hits/train-00002-of-00020.parquet",
    ]
    assert [row["bytes"] for row in rows] == [1400, 1600]
    assert rows[1]["per_event"] == 8 and rows[1]["table_bytes"] == 16000
    out = io.StringIO()
    assert download_data.print_plan(events, shards, rows, out=out) == 3000
    assert "3 events in 2 shards" in out.getvalue()


def test_plan_refuses_a_shard_the_release_does_not_have():
    with pytest.raises(SystemExit, match="no shard"):
        download_data.plan(arguments(events=[2500]), sizes_of=fake_sizes)


def test_trim_keeps_the_requested_events_and_records_them(tmp_path):
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    path = tmp_path / "train-00001-of-01000.parquet"
    pq.write_table(pa.table({"event_id": pa.array([100, 101, 102], pa.uint32()), "x": [1.0, 2.0, 3.0]}), path)
    download_data.trim(path, [102, 100])
    kept = pq.read_table(path)
    assert kept["event_id"].to_pylist() == [100, 102] and kept["x"].to_pylist() == [1.0, 3.0]
    assert download_data.available(path, [100])
    assert not download_data.available(path, [101])
    assert not download_data.available(path, None)
    assert not download_data.available(tmp_path / "missing.parquet", [100])


def test_a_download_above_the_size_limit_is_refused(monkeypatch, capsys):
    monkeypatch.setattr(
        download_data,
        "remote_sizes",
        lambda config, revision: {download_data.shard_name(config, shard, 20): 30e9 for shard in range(20)},
    )
    fetched = []
    monkeypatch.setattr(download_data, "download", lambda args, events, rows: fetched.append(rows))
    arguments = ["--events", "5", "--objects", "tracker_hits", "particles"]
    assert download_data.main(arguments) == 2 and not fetched
    assert "refusing to download 60.0 GB" in capsys.readouterr().err
    assert download_data.main([*arguments, "--max-gb", "61"]) == 0 and len(fetched) == 1
    assert download_data.main([*arguments, "--dry-run"]) == 0 and len(fetched) == 1
