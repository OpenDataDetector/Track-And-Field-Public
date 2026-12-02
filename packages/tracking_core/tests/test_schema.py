"""Round-trip test for the predictions contract — pure Python, no network."""

from __future__ import annotations

import polars as pl
import pytest
from tracking_core.schema import (
    PREDICTIONS_COLUMNS,
    RunMeta,
    read_predictions,
    write_predictions,
)


def test_predictions_round_trip(tmp_path):
    df = pl.DataFrame(
        {
            "event_id": [0, 0, 0, 1, 1],
            "hit_id": [10, 11, 12, 20, 21],
            "predicted_track_id": [1, 1, 2, -1, 7],
            "score": [0.9, 0.8, 0.95, float("nan"), 0.5],
        }
    )
    meta = RunMeta(
        run_id="test-run",
        implementation="tracking_core:test",
        config={"foo": 1, "bar": [1, 2, 3]},
        wrote_at="2026-05-08T00:00:00Z",
    )

    pred_path = write_predictions(df, tmp_path, meta)
    assert pred_path.exists()
    assert (tmp_path / "meta.json").exists()

    df_back, meta_back = read_predictions(tmp_path)
    assert tuple(df_back.columns) == PREDICTIONS_COLUMNS
    assert df_back.height == df.height
    assert meta_back == meta


def _meta():
    return RunMeta(run_id="r", implementation="t", config={}, wrote_at="2026-11-20T00:00:00Z")


def test_shared_hits_round_trip(tmp_path):
    # Hit 11 is on tracks 1 and 2 (a shared hit); hit 13 is on no track.
    df = pl.DataFrame(
        {
            "event_id": [0, 0, 0, 0, 0],
            "hit_id": [10, 11, 11, 12, 13],
            "predicted_track_id": [1, 1, 2, 2, -1],
            "score": [0.9, 0.8, 0.7, 0.95, float("nan")],
        }
    )
    write_predictions(df, tmp_path, _meta())
    back, _ = read_predictions(tmp_path)
    assert back.select("hit_id", "predicted_track_id").rows() == df.select("hit_id", "predicted_track_id").rows()
    assert back["hit_id"].n_unique() == 4


def test_repeated_hit_track_pair_raises(tmp_path):
    df = pl.DataFrame(
        {
            "event_id": [0, 0, 1],
            "hit_id": [10, 10, 10],
            "predicted_track_id": [1, 1, 1],
            "score": [0.9, 0.8, 0.9],
        }
    )
    with pytest.raises(ValueError, match="repeat an"):
        write_predictions(df, tmp_path, _meta())
    assert not (tmp_path / "predictions.parquet").exists()
    # The same hit_id and track in a different event is not a repeat.
    write_predictions(df.tail(2), tmp_path, _meta())


def test_missing_columns_raises(tmp_path):
    bad = pl.DataFrame({"event_id": [0], "hit_id": [1]})
    meta = RunMeta(
        run_id="r",
        implementation="t",
        config={},
        wrote_at="2026-05-08T00:00:00Z",
    )
    try:
        write_predictions(bad, tmp_path, meta)
    except ValueError as exc:
        assert "predicted_track_id" in str(exc)
    else:
        raise AssertionError("expected ValueError for missing columns")
