"""Native counters retain the summary's exclusive categories and denominators."""

import json
from types import SimpleNamespace

import pytest
from tracking_core import eval_helpers, histogram_counts


def stats():
    return dict(
        nTotalTracks=7,
        nTotalMatchedTracks=3,
        nTotalDuplicateTracks=1,
        nTotalFakeTracks=2,
        nTotalUnmatchedTracks=2,
        nTotalParticles=5,
        nTotalMatchedParticles=2,
        nTotalQualityTracks=3,
        meanPurity=0.9,
        meanCompleteness=0.8,
        fakeRatioTracks=2 / 7,
        subDetectors={"pixel": {"nMeasurements": 17}},
    )


def test_native_classification_preserves_exclusive_categories():
    result = histogram_counts.classification_from_stats(stats(), n_tracks=7)
    assert {key: result[key] for key in ("tracks", "matched", "duplicate", "fake", "unassociated")} == {
        "tracks": 7,
        "matched": 2,
        "duplicate": 1,
        "fake": 2,
        "unassociated": 2,
    }
    assert result["fake_rate"] == 2 / 7
    assert result["fake_rate_associated"] == 2 / 5
    assert result["duplicate_rate_associated"] == 1 / 5
    with pytest.raises(AssertionError, match="track count"):
        histogram_counts.classification_from_stats(stats(), n_tracks=8)


def test_native_statistics_are_json_safe_and_exclude_fit_writer():
    values = stats() | {
        "fakeRatioTracks": float("nan"),
        "nTotalQualityTracks": 0,
        "meanPurity": 0.0,
        "meanCompleteness": 0.0,
    }
    writers = {
        "input": eval_helpers.SampleWriters(
            performance={"proto": SimpleNamespace(stats=lambda: values), "fit": object()}
        )
    }
    exported = eval_helpers.collect_statistics(writers)["input"]["proto"]
    assert exported["fakeRatioTracks"] is None
    assert exported["meanPurity"] is None
    assert exported["meanCompleteness"] is None
    assert exported["subDetectors"] == values["subDetectors"]
    json.dumps(exported, allow_nan=False)


def test_empty_native_classification():
    empty = {key: 0 for key in stats() if key.startswith("nTotal")}
    result = histogram_counts.classification_from_stats(empty, n_tracks=0)
    assert result["matched"] == result["unassociated"] == 0
    assert result["fake_rate"] is result["duplicate_rate_associated"] is None


def test_summary_prefers_native_counts_over_histogram_ranges():
    from test_summary import bundle
    from tracking_core.summary import rates, summarize

    data = bundle()
    data["native_statistics"] = {"input": {"kf": stats()}}
    summary = summarize(data)
    assert summary["native_statistics"] == data["native_statistics"]
    assert rates(summary, "kf", selection="technical") == {
        "efficiency": {"accepted": 2, "total": 5},
        "fake_rate": {"accepted": 2, "total": 5},
        "duplicate_rate": {"accepted": 1, "total": 5},
    }
