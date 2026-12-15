"""Inclusive metrics must not silently inherit a plotting-range selection."""

import pytest
from tracking_core.histogram_counts import classification_from_stats, inclusive_counts, integrated_metrics_from_stats

bh = pytest.importorskip("boost_histogram", reason="evaluation histogram extra not installed")


def test_integrated_metrics_select_the_correct_matching_population():
    target = dict(
        nTotalTracks=10,
        nTotalUnmatchedTracks=4,
        nTotalFakeTracks=1,
        nTotalDuplicateTracks=2,
        nTotalParticles=5,
        nTotalMatchedParticles=3,
    )
    all_particles = dict(nTotalTracks=10, nTotalMatchedTracks=6, nTotalFakeTracks=4, nTotalUnmatchedTracks=0)
    assert integrated_metrics_from_stats(target, all_particles) == {
        'efficiency': dict(accepted=3, total=5, value=0.6),
        'fake_ratio': dict(accepted=4, total=10, value=0.4),
        'duplication_ratio': dict(accepted=2, total=6, value=2 / 6),
    }
    assert integrated_metrics_from_stats(target, None)['fake_ratio'] == dict(accepted=1, total=6, value=1 / 6)


def test_integrated_metrics_keep_empty_populations_undefined():
    stats = dict.fromkeys(
        (
            'nTotalTracks',
            'nTotalMatchedTracks',
            'nTotalUnmatchedTracks',
            'nTotalFakeTracks',
            'nTotalDuplicateTracks',
            'nTotalParticles',
            'nTotalMatchedParticles',
        ),
        0,
    )
    assert all(
        metric == dict(accepted=0, total=0, value=None)
        for metric in integrated_metrics_from_stats(stats, stats).values()
    )


def histogram(edges, values):
    result = bh.Histogram(bh.axis.Variable(edges, underflow=False, overflow=False))
    result.fill(values)
    return result


def test_high_pt_truth_and_forward_reco_tracks_remain_in_inclusive_counts():
    # The third truth particle and third reconstructed track are outside pT
    # plot range; reconstructed eta also has no physics acceptance cut.
    hists = {
        "trackeff_vs_pT": {"accepted": histogram([0, 100], [10, 150]), "total": histogram([0, 100], [10, 50, 150])},
        "trackeff_vs_eta": {"accepted": histogram([-3, 3], [-1, 1]), "total": histogram([-3, 3], [-1, 0, 1])},
        "fakeRatio_vs_phi": {
            "accepted": histogram([-3.15, 3.15], [3.14159265]),
            "total": histogram([-3.15, 3.15], [-2, 0, 3.14159265]),
        },
        "duplicationRatio_vs_phi": {
            "accepted": histogram([-3.15, 3.15], []),
            "total": histogram([-3.15, 3.15], [-2, 0, 3.14159265]),
        },
    }
    assert hists["trackeff_vs_pT"]["total"].sum() == 2
    counts = inclusive_counts(hists)
    assert counts["trackeff_vs_eta"] == {"accepted": 2, "total": 3}
    assert counts["fakeRatio_vs_phi"] == {"accepted": 1, "total": 3}
    assert counts["duplicationRatio_vs_phi"] == {"accepted": 0, "total": 3}


def test_track_classification_uses_native_counts_beyond_histogram_range():
    # Native counts include arbitrarily many tracks per particle without bin-range loss.
    stats = dict(
        nTotalTracks=7, nTotalMatchedTracks=3, nTotalDuplicateTracks=1, nTotalFakeTracks=2, nTotalUnmatchedTracks=2
    )
    result = classification_from_stats(stats, n_tracks=7)
    assert {key: result[key] for key in ("tracks", "matched", "duplicate", "fake", "unassociated")} == {
        "tracks": 7,
        "matched": 2,
        "duplicate": 1,
        "fake": 2,
        "unassociated": 2,
    }
    assert result["fake_rate"] == 2 / 7 and result["fake_rate_associated"] == 2 / 5
    stats.update(nTotalFakeTracks=200, nTotalTracks=205)
    result = classification_from_stats(stats, n_tracks=205)
    assert result["fake"] == 200
    assert result["fake_rate"] == 200 / 205
    stats["nTotalFakeTracks"] += 1
    with pytest.raises(AssertionError, match="does not partition"):
        classification_from_stats(stats, n_tracks=205)
