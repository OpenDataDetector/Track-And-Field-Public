"""Native ACTS counts and fallback histogram counters.

The default pT axes stop at 100 GeV and ACTS can discard overflow, so summing
them is not an inclusive efficiency/fake-rate estimate. Truth eta covers the
configured ParticleSelector eta interval; reconstructed phi covers all finite
track directions, unlike reconstructed eta (which has no selection cut).
"""

INCLUSIVE_METRICS = ("trackeff_vs_eta", "fakeRatio_vs_phi", "duplicationRatio_vs_phi")


def classification_from_stats(stats, n_tracks):
    """Convert ACTS's duplicate-inclusive matched count to exclusive categories."""
    tracks = stats["nTotalTracks"]
    duplicate = stats["nTotalDuplicateTracks"]
    matched = stats["nTotalMatchedTracks"] - duplicate
    fake = stats["nTotalFakeTracks"]
    unassociated = stats["nTotalUnmatchedTracks"]
    assert tracks == n_tracks, f"Native track count {tracks} differs from collection track count {n_tracks}."
    assert min(matched, duplicate, fake, unassociated) >= 0 and matched + duplicate + fake + unassociated == tracks, (
        "Native track classification does not partition the track collection."
    )
    associated = tracks - unassociated
    return {
        "tracks": tracks,
        "matched": matched,
        "duplicate": duplicate,
        "fake": fake,
        "unassociated": unassociated,
        "fake_rate": fake / tracks if tracks else None,
        "duplicate_rate": duplicate / tracks if tracks else None,
        "fake_rate_associated": fake / associated if associated else None,
        "duplicate_rate_associated": duplicate / associated if associated else None,
    }


def inclusive_fake_counts(stats):
    """All-particle fake counts, requiring every ColliderML track to be associated."""
    all_tracks = stats["nTotalTracks"]
    associated_tracks = stats["nTotalMatchedTracks"] + stats["nTotalFakeTracks"]
    # ACTS 48.5 fake-ratio histograms use all tracks, including unassociated tracks.
    # Review this computation if upstream ACTS matching or denominator behaviour changes.
    # ColliderML's all-particle matching must make associated tracks equal all tracks.
    assert associated_tracks == all_tracks and stats["nTotalUnmatchedTracks"] == 0, (
        f"Inclusive matching: associated tracks ({associated_tracks}) must equal all tracks ({all_tracks}); "
        f"unassociated={stats['nTotalUnmatchedTracks']}. Check truth links and upstream ACTS behaviour."
    )
    return {"accepted": stats["nTotalFakeTracks"], "total": all_tracks}


def inclusive_counts_from_stats(stats, inclusive_stats=None):
    """Target efficiency/duplication and inclusive fakes, with legacy target-only fallback."""
    associated = stats["nTotalTracks"] - stats["nTotalUnmatchedTracks"]
    return {
        "trackeff_vs_eta": {"accepted": stats["nTotalMatchedParticles"], "total": stats["nTotalParticles"]},
        "fakeRatio_vs_phi": (
            inclusive_fake_counts(inclusive_stats)
            if inclusive_stats is not None
            else {"accepted": stats["nTotalFakeTracks"], "total": associated}
        ),
        "duplicationRatio_vs_phi": {"accepted": stats["nTotalDuplicateTracks"], "total": associated},
    }


def matched_duplication_counts(matched_particles, duplicate_tracks):
    """Each matched particle contributes one primary match; additional matches are duplicates."""
    if matched_particles < 0 or duplicate_tracks < 0 or (duplicate_tracks and not matched_particles):
        raise ValueError("Invalid matched-particle or duplicate-track count")
    return {"accepted": duplicate_tracks, "total": matched_particles + duplicate_tracks}


def integrated_metrics_from_stats(target_statistics, all_particle_statistics):
    """Named integrated metrics; None retains explicitly supplied historical target-only data."""
    counts = inclusive_counts_from_stats(target_statistics, all_particle_statistics)
    return {
        name: {**counts[key], 'value': counts[key]['accepted'] / counts[key]['total'] if counts[key]['total'] else None}
        for name, key in (
            ('efficiency', 'trackeff_vs_eta'),
            ('fake_ratio', 'fakeRatio_vs_phi'),
            ('duplication_ratio', 'duplicationRatio_vs_phi'),
        )
    }


def histogram_counts(histogram):
    result = {}
    for kind in ("accepted", "total"):
        component = histogram[kind] if isinstance(histogram, dict) else getattr(histogram, kind)
        try:
            values = component.values(flow=True)
        except TypeError:
            # Native ACTS histogram bindings have no flow keyword.
            values = component.values()
        result[kind] = float(sum(values))
    return result


def inclusive_counts(histograms):
    return {metric: histogram_counts(histograms[metric]) for metric in INCLUSIVE_METRICS}
