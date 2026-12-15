"""Writer configuration, histogram export and consistency checks for the ACTS chain."""

from __future__ import annotations

from dataclasses import dataclass, field
from math import isfinite
from typing import TYPE_CHECKING

import polars as pl

from .definitions import (
    DEFAULT_PT_MIN_GEV,
    POOLED_MIN_ENTRIES,
    RECO_PT_CUT,
    RESOLUTION_FIT_ITERATIONS,
    RESOLUTION_FIT_MIN_ENTRIES,
    RESOLUTION_FIT_NSIGMA,
)

if TYPE_CHECKING:
    import acts.examples


@dataclass
class SampleCounters:
    raw: acts.examples.IAlgorithm
    proto: acts.examples.IAlgorithm
    fitted: acts.examples.IAlgorithm


@dataclass
class SampleWriters:
    performance: dict[str, object] = field(default_factory=dict)
    inclusive: dict[str, object] = field(default_factory=dict)
    resolution_windows: dict[str, dict[str, object]] = field(default_factory=dict)
    prefit_table: dict[str, object] = field(default_factory=dict)


def add_performance_writer(
    sequencer,
    *,
    tracks,
    particles,
    matching_key,
    eta_max,
    subregion_volumes=None,
    pt_min_gev=DEFAULT_PT_MIN_GEV,
    reco_pt_min_gev=RECO_PT_CUT,
    table_pt_axis=False,
):
    """Create a fresh writer configuration; detector summaries apply only to fitted tracks."""
    import acts
    import acts.examples

    perf_cfg = acts.examples.PythonPatternRecognitionPerformanceWriter.Config()
    perf_cfg.inputTracks = tracks
    perf_cfg.inputParticles = particles
    perf_cfg.inputTrackParticleMatching = f"{matching_key}_track_particle_matching"
    perf_cfg.inputParticleTrackMatching = f"{matching_key}_particle_track_matching"
    perf_cfg.inputParticleMeasurementsMap = "particle_measurements_map"
    if table_pt_axis:
        axis = acts.Axis.variable([1, 2, 5, 10, 15, 20, 50], "Truth pT [GeV]")
        for tool in (perf_cfg.effPlotToolConfig, perf_cfg.duplicationPlotToolConfig):
            tool.varBinning = {**tool.varBinning, "Pt": axis}
    matching_binning = dict(perf_cfg.trackQualityPlotToolConfig.varBinning)
    matching_binning["Eta"] = acts.Axis.regular(round(2 * eta_max / 0.2), -eta_max, eta_max, r"Truth $\eta$")
    matching_binning["Pt"] = acts.Axis.variable(
        [pt_min_gev * (100 / pt_min_gev) ** (i / 40) for i in range(41)], r"Truth $p_T$ [GeV/c]"
    )
    perf_cfg.trackQualityPlotToolConfig.varBinning = matching_binning
    if subregion_volumes is not None:
        perf_cfg.subDetectorTrackSummaryVolumes = subregion_volumes
        # Match track-summary axes to the particle-selection range.
        quality_binning = dict(perf_cfg.trackSummaryPlotToolConfig.varBinning)
        quality_binning["Eta"] = acts.Axis.regular(round(2 * eta_max / 0.2), -eta_max, eta_max, "#eta")
        quality_binning["Pt"] = acts.Axis.variable(
            [reco_pt_min_gev * (100 / reco_pt_min_gev) ** (i / 40) for i in range(41)], r"Fitted $p_T$ [GeV/c]"
        )
        perf_cfg.trackSummaryPlotToolConfig.varBinning = quality_binning
    writer = acts.examples.PythonPatternRecognitionPerformanceWriter(perf_cfg, acts.logging.WARNING)
    sequencer.addWriter(writer)
    return writer


def add_fit_writer(sequencer, *, tracks, particles, matching, eta_max):
    """Configure residual histograms using the supplied particles and truth matching."""
    import acts
    import acts.examples.scipy
    import numpy as np

    fit_perf_cfg = acts.examples.PythonTrackFitterPerformanceWriter.Config()
    fit_perf_cfg.inputTracks = tracks
    fit_perf_cfg.inputParticles = particles
    fit_perf_cfg.inputTrackParticleMatching = matching
    fit_perf_cfg.fitFunction = acts.examples.scipy.makeScipyHistogramFitFunction()
    fit_perf_cfg.fitIterations = RESOLUTION_FIT_ITERATIONS
    fit_perf_cfg.fitSigmaRange = RESOLUTION_FIT_NSIGMA
    fit_perf_cfg.fitMinEntries = RESOLUTION_FIT_MIN_ENTRIES
    res_binning = dict(fit_perf_cfg.resPlotToolConfig.varBinning)
    res_binning["Eta"] = acts.Axis.regular(round(2 * eta_max / 0.2), -eta_max, eta_max, "#eta")
    # Wider residual ranges retain enough entries for per-eta Gaussian fits.
    for key, (nbins, lo, hi) in {
        "Residual_d0": (800, -2.0, 2.0),
        "Residual_z0": (1200, -3.0, 3.0),
        "Residual_phi": (400, -0.05, 0.05),
        "Residual_theta": (400, -0.02, 0.02),
        "Residual_qop": (400, -0.05, 0.05),
        "Residual_qopt": (400, -1.5, 1.5),
        "Residual_qopt_rel": (400, -0.3, 0.3),
    }.items():
        res_binning[key] = acts.Axis.variable(np.linspace(lo, hi, nbins + 1).tolist(), res_binning[key].label)
    fit_perf_cfg.resPlotToolConfig.varBinning = res_binning
    fit_writer = acts.examples.PythonTrackFitterPerformanceWriter(fit_perf_cfg, acts.logging.WARNING)
    sequencer.addWriter(fit_writer)
    return fit_writer


def validate_input_counts(predictions_df, raw_by_event, event_id_remap):
    """Reject results whose input track/hit counts differ from the predictions."""
    assigned = predictions_df.filter(pl.col("predicted_track_id") >= 0)
    expected = {
        row["event_id"]: (row["tracks"], row["hits"])
        for row in assigned.group_by("event_id")
        .agg(pl.col("predicted_track_id").n_unique().alias("tracks"), pl.len().alias("hits"))
        .iter_rows(named=True)
    }
    for position, seen in sorted(raw_by_event.items()):
        event_id = position if event_id_remap is None else event_id_remap[position]
        if seen != expected.get(event_id, (0, 0)):
            raise RuntimeError(
                f"ACTS read {seen[0]} prototracks / {seen[1]} hits for event_id {event_id} (Sequencer event "
                f"{position}) but the predictions hold {expected.get(event_id, (0, 0))}; result discarded."
            )


def collect_track_stats(counters, *, particles_dir, event_id_remap, num_events, min_measurements, measurement_groups):
    """Validate event coverage and summarize counters, including zero-track events."""
    from .track_counts import event_track_counts, read_pileup_counts

    track_stats: dict[str, dict[str, object]] = {}
    pileup_counts = read_pileup_counts(
        particles_dir,
        [
            event_id_remap[position] if event_id_remap is not None else position
            for position in next(iter(counters.values())).proto.by_event
        ],
    )
    for sample, sample_counters in counters.items():
        n_proto = sum(counts[0] for counts in sample_counters.proto.by_event.values())
        per_event = event_track_counts(sample_counters.proto.by_event, sample_counters.fitted.by_event, event_id_remap)
        if len(per_event) != num_events:
            raise RuntimeError(f"Expected {num_events} events, counted {len(per_event)} for {sample}")
        for event in per_event:
            event["n_pileup"] = pileup_counts[event["event_id"]]
        n_fitted = sum(event["n_selected_fitted_tracks"] for event in per_event)
        n_measurement_selected = sum(
            count for n, count in sample_counters.raw.measurement_histograms()["total"].items() if n >= min_measurements
        )
        if n_measurement_selected != n_proto:
            raise RuntimeError(f"Pre-fit and measurement-selected counts disagree for {sample}")
        track_stats[sample] = {
            "prototracks": float(n_proto),
            "prototracks_per_event": n_proto / num_events,
            "selected_fitted_tracks_per_event": n_fitted / num_events,
            "per_event": per_event,
            "proto_measurements": sample_counters.proto.measurement_histograms(),
            "measurement_group_volumes": {name: sorted(volumes) for name, volumes in measurement_groups.items()},
        }

    return track_stats


def _to_bh(h):
    """Convert native histograms and efficiency pairs, preserving profile-axis labels."""
    import boost_histogram as bh

    if hasattr(h, "accepted"):  # Efficiency1
        return {"accepted": bh.Histogram(h.accepted), "total": bh.Histogram(h.total)}
    # Boost profiles have no sample-axis label; retain it in histogram metadata.
    return bh.Histogram(h, metadata={"sample_axis_title": getattr(h, "sampleAxisTitle", None)})


def pooled_resolution(
    hist, matched_tracks, *, fit_function=None, iterations=RESOLUTION_FIT_ITERATIONS, nsigma=RESOLUTION_FIT_NSIGMA
):
    """Fit finite bins; normalize core bounds to the native matched-track count."""
    from types import SimpleNamespace

    import numpy as np

    if not hasattr(hist, 'histogram'):
        counts, edges = hist.values(), hist.axes[0].edges
        hist = SimpleNamespace(
            histogram=SimpleNamespace(values=lambda: counts, axis=lambda _: SimpleNamespace(edges=edges))
        )
    edges = np.asarray(hist.histogram.axis(0).edges)
    counts = np.asarray(hist.histogram.values())
    total = float(matched_tracks)
    if (
        not np.isfinite(total)
        or total <= 0
        or np.any(counts < 0)
        or not np.all(np.isfinite(counts))
        or counts.sum() > total
    ):
        raise ValueError('Invalid residual or matched-track counts')
    if not np.all(np.isfinite(edges)):
        raise ValueError('Residual histogram requires finite edges')
    if fit_function is None:
        from acts.examples.scipy import makeScipyHistogramFitFunction

        fit_function = makeScipyHistogramFitFunction()
    interval = None
    for _ in range(iterations):
        result = fit_function(hist, interval)
        if result is None or not np.all(np.isfinite(result)) or result[1] <= 0:
            raise ValueError('Pooled Gaussian fit failed')
        mean, sigma, mean_error, sigma_error = map(float, result)
        interval = mean - nsigma * sigma, mean + nsigma * sigma
    if interval[0] < edges[0] or interval[1] > edges[-1]:
        raise ValueError('Gaussian core extends beyond finite residual range')
    inside = (edges[:-1] >= interval[0]) & (edges[1:] <= interval[1])
    intersects = (edges[1:] > interval[0]) & (edges[:-1] < interval[1])
    return dict(
        mean=mean,
        sigma=sigma,
        mean_error=mean_error,
        sigma_error=sigma_error,
        entries=total,
        outside_range=float(total - counts.sum()),
        core_low=interval[0],
        core_high=interval[1],
        core_fraction_min=float(counts[inside].sum() / total),
        core_fraction_max=float(counts[intersects].sum() / total),
    )


def collect_resolutions(perf_writers, statistics, histograms):
    """Fit accumulated finite bins using the corresponding native matching denominator."""
    import numpy as np

    from .summary import split_level

    def summarize(hists, expected):
        results = {}
        for parameter in ('d0', 'z0', 'phi', 'theta', 'qop', 'qopt_rel'):
            hist = hists['res_' + parameter]
            counts = np.asarray(hist.values())
            entries = float(counts.sum())
            if not np.isfinite(expected) or expected < 0 or np.any(counts < 0) or not np.all(np.isfinite(counts)):
                raise ValueError(f'{parameter}: invalid residual or matched-track counts')
            if entries > expected:
                raise ValueError(f'{parameter}: residual population {entries} exceeds matched count {expected}')
            population = dict(entries=expected, outside_range=expected - entries)
            if expected < POOLED_MIN_ENTRIES:
                results[parameter] = dict(population, status='insufficient_entries')
                continue
            try:
                results[parameter] = pooled_resolution(hist, matched_tracks=expected)
            except ValueError as exc:
                results[parameter] = dict(population, status='fit_failed', reason=str(exc))
        return results

    pooled, windows = {}, {}
    for sample, writers in perf_writers.items():
        pooled[sample], windows[sample] = {}, {}
        for level in writers.performance:
            if split_level(level)[0] == 'fit':
                pooled[sample][level] = summarize(
                    histograms[sample][level], statistics[sample]['kf' + level[3:]]['nTotalMatchedTracks']
                )
        for name, window in writers.resolution_windows.items():
            stats = window['performance'].stats()
            hists = {key: _to_bh(hist) for key, hist in window['fit'].histograms().items()}
            windows[sample][name] = dict(
                statistics=stats,
                hists=hists,
                pooled=summarize(hists, stats['nTotalMatchedTracks']),
            )
    return pooled, windows


def collect_histograms(perf_writers):
    """Export native histograms, including truth-kinematic matching quality."""
    hists = {}
    for sample, writers in perf_writers.items():
        sample_hists = {
            level: {key: _to_bh(h) for key, h in writer.histograms().items()}
            for level, writer in writers.performance.items()
        }
        for level, writer in writers.inclusive.items():
            sample_hists[level].update(
                {key: _to_bh(h) for key, h in writer.histograms().items() if key.startswith("fakeRatio_")}
            )
        for level, writer in writers.prefit_table.items():
            native = writer.histograms()
            for key in ("trackeff_vs_pT", "nDuplicated_vs_pT"):
                sample_hists[level]["table_" + key] = _to_bh(native[key])
        hists[sample] = sample_hists
    return hists


def collect_statistics(perf_writers):
    """Keep native counters and ratios, representing undefined means/rates as None."""
    from .summary import split_level

    result = {}
    for sample, writers in perf_writers.items():
        result[sample] = {}
        for level, writer in writers.performance.items():
            if split_level(level)[0] not in ("proto", "kf"):
                continue
            stats = {
                key: None if isinstance(value, float) and not isfinite(value) else value
                for key, value in writer.stats().items()
            }
            if not stats["nTotalQualityTracks"]:
                stats["meanCompleteness"] = stats["meanPurity"] = None
            result[sample][level] = stats
    return result


def collect_inclusive_statistics(perf_writers):
    """Keep all-particle counters separate from target classifications and validate their population."""
    from .histogram_counts import inclusive_fake_counts

    result = collect_statistics(
        {sample: SampleWriters(performance=writers.inclusive) for sample, writers in perf_writers.items()}
    )
    for sample, levels in result.items():
        for level, stats in levels.items():
            inclusive_fake_counts(stats)
            target = perf_writers[sample].performance[level].stats()
            assert stats["nTotalTracks"] == target["nTotalTracks"], (
                f"{sample}/{level}: inclusive and target matching must use the same tracks."
            )
    return result
