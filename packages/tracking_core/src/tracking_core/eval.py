"""ACTS evaluation of measurement-selected prototracks and Kalman-fitted tracks.

`dump_eval_histograms` runs the chain once and saves histograms for summary/report.
`_run_perf_writers` orchestrates inputs and samples; `_add_sample_reconstruction`
and `_add_matching_writers` define the per-sample algorithm order. Histogram
configuration, conversion and counter validation live in `eval_helpers`.

Physics selections contain charged primary prompt particles; physics_hs also
requires hard-scatter vertex 1. Technical adds a minimum measurement count and
defines the built-in truth tracks. The input converter excludes particles without
tracker hits. Target matching supplies efficiency/duplication; all-particle matching
supplies fake rates. Particle selections do not change the input/reference KF populations.
See the package README for selection semantics and historical compatibility.
"""

from __future__ import annotations

import tempfile
from collections.abc import Mapping
from pathlib import Path

from .definitions import (
    ALWAYS_ON_SAMPLES,
    DEFAULT_BFIELD_TESLA,
    DEFAULT_CHI2_CUT,
    DEFAULT_ETA_MAX,
    DEFAULT_MAX_HOLES,
    DEFAULT_MAX_OUTLIERS,
    DEFAULT_MIN_MEASUREMENTS,
    DEFAULT_PT_MIN_GEV,
    DEFAULT_SELECTION,
    DEFAULT_WORKING_POINT,
    HARD_SCATTER_VERTEX_ID,
    LEGACY_SELECTION,
    PIXEL_SHORTSTRIP_VOLUMES,
    POOLED_MIN_ENTRIES,
    PROMPT_ABS_Z_MAX_MM,
    PROMPT_RHO_MAX_MM,
    RECO_PT_CUT,
    RESOLUTION_FIT_ITERATIONS,
    RESOLUTION_FIT_MIN_ENTRIES,
    RESOLUTION_FIT_NSIGMA,
    SEED_MIN_TRANSVERSE_DISTANCE_MM,
    SELECTIONS,
    SELECTOR_UNITS,
    TRUTH_MATCHING_RATIO,
    WORKING_POINTS,
)
from .eval_helpers import (
    SampleCounters,
    SampleWriters,
    add_fit_writer,
    add_performance_writer,
    collect_histograms,
    collect_inclusive_statistics,
    collect_resolutions,
    collect_statistics,
    collect_track_stats,
    validate_input_counts,
)
from .histogram_counts import classification_from_stats
from .schema import RunMeta, read_predictions
from .summary import level_key, split_level


def selection_cuts(
    name: str,
    pt_min_gev: float = DEFAULT_PT_MIN_GEV,
    eta_max: float = DEFAULT_ETA_MAX,
    min_measurements: int = DEFAULT_MIN_MEASUREMENTS,
) -> dict:
    """The ACTS ParticleSelector.Config fields of particle selection `name` (lengths in mm, momenta in GeV)."""
    kinematics = {"ptMin": float(pt_min_gev), "absEtaMax": float(eta_max)}
    physics = {
        **kinematics,
        "removeNeutral": True,
        "removeSecondaries": True,
        "rhoMax": PROMPT_RHO_MAX_MM,
        "absZMax": PROMPT_ABS_Z_MAX_MM,
        "measurementsMin": 0,
    }
    if name == "technical":
        return {**physics, "measurementsMin": int(min_measurements)}
    if name == "physics":
        return physics
    if name == "physics_hs":
        return {
            **physics,
            "minPrimaryVertexId": HARD_SCATTER_VERTEX_ID,
            "maxPrimaryVertexId": HARD_SCATTER_VERTEX_ID + 1,
        }
    raise ValueError(f"Unknown particle selection {name!r}; known: {SELECTIONS}.")


def add_particle_selections(sequencer, selections: Mapping[str, Mapping]) -> None:
    """Add one ACTS ParticleSelector per selection ({name: selection_cuts}) reading the addColliderML collections
    "particles" and "particle_measurements_map" and writing `selected_particles_key(name)`. Every cut is a native
    ParticleSelector.Config option; nothing is selected outside ACTS."""
    import acts
    import acts.examples

    u = acts.UnitConstants
    for name, cuts in selections.items():
        config = acts.examples.ParticleSelector.Config()
        config.inputParticles = "particles"
        config.inputParticleMeasurementsMap = "particle_measurements_map"
        config.outputParticles = selected_particles_key(name)
        for option, value in cuts.items():
            unit = SELECTOR_UNITS.get(option)
            setattr(config, option, value * getattr(u, unit) if unit else value)
        sequencer.addAlgorithm(acts.examples.ParticleSelector(config, acts.logging.WARNING))


def selected_particles_key(name: str) -> str:
    """Whiteboard name of selection `name`'s particles (technical keeps the historical "selected_particles")."""
    return "selected_particles" if name == LEGACY_SELECTION else f"selected_particles_{name}"


def extra_working_points(working_points: Mapping[str, tuple[float, bool]] | None) -> dict[str, tuple[float, bool]]:
    """The working points that need their own matcher: those not equal to the default levels' matching."""
    default = WORKING_POINTS[DEFAULT_WORKING_POINT]
    return {
        name: (float(value[0]), bool(value[1]))
        for name, value in (working_points or {}).items()
        if (float(value[0]), bool(value[1])) != default
    }


def level_working_points(levels) -> dict[str, str]:
    """{level: working point name} for the proto/kf levels of a bundle ("proto" -> very_loose,
    "proto[physics]@tight" -> tight)."""
    out = {}
    for level in levels:
        base, _, point = split_level(level)
        if base in ("proto", "kf"):
            out[level] = point or DEFAULT_WORKING_POINT
    return out


def make_kalman_fitter(geometry, field, *, chi2_cut=DEFAULT_CHI2_CUT):
    """Shared baseline fitter for evaluation and reconstruction-cut diagnostics."""
    import math

    import acts
    import acts.examples

    if math.isnan(chi2_cut) or chi2_cut <= 0:
        raise ValueError('chi2 cut must be positive (infinity disables rejection)')
    return acts.examples.makeKalmanFitterFunction(
        geometry,
        field,
        multipleScattering=True,
        energyLoss=True,
        reverseFilteringMomThreshold=0 * acts.UnitConstants.GeV,
        reverseFilteringCovarianceScaling=100.0,
        freeToBoundCorrection=acts.examples.FreeToBoundCorrection(False),
        chi2Cut=chi2_cut,
        useJosephFormulation=False,
        level=acts.logging.WARNING,
    )


def _run_perf_writers(
    predictions_dir: Path | str | None,
    hits_dir: Path | str,
    particles_dir: Path | str,
    geoid_map: Path | str,
    odd_json: Path | str,
    material_map: Path | str | None,
    num_events: int,
    pt_min_gev: float,
    eta_max: float,
    min_measurements: int,
    bfield_tesla: float,
    tracks_dir: Path | str | None = None,
    event_id_remap: Mapping[int, int] | None = None,
    num_threads: int = 1,
    skip_events: int = 0,
    working_points: Mapping[str, tuple[float, bool]] | None = None,
    selections: Mapping[str, Mapping] | None = None,
    samples=None,
    chi2_cut=DEFAULT_CHI2_CUT,
    reco_pt_min_gev=RECO_PT_CUT,
    max_holes=DEFAULT_MAX_HOLES,
    max_outliers=DEFAULT_MAX_OUTLIERS,
    resolution_windows=None,
    prefit_pt_table=False,
) -> tuple[dict[str, SampleWriters], dict[str, dict[str, object]], RunMeta, list[int]]:
    """Run truth/input/reference samples and return writers, statistics, metadata and prediction IDs.

    Selections contain native ParticleSelector cuts and must include technical.
    Working points contain only the extra matchers. Sequencer positions remain
    absolute after skipping; event_id_remap maps them to original prediction IDs.
    """
    try:
        import acts
        import acts.examples
        import acts.examples.scipy
        from acts.examples.dataset import addColliderML
    except ImportError as exc:
        raise RuntimeError(
            "pyacts is required. Install with: `uv pip install -e \"packages/tracking_core[eval]\"`"
        ) from exc

    from .colliderml_readers import (
        _plain_path,
        detector_subregion_volumes,
        load_tracking_geometry_from_json,
        make_prediction_reader,
    )

    samples = list(samples) if samples is not None else [*ALWAYS_ON_SAMPLES, *(['reference'] if tracks_dir else [])]
    if not samples or len(set(samples)) != len(samples) or set(samples) - {'truth', 'input', 'reference'}:
        raise ValueError('Choose distinct truth/input/reference samples.')
    if 'input' in samples and predictions_dir is None:
        raise ValueError('The input sample requires predictions_dir.')
    if 'reference' in samples and tracks_dir is None:
        raise ValueError('The reference sample requires tracks_dir.')
    u = acts.UnitConstants
    geometry = load_tracking_geometry_from_json(odd_json, material_json=material_map)
    measurement_groups = detector_subregion_volumes(odd_json, include_innermost_pixel=True)
    field = acts.ConstantBField(acts.Vector3(0, 0, bfield_tesla * u.T))
    predictions_df = None
    meta = RunMeta('evaluation', 'tracking_core', {}, '')
    prediction_event_ids = []
    if 'input' in samples:
        predictions_df, meta = read_predictions(predictions_dir)
        prediction_event_ids = sorted(predictions_df['event_id'].unique().to_list())
    have_reference = 'reference' in samples

    with tempfile.TemporaryDirectory() as tmpdir:
        sequencer = acts.examples.Sequencer(
            events=num_events,
            skip=skip_events,
            numThreads=num_threads,
            outputDir=tmpdir,
            logLevel=acts.logging.WARNING,
            # Non-fatal FPEs in space-point/seed construction must not abort the run.
            failOnUnmaskedFpe=False,
        )
        with _plain_path(geoid_map, suffix=".csv") as plain_geoid_map:
            addColliderML(
                sequencer,
                geometry,
                particlesDir=str(particles_dir),
                hitsDir=str(hits_dir),
                tracksDir=str(tracks_dir) if have_reference else None,
                readTracks=have_reference,
                outputTracks="colliderml_tracks",
                geoIdMapPath=Path(plain_geoid_map),
                logLevel=acts.logging.WARNING,
            )
        # The ColliderML converter preserves hit_id == measurement index within each event.
        if 'input' in samples:
            sequencer.addAlgorithm(make_prediction_reader(predictions_df, acts.logging.WARNING, event_id_remap))

        # Long-strip volumes excluded -- see PIXEL_SHORTSTRIP_VOLUMES.
        sequencer.addAlgorithm(
            acts.examples.SpacePointMaker(
                level=acts.logging.WARNING,
                trackingGeometry=geometry,
                inputMeasurements="measurement_subset",
                outputSpacePoints="spacepoints",
                geometrySelection=[acts.GeometryIdentifier(volume=v) for v in PIXEL_SHORTSTRIP_VOLUMES],
            )
        )

        if selections is None:
            selections = {name: selection_cuts(name, pt_min_gev, eta_max, min_measurements) for name in SELECTIONS}
        if LEGACY_SELECTION not in selections:
            raise ValueError("The technical selection is required (truth tracks, reco-track count, fit writer).")
        add_particle_selections(sequencer, selections)

        if 'truth' in samples:
            sequencer.addAlgorithm(
                acts.examples.TruthTrackFinder(
                    level=acts.logging.WARNING,
                    inputParticles="selected_particles",
                    inputParticleMeasurementsMap="particle_measurements_map",
                    inputMeasurements="measurements",
                    inputSimHits="simhits",
                    inputMeasurementSimHitsMap="measurement_simhits_map",
                    outputProtoTracks="truth_prototracks",
                )
            )

        for name, (lo, hi) in (resolution_windows or {}).items():
            sequencer.addAlgorithm(
                acts.examples.ParticleSelector(
                    level=acts.logging.WARNING,
                    inputParticles='selected_particles',
                    outputParticles=f'resolution_particles_{name}',
                    ptMin=lo * u.GeV,
                    ptMax=hi * u.GeV,
                )
            )

        if have_reference:
            sequencer.addAlgorithm(
                acts.examples.TracksToTrajectories(
                    level=acts.logging.WARNING,
                    inputTracks="colliderml_tracks",
                    outputTrajectories="reference_trajectories",
                )
            )
            sequencer.addAlgorithm(
                acts.examples.TrajectoriesToProtoTracks(
                    level=acts.logging.WARNING,
                    inputTrajectories="reference_trajectories",
                    outputProtoTracks="reference_prototracks",
                )
            )

        # PredictionReader publishes the input sample as "prototracks".
        prototrack_collections = {
            "truth": "truth_prototracks",
            "input": "prototracks",
            "reference": "reference_prototracks",
        }

        fit_fn = make_kalman_fitter(geometry, field, chi2_cut=chi2_cut)
        calibrator = acts.examples.makePassThroughCalibrator()

        counters = {}
        perf_writers = {}
        for sample in samples:
            counters[sample] = _add_sample_reconstruction(
                sequencer,
                sample,
                prototrack_collections[sample],
                geometry=geometry,
                field=field,
                fit=fit_fn,
                calibrator=calibrator,
                min_measurements=min_measurements,
                measurement_groups=measurement_groups,
                reco_pt_min_gev=reco_pt_min_gev,
                max_holes=max_holes,
                max_outliers=max_outliers,
            )
            writers = _add_matching_writers(
                sequencer,
                sample,
                selections=selections,
                working_points=working_points,
                eta_max=eta_max,
                subregion_volumes=measurement_groups,
                resolution_windows=resolution_windows,
                prefit_pt_table=prefit_pt_table,
                profile_tracks=max_holes is not None or max_outliers is not None,
                pt_min_gev=pt_min_gev,
                reco_pt_min_gev=reco_pt_min_gev,
            )
            perf_writers[sample] = writers

        sequencer.run()

        if 'input' in samples:
            validate_input_counts(predictions_df, counters['input'].raw.by_event, event_id_remap)
        track_stats = collect_track_stats(
            counters,
            particles_dir=particles_dir,
            event_id_remap=event_id_remap,
            num_events=num_events,
            min_measurements=min_measurements,
            measurement_groups=measurement_groups,
        )

    return perf_writers, track_stats, meta, prediction_event_ids


def _add_sample_reconstruction(
    sequencer,
    sample,
    prototracks_key,
    *,
    geometry,
    field,
    fit,
    calibrator,
    min_measurements,
    measurement_groups,
    reco_pt_min_gev=RECO_PT_CUT,
    max_holes=DEFAULT_MAX_HOLES,
    max_outliers=DEFAULT_MAX_OUTLIERS,
) -> SampleCounters:
    """Select and seed prototracks, fit them, and count each retained collection."""
    import acts
    import acts.examples

    from .track_counts import (
        make_fitted_track_counter,
        make_proto_selector,
        make_proto_track_counter,
    )

    u = acts.UnitConstants
    raw_counter = make_proto_track_counter(prototracks_key, {})
    sequencer.addAlgorithm(raw_counter)

    selected_input = f"{sample}_measurement_selected_prototracks"
    sequencer.addAlgorithm(make_proto_selector(prototracks_key, selected_input, min_measurements))

    cfg_p2p = acts.examples.ProtoTracksToParameters.Config()
    cfg_p2p.inputProtoTracks = selected_input
    cfg_p2p.inputSpacePoints = "spacepoints"
    cfg_p2p.outputParameters = f"{sample}_estimatedparameters"
    cfg_p2p.outputProtoTracks = f"{sample}_remaining_prototracks"
    cfg_p2p.outputSeeds = f"{sample}_seeds"
    cfg_p2p.geometry = geometry
    cfg_p2p.magneticField = field
    cfg_p2p.spacePointSelection = acts.examples.SeedSpacePointSelection.InnermostTriplet
    cfg_p2p.minTransverseDistance = SEED_MIN_TRANSVERSE_DISTANCE_MM * u.mm
    sequencer.addAlgorithm(acts.examples.ProtoTracksToParameters(cfg_p2p, acts.logging.WARNING))
    proto_counter = make_proto_track_counter(selected_input, measurement_groups)
    sequencer.addAlgorithm(proto_counter)

    sequencer.addAlgorithm(
        acts.examples.TrackFittingAlgorithm(
            level=acts.logging.WARNING,
            inputMeasurements="measurements",
            inputProtoTracks=f"{sample}_remaining_prototracks",
            inputInitialTrackParameters=f"{sample}_estimatedparameters",
            inputClusters="",
            outputTracks=f"{sample}_kf_tracks",
            pickTrack=-1,
            fit=fit,
            calibrator=calibrator,
        )
    )

    # The fitted collection additionally requires reconstructed pT.
    track_sel_cfg = acts.TrackSelector.Config()
    track_sel_cfg.ptMin = reco_pt_min_gev * u.GeV
    track_sel_cfg.minMeasurements = min_measurements
    if max_holes is not None or max_outliers is not None:
        sequencer.addAlgorithm(
            acts.examples.TrackSelectorAlgorithm(
                level=acts.logging.WARNING,
                inputTracks=f'{sample}_kf_tracks',
                outputTracks=f'{sample}_profile_kf_tracks',
                selectorConfig=track_sel_cfg,
            )
        )
    if max_holes is not None:
        track_sel_cfg.maxHoles = max_holes
    if max_outliers is not None:
        track_sel_cfg.maxOutliers = max_outliers
    trk_sel_algo_cfg = acts.examples.TrackSelectorAlgorithm.Config()
    trk_sel_algo_cfg.inputTracks = f"{sample}_kf_tracks"
    trk_sel_algo_cfg.outputTracks = f"{sample}_selected_kf_tracks"
    trk_sel_algo_cfg.selectorConfig = track_sel_cfg
    sequencer.addAlgorithm(acts.examples.TrackSelectorAlgorithm(trk_sel_algo_cfg, acts.logging.WARNING))
    fitted_counter = make_fitted_track_counter(f"{sample}_selected_kf_tracks")
    sequencer.addAlgorithm(fitted_counter)

    p2t_cfg = acts.examples.ProtoTracksToTracks.Config()
    p2t_cfg.inputProtoTracks = selected_input
    p2t_cfg.inputMeasurements = "measurement_subset"
    p2t_cfg.outputTracks = f"{sample}_proto_tracks_container"
    sequencer.addAlgorithm(acts.examples.ProtoTracksToTracks(p2t_cfg, acts.logging.WARNING))

    return SampleCounters(raw=raw_counter, proto=proto_counter, fitted=fitted_counter)


def _add_matching_writers(
    sequencer,
    sample,
    *,
    selections,
    working_points,
    eta_max,
    subregion_volumes,
    resolution_windows=None,
    profile_tracks=False,
    prefit_pt_table=False,
    pt_min_gev=DEFAULT_PT_MIN_GEV,
    reco_pt_min_gev=RECO_PT_CUT,
):
    """Match each collection once per selection/working point, sharing the fitted tracks."""
    import acts
    import acts.examples

    writers = SampleWriters()
    if profile_tracks:
        tracks = f'{sample}_profile_kf_tracks'
        key = f'{sample}_profile'
        ratio, double = WORKING_POINTS[DEFAULT_WORKING_POINT]
        sequencer.addAlgorithm(
            acts.examples.TrackTruthMatcher(
                level=acts.logging.WARNING,
                inputTracks=tracks,
                inputParticles='selected_particles',
                inputMeasurementParticlesMap='measurement_particles_map',
                outputTrackParticleMatching=f'{key}_track_particle_matching',
                outputParticleTrackMatching=f'{key}_particle_track_matching',
                matchingRatio=ratio,
                doubleMatching=double,
            )
        )
        writers.performance['kf_profile'] = add_performance_writer(
            sequencer,
            tracks=tracks,
            particles='selected_particles',
            matching_key=key,
            eta_max=eta_max,
            subregion_volumes=subregion_volumes,
            pt_min_gev=pt_min_gev,
            reco_pt_min_gev=reco_pt_min_gev,
        )
    selected_subregions = {} if profile_tracks else subregion_volumes
    points = [(None, WORKING_POINTS[DEFAULT_WORKING_POINT]), *(working_points or {}).items()]
    for level, tracks in (("proto", f"{sample}_proto_tracks_container"), ("kf", f"{sample}_selected_kf_tracks")):
        inclusive_writers = {}
        for point, (ratio, double) in points:
            key = f"{sample}_{level}_inclusive" + (f"@{point}" if point else "")
            sequencer.addAlgorithm(
                acts.examples.TrackTruthMatcher(
                    level=acts.logging.WARNING,
                    inputTracks=tracks,
                    inputParticles="particles",
                    inputMeasurementParticlesMap="measurement_particles_map",
                    outputTrackParticleMatching=f"{key}_track_particle_matching",
                    outputParticleTrackMatching=f"{key}_particle_track_matching",
                    matchingRatio=ratio,
                    doubleMatching=double,
                )
            )
            inclusive_writers[point] = add_performance_writer(
                sequencer,
                tracks=tracks,
                particles="particles",
                matching_key=key,
                eta_max=eta_max,
                pt_min_gev=pt_min_gev,
                reco_pt_min_gev=reco_pt_min_gev,
            )
        for selection in selections:
            particles = selected_particles_key(selection)
            for point, (ratio, double) in points:
                name = level_key(level, selection, point)
                key = f"{sample}_{name}"
                sequencer.addAlgorithm(
                    acts.examples.TrackTruthMatcher(
                        level=acts.logging.WARNING,
                        inputTracks=tracks,
                        inputParticles=particles,
                        inputMeasurementParticlesMap="measurement_particles_map",
                        outputTrackParticleMatching=f"{key}_track_particle_matching",
                        outputParticleTrackMatching=f"{key}_particle_track_matching",
                        matchingRatio=ratio,
                        doubleMatching=double,
                    )
                )
                writers.performance[name] = add_performance_writer(
                    sequencer,
                    tracks=tracks,
                    particles=particles,
                    matching_key=key,
                    eta_max=eta_max,
                    subregion_volumes=selected_subregions if level == "kf" and point is None else None,
                    pt_min_gev=pt_min_gev,
                    reco_pt_min_gev=reco_pt_min_gev,
                )
                writers.inclusive[name] = inclusive_writers[point]
                if level == "proto" and prefit_pt_table:
                    writers.prefit_table[name] = add_performance_writer(
                        sequencer,
                        tracks=tracks,
                        particles=particles,
                        matching_key=key,
                        eta_max=eta_max,
                        pt_min_gev=pt_min_gev,
                        reco_pt_min_gev=reco_pt_min_gev,
                        table_pt_axis=True,
                    )
                if level == "kf":
                    writers.performance[level_key("fit", selection, point)] = add_fit_writer(
                        sequencer,
                        tracks=tracks,
                        particles=particles,
                        matching=f"{key}_track_particle_matching",
                        eta_max=eta_max,
                    )
                    if selection == LEGACY_SELECTION and point is None:
                        for window in resolution_windows or {}:
                            window_particles = f'resolution_particles_{window}'
                            writers.resolution_windows[window] = {
                                'performance': add_performance_writer(
                                    sequencer,
                                    tracks=tracks,
                                    particles=window_particles,
                                    matching_key=key,
                                    eta_max=eta_max,
                                    pt_min_gev=pt_min_gev,
                                    reco_pt_min_gev=reco_pt_min_gev,
                                ),
                                'fit': add_fit_writer(
                                    sequencer,
                                    tracks=tracks,
                                    particles=window_particles,
                                    matching=f'{key}_track_particle_matching',
                                    eta_max=eta_max,
                                ),
                            }
    return writers


def dump_eval_histograms(
    predictions_dir: Path | str | None,
    hits_dir: Path | str,
    particles_dir: Path | str,
    geoid_map: Path | str,
    odd_json: Path | str,
    output_pickle: Path | str,
    material_map: Path | str | None = None,
    *,
    num_events: int,
    pt_min_gev: float = DEFAULT_PT_MIN_GEV,
    eta_max: float = DEFAULT_ETA_MAX,
    min_measurements: int = DEFAULT_MIN_MEASUREMENTS,
    bfield_tesla: float = DEFAULT_BFIELD_TESLA,
    tracks_dir: Path | str | None = None,
    event_id_remap: Mapping[int, int] | None = None,
    num_threads: int = 1,
    skip_events: int = 0,
    working_points: Mapping[str, tuple[float, bool]] | None = WORKING_POINTS,
    selections=SELECTIONS,
    samples=None,
    chi2_cut=DEFAULT_CHI2_CUT,
    reco_pt_min_gev=RECO_PT_CUT,
    max_holes=DEFAULT_MAX_HOLES,
    max_outliers=DEFAULT_MAX_OUTLIERS,
    resolution_windows=None,
    prefit_pt_table=False,
) -> Path:
    """Run the ODD chain once over `num_events` events and pickle every ACTS histogram to `output_pickle`.

    Summaries (:func:`tracking_core.summary.summarize`) and the PDF report
    (:func:`tracking_core.report.render_report`) read the pickle without pyacts.

    Denominators (particle selections, one `ParticleSelector` each, identical
    for every sample): `selections` names entries of :data:`SELECTIONS`
    (default all; see :func:`selection_cuts`). `pt_min_gev` and `eta_max` apply
    to every selection, `min_measurements` to the technical one (and to
    reco tracks). Numerator: a track counts for a particle when
    TrackTruthMatcher matches them (default levels: matchingRatio 0.5,
    double matching, the very_loose working point). KF-fitted tracks must
    first pass reco selection (`reco_pt_min_gev`, at least
    `min_measurements` measurements, optional hole/outlier caps). Prototracks require `min_measurements`
    entries before seeding, with no momentum cut.
    Pre-fit matching includes candidates that fail seeding. The KF and diagnostic
    hit-content profiles use the successfully seeded subset (InnermostTriplet,
    10 mm minimum transverse separation).
    Matching-quality profiles use truth eta/pT directly from ACTS.

    `hits_dir`/`particles_dir`/`tracks_dir` are ColliderML object
    directories; `tracks_dir` adds a "reference" sample from the published
    tracks. `geoid_map` is the gen1->gen3 geometry-id CSV; `geoid_map` and
    `material_map` may be `.gz`/`.zst`. `num_threads` is
    `Sequencer.numThreads` (wall time only). `working_points` (default
    WORKING_POINTS; `{}` for the default levels only) adds "proto@<name>" /
    "kf@<name>" levels for every point whose matching differs from the
    default levels'. `event_id_remap`/`skip_events`: see `_run_perf_writers`.

    The bundle also holds `prefit_classification`: matched / duplicate /
    fake prototrack totals per proto level, read from ACTS's native statistics.
    `native_statistics` retains those statistics for every proto/KF level.
    `samples` can select a subset without rerunning the chain. Named
    `resolution_windows` map to truth-pT (min, max) pairs and reuse inclusive
    technical/very-loose matching. Finite residuals and pooled fits are always
    exported; pre-cap detector profiles are added when quality caps are enabled.
    """
    import hashlib
    import math
    import pickle
    import sys

    from . import definitions, eval_helpers

    if num_events < 1 or skip_events < 0:
        raise ValueError("num_events must be positive and skip_events nonnegative.")
    if math.isnan(chi2_cut) or chi2_cut <= 0:
        raise ValueError('Invalid fitter chi2 cut.')
    if any(not math.isfinite(value) or not 0 < value < 100 for value in (pt_min_gev, reco_pt_min_gev)):
        raise ValueError('Truth and reconstructed pT minima must be positive and below 100 GeV for logarithmic axes.')
    if any(value is not None and (value < 0 or int(value) != value) for value in (max_holes, max_outliers)):
        raise ValueError('Hole/outlier caps must be nonnegative integers.')
    for name, (lo, hi) in (resolution_windows or {}).items():
        if not name or not math.isfinite(lo) or not math.isfinite(hi) or not 0 <= lo < hi:
            raise ValueError('Resolution windows require a name and finite 0 <= min < max.')
    positions = range(skip_events, skip_events + num_events)
    evaluated_event_ids = [
        event_id_remap[position] if event_id_remap is not None else position for position in positions
    ]
    names = list(selections)
    if LEGACY_SELECTION not in names:
        names.append(LEGACY_SELECTION)
    cuts = {name: selection_cuts(name, pt_min_gev, eta_max, min_measurements) for name in names}
    perf_writers, track_stats, meta, prediction_event_ids = _run_perf_writers(
        predictions_dir=predictions_dir,
        hits_dir=hits_dir,
        particles_dir=particles_dir,
        geoid_map=geoid_map,
        odd_json=odd_json,
        material_map=material_map,
        num_events=num_events,
        pt_min_gev=pt_min_gev,
        eta_max=eta_max,
        min_measurements=min_measurements,
        bfield_tesla=bfield_tesla,
        tracks_dir=tracks_dir,
        event_id_remap=event_id_remap,
        num_threads=num_threads,
        skip_events=skip_events,
        working_points=extra_working_points(working_points),
        selections=cuts,
        samples=samples,
        chi2_cut=chi2_cut,
        reco_pt_min_gev=reco_pt_min_gev,
        max_holes=max_holes,
        max_outliers=max_outliers,
        resolution_windows=resolution_windows,
        prefit_pt_table=prefit_pt_table,
    )

    inclusive_native_statistics = collect_inclusive_statistics(perf_writers)
    hists = collect_histograms(perf_writers)
    native_statistics = collect_statistics(perf_writers)
    pooled, window_results = collect_resolutions(perf_writers, native_statistics, hists)
    prefit_classification = {
        sample: {
            level: classification_from_stats(stats, track_stats[sample]["prototracks"])
            for level, stats in sample_stats.items()
            if split_level(level)[0] == "proto"
        }
        for sample, sample_stats in native_statistics.items()
    }

    prediction_hashes = {}
    if 'input' in perf_writers and predictions_dir is not None:
        for name in ('meta.json', 'predictions.parquet'):
            path = Path(predictions_dir) / name
            if path.is_file():
                with path.open('rb') as stream:
                    prediction_hashes[name] = hashlib.file_digest(stream, 'sha256').hexdigest()

    bundle = {
        "meta": {
            "implementation": meta.implementation,
            "run_id": meta.run_id,
            "wrote_at": meta.wrote_at,
            "config": meta.config,
        },
        "eval_kwargs": dict(
            num_events=num_events,
            pt_min_gev=pt_min_gev,
            eta_max=eta_max,
            min_measurements=min_measurements,
        ),
        "samples": list(perf_writers),
        "selections": cuts,
        "default_selection": DEFAULT_SELECTION if DEFAULT_SELECTION in cuts else LEGACY_SELECTION,
        "provenance": {
            "version": 1,
            "quality_coordinates": "truth",
            "fake_rate_matching": "all_particles",
            **{
                key: str(Path(value).resolve()) if value is not None else None
                for key, value in {
                    "hits_dir": hits_dir,
                    "particles_dir": particles_dir,
                    "tracks_dir": tracks_dir,
                    "geoid_map": geoid_map,
                    "odd_json": odd_json,
                    "material_map": material_map,
                }.items()
            },
            "bfield_tesla": bfield_tesla,
            "skip_events": skip_events,
            "event_id_remap": sorted((event_id_remap or {}).items()),
            "prediction_event_ids": prediction_event_ids,
            'reco_pt_cut': reco_pt_min_gev,
            'fitter': dict(chi2Cut=chi2_cut),
            'pyacts': getattr(sys.modules.get('acts'), '__version__', None),
            'configuration_hashes': {
                name: hashlib.sha256(Path(path).read_bytes()).hexdigest()
                for name, path in {
                    '--geoid-map': geoid_map,
                    '--odd-json': odd_json,
                    '--material-map': material_map,
                }.items()
                if path is not None and Path(path).is_file()
            },
            'source_hashes': {
                Path(module.__file__).name: hashlib.sha256(Path(module.__file__).read_bytes()).hexdigest()
                for module in (sys.modules[__name__], definitions, eval_helpers)
            },
            'fit_selection': dict(
                pt_min=reco_pt_min_gev,
                min_measurements=min_measurements,
                max_holes=max_holes,
                max_outliers=max_outliers,
            ),
            'profile_selection': dict(
                pt_min=reco_pt_min_gev, min_measurements=min_measurements, max_holes=None, max_outliers=None
            ),
            'resolution_fit': dict(
                iterations=RESOLUTION_FIT_ITERATIONS,
                nsigma=RESOLUTION_FIT_NSIGMA,
                min_entries=RESOLUTION_FIT_MIN_ENTRIES,
                pooled_min_entries=POOLED_MIN_ENTRIES,
                denominator='native_matched_tracks',
            ),
            'resolution_windows': dict(resolution_windows or {}),
            "proto_seed_selection": {
                "algorithm": "InnermostTriplet",
                "min_transverse_distance_mm": SEED_MIN_TRANSVERSE_DISTANCE_MM,
                "shared_with_kf": False,
                "required_for_prefit": False,
                "min_measurements": min_measurements,
            },
            "truth_matching_ratio": TRUTH_MATCHING_RATIO,
            "working_points": {name: list(value) for name, value in (working_points or {}).items()},
            "default_working_point": DEFAULT_WORKING_POINT,
            'default_matching': WORKING_POINTS[DEFAULT_WORKING_POINT],
            "prompt_vertex_mm": {"rho_max": PROMPT_RHO_MAX_MM, "abs_z_max": PROMPT_ABS_Z_MAX_MM},
            "hard_scatter_vertex_id": HARD_SCATTER_VERTEX_ID,
            "keep_particles_without_hits": False,
            "evaluated_event_ids": evaluated_event_ids,
        },
        'levels': level_working_points(next(iter(hists.values()))),
        'prediction_hashes': prediction_hashes,
        'pooled': pooled,
        'resolution_windows': window_results,
        "inclusive_native_statistics": inclusive_native_statistics,
        "track_stats": track_stats,
        "prefit_classification": prefit_classification,
        "native_statistics": native_statistics,
        "hists": hists,
    }

    output_pickle = Path(output_pickle)
    output_pickle.parent.mkdir(parents=True, exist_ok=True)
    with open(output_pickle, "wb") as f:
        pickle.dump(bundle, f)
    return output_pickle
