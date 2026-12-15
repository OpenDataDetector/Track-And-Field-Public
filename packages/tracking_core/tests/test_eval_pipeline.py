"""Characterize evaluation wiring and result guards without running detector reconstruction."""

import copy
import sys
from types import ModuleType, SimpleNamespace

import polars as pl
import pytest
from tracking_core import colliderml_readers, track_counts
from tracking_core import eval as evaluation
from tracking_core.schema import RunMeta


@pytest.fixture
def pipeline(monkeypatch):
    algorithms, writers, counters = [], [], {}
    residuals = ("d0", "z0", "phi", "theta", "qop", "qopt", "qopt_rel")

    def config():
        return SimpleNamespace(
            trackQualityPlotToolConfig=SimpleNamespace(varBinning={}),
            trackSummaryPlotToolConfig=SimpleNamespace(varBinning={}),
            resPlotToolConfig=SimpleNamespace(
                varBinning={f"Residual_{name}": SimpleNamespace(label=name) for name in residuals}
            ),
        )

    def component(name):
        def make(cfg=None, *args, **kwargs):
            return SimpleNamespace(kind=name, config=copy.deepcopy(cfg or SimpleNamespace(**kwargs)))

        make.Config = config
        return make

    acts = ModuleType("acts")
    ex = ModuleType("acts.examples")
    scipy = ModuleType("acts.examples.scipy")
    dataset = ModuleType("acts.examples.dataset")
    acts.examples = ex
    ex.scipy = scipy
    for module in (acts, ex, scipy, dataset):
        monkeypatch.setitem(sys.modules, module.__name__, module)
    acts.logging = SimpleNamespace(WARNING=1)
    acts.UnitConstants = SimpleNamespace(GeV=1, mm=1, T=1)
    acts.Vector3 = lambda *args: args
    acts.ConstantBField = lambda value: value
    acts.GeometryIdentifier = SimpleNamespace
    acts.Axis = SimpleNamespace(regular=lambda *args: args, variable=lambda *args: args)
    acts.TrackSelector = component("TrackSelector")
    for name in (
        "ParticleSelector",
        "SpacePointMaker",
        "TruthTrackFinder",
        "TracksToTrajectories",
        "TrajectoriesToProtoTracks",
        "ProtoTracksToParameters",
        "ProtoTracksToTracks",
        "TrackFittingAlgorithm",
        "TrackSelectorAlgorithm",
        "TrackTruthMatcher",
        "PythonPatternRecognitionPerformanceWriter",
        "PythonTrackFitterPerformanceWriter",
    ):
        setattr(ex, name, component(name))
    ex.SeedSpacePointSelection = SimpleNamespace(InnermostTriplet="InnermostTriplet")
    ex.FreeToBoundCorrection = lambda value: value
    ex.makeKalmanFitterFunction = lambda *args, **kwargs: "fit"
    ex.makePassThroughCalibrator = lambda: "calibrator"
    scipy.makeScipyHistogramFitFunction = lambda: "histogram_fit"
    dataset.addColliderML = lambda *args, **kwargs: None
    state = SimpleNamespace(algorithms=algorithms, writers=writers, counters=counters, runs=0, before_run=lambda: None)

    def run():
        state.runs += 1
        state.before_run()

    def sequencer(**kwargs):
        state.sequencer_options = kwargs
        return SimpleNamespace(addAlgorithm=algorithms.append, addWriter=writers.append, run=run)

    ex.Sequencer = sequencer
    monkeypatch.setattr(colliderml_readers, "load_tracking_geometry_from_json", lambda *a, **k: "geometry")

    def volumes(path, *, include_innermost_pixel=False):
        return {"pixel": {9, 10}, **({"innermost_pixel": {9}} if include_innermost_pixel else {})}

    monkeypatch.setattr(colliderml_readers, "detector_subregion_volumes", volumes)
    monkeypatch.setattr(
        colliderml_readers, "make_prediction_reader", lambda *a: SimpleNamespace(kind="PredictionReader")
    )
    predictions = pl.DataFrame({"event_id": [40, 40, 75], "predicted_track_id": [0, 0, -1]})
    monkeypatch.setattr(evaluation, "read_predictions", lambda path: (predictions, RunMeta("r", "test", {}, "today")))

    def proto_counter(key, groups):
        counter = SimpleNamespace(by_event={2: (1, 2), 3: (0, 0)}, measurement_histograms=lambda: {"total": {2: 1}})
        counters[key] = counter
        return counter

    def fitted_counter(key):
        counters[key] = SimpleNamespace(by_event={2: 1, 3: 0})
        return counters[key]

    monkeypatch.setattr(track_counts, "make_proto_track_counter", proto_counter)
    monkeypatch.setattr(track_counts, "make_fitted_track_counter", fitted_counter)
    monkeypatch.setattr(track_counts, "make_proto_selector", lambda *args: SimpleNamespace(kind="ProtoSelector"))
    monkeypatch.setattr(track_counts, "read_pileup_counts", lambda *args: {40: 10, 75: 20})
    state.evaluate = lambda pt_min_gev=1, **kwargs: evaluation._run_perf_writers(
        predictions_dir="predictions",
        hits_dir="hits",
        particles_dir="particles",
        geoid_map="map.csv",
        odd_json="odd.json",
        material_map=None,
        num_events=2,
        skip_events=2,
        num_threads=3,
        event_id_remap={2: 40, 3: 75},
        pt_min_gev=pt_min_gev,
        eta_max=3,
        min_measurements=2,
        bfield_tesla=3,
        working_points=evaluation.extra_working_points(evaluation.WORKING_POINTS),
        **kwargs,
    )
    return state


@pytest.mark.parametrize("reference", [False, True])
def test_pipeline_matches_every_selection_and_point_once(pipeline, reference):
    writers, stats, _, event_ids = pipeline.evaluate(tracks_dir="tracks" if reference else None)
    samples = ["truth", "input", *(["reference"] if reference else [])]
    assert list(stats) == samples
    assert event_ids == [40, 75]
    assert pipeline.runs == 1
    assert {k: pipeline.sequencer_options[k] for k in ("events", "skip", "numThreads")} == {
        "events": 2,
        "skip": 2,
        "numThreads": 3,
    }
    matchers = [a.config for a in pipeline.algorithms if getattr(a, "kind", None) == "TrackTruthMatcher"]
    assert len(matchers) == len(samples) * (2 * (3 + 1) * 4 + 1)
    assert len({m.outputTrackParticleMatching for m in matchers}) == len(matchers)
    for sample in samples:
        (profile,) = [
            m for m in matchers if m.outputTrackParticleMatching == f'{sample}_profile_track_particle_matching'
        ]
        assert profile.inputTracks == f'{sample}_profile_kf_tracks'
        assert (profile.matchingRatio, profile.doubleMatching) == (0.5, True)
        for level, collection in (("proto", "proto_tracks_container"), ("kf", "selected_kf_tracks")):
            for point, (ratio, double) in evaluation.WORKING_POINTS.items():
                suffix = None if point == "very_loose" else point
                key = f"{sample}_{level}_inclusive" + (f"@{suffix}" if suffix else "")
                (matcher,) = [m for m in matchers if m.outputTrackParticleMatching == f"{key}_track_particle_matching"]
                assert matcher.inputParticles == "particles"
                assert matcher.inputTracks == f"{sample}_{collection}"
                assert (matcher.matchingRatio, matcher.doubleMatching) == (ratio, double)
                shared = [
                    writers[sample].inclusive[evaluation.level_key(level, selection, suffix)]
                    for selection in evaluation.SELECTIONS
                ]
                assert all(writer is shared[0] for writer in shared)
            for selection in evaluation.SELECTIONS:
                for point, (ratio, double) in evaluation.WORKING_POINTS.items():
                    suffix = None if point == "very_loose" else point
                    name = evaluation.level_key(level, selection, suffix)
                    key = f"{sample}_{name}_track_particle_matching"
                    (matcher,) = [m for m in matchers if m.outputTrackParticleMatching == key]
                    assert matcher.inputTracks == f"{sample}_{collection}"
                    assert matcher.inputParticles == evaluation.selected_particles_key(selection)
                    assert (matcher.matchingRatio, matcher.doubleMatching) == (ratio, double)
                    matched_writers = [
                        w.config
                        for w in pipeline.writers
                        if getattr(w.config, "inputTrackParticleMatching", None) == key
                    ]
                    assert len(matched_writers) == (2 if level == "kf" else 1)
                    if level == "proto" and suffix is None:
                        assert {w.inputTracks for w in matched_writers} == {
                            f"{sample}_proto_tracks_container",
                        }
                    if level == "kf":
                        assert all(
                            w.inputParticles == evaluation.selected_particles_key(selection) for w in matched_writers
                        )
        assert stats[sample]["prototracks_per_event"] == 0.5
        assert stats[sample]["per_event"] == [
            {"event_id": 40, "n_prototracks": 1, "n_selected_fitted_tracks": 1, "n_pileup": 10},
            {"event_id": 75, "n_prototracks": 0, "n_selected_fitted_tracks": 0, "n_pileup": 20},
        ]


def test_seed_failure_keeps_measurement_selected_candidate(pipeline):
    def fail_seed():
        pipeline.counters["input_selected_kf_tracks"].by_event[2] = 0

    pipeline.before_run = fail_seed
    _, stats, _, _ = pipeline.evaluate()
    assert stats["input"]["prototracks"] == 1
    assert stats["input"]["selected_fitted_tracks_per_event"] == 0


def test_default_matchers_use_complete_working_point(pipeline, monkeypatch):
    from tracking_core.definitions import DEFAULT_WORKING_POINT, WORKING_POINTS

    monkeypatch.setitem(WORKING_POINTS, DEFAULT_WORKING_POINT, (0.6, False))
    pipeline.evaluate()
    defaults = [
        algorithm.config
        for algorithm in pipeline.algorithms
        if getattr(algorithm, "kind", None) == "TrackTruthMatcher"
        and "@" not in algorithm.config.outputTrackParticleMatching
    ]
    assert len(defaults) == 18
    assert {(config.matchingRatio, config.doubleMatching) for config in defaults} == {(0.6, False)}


@pytest.mark.parametrize('sample', ['input', 'reference'])
def test_one_chain_produces_windows_profiles_and_selected_tracks(pipeline, monkeypatch, sample):
    import acts.examples as ex

    fitted_options = {}
    monkeypatch.setattr(ex, 'makeKalmanFitterFunction', lambda *args, **kwargs: fitted_options.update(kwargs))
    writers, stats, _, _ = pipeline.evaluate(
        samples=(sample,),
        tracks_dir='tracks' if sample == 'reference' else None,
        chi2_cut=123,
        reco_pt_min_gev=0.9,
        max_holes=2,
        max_outliers=1,
        resolution_windows={'low': (1, 2), 'high': (5, 15)},
    )
    assert pipeline.runs == 1
    assert list(writers) == list(stats) == [sample]
    assert fitted_options['chi2Cut'] == 123
    algorithms = [a for a in pipeline.algorithms if hasattr(a, 'kind')]
    assert sum(a.kind == 'TrackFittingAlgorithm' for a in algorithms) == 1
    assert not any(a.kind == 'TruthTrackFinder' for a in algorithms)
    assert any(a.kind == 'PredictionReader' for a in algorithms) == (sample == 'input')
    selectors = [a.config for a in algorithms if a.kind == 'TrackSelectorAlgorithm']
    final = next(c for c in selectors if c.outputTracks == sample + '_selected_kf_tracks')
    assert final.selectorConfig.ptMin == 0.9
    assert final.selectorConfig.maxHoles == 2 and final.selectorConfig.maxOutliers == 1
    profile = next(c for c in selectors if c.outputTracks == sample + '_profile_kf_tracks')
    assert profile.selectorConfig.ptMin == 0.9
    assert not hasattr(profile.selectorConfig, 'maxHoles')
    assert 'kf_profile' in writers[sample].performance
    assert set(writers[sample].resolution_windows) == {'low', 'high'}
    for point in ('loose', 'tight', 'perfect'):
        matching = f'{sample}_kf@{point}_track_particle_matching'
        matcher = next(
            a.config
            for a in algorithms
            if a.kind == 'TrackTruthMatcher' and a.config.outputTrackParticleMatching == matching
        )
        assert matcher.inputParticles == 'selected_particles'
        assert writers[sample].performance[f'kf@{point}'].config.inputParticles == 'selected_particles'
        assert writers[sample].performance[f'fit@{point}'].config.inputParticles == 'selected_particles'
    for window in writers[sample].resolution_windows.values():
        assert window['fit'].config.inputTracks == sample + '_selected_kf_tracks'
        # Reuse inclusive matching so duplicate classification cannot change at a window boundary.
        assert window['fit'].config.inputTrackParticleMatching == sample + '_kf_track_particle_matching'


def test_reference_only_does_not_read_predictions(pipeline, monkeypatch):
    monkeypatch.setattr(evaluation, 'read_predictions', lambda _: pytest.fail('read unused predictions'))
    pipeline.evaluate(samples=('reference',), tracks_dir='tracks')


def test_reconstruction_seeds_only_the_fit(pipeline):
    pipeline.evaluate()
    configs = [(a.kind, a.config) for a in pipeline.algorithms if hasattr(a, "config")]
    for sample in ("truth", "input"):
        stages = [
            (name, cfg)
            for name, cfg in configs
            if str(getattr(cfg, "outputTracks", getattr(cfg, "outputProtoTracks", ""))).startswith(sample)
        ]
        assert [name for name, _ in stages if name != "TruthTrackFinder"] == [
            "ProtoTracksToParameters",
            "TrackFittingAlgorithm",
            "TrackSelectorAlgorithm",
            "TrackSelectorAlgorithm",
            "ProtoTracksToTracks",
        ]
        (seed,) = [cfg for name, cfg in stages if name == "ProtoTracksToParameters"]
        (fit,) = [cfg for name, cfg in stages if name == "TrackFittingAlgorithm"]
        profile, selected = [cfg for name, cfg in stages if name == "TrackSelectorAlgorithm"]
        (proto,) = [cfg for name, cfg in stages if name == "ProtoTracksToTracks"]
        assert seed.inputProtoTracks == f"{sample}_measurement_selected_prototracks"
        assert seed.minTransverseDistance == 10
        assert seed.spacePointSelection == "InnermostTriplet"
        assert proto.inputProtoTracks == seed.inputProtoTracks
        assert fit.inputProtoTracks == seed.outputProtoTracks
        assert fit.inputInitialTrackParameters == seed.outputParameters
        assert not hasattr(proto, "inputTrackParameters")
        assert selected.inputTracks == fit.outputTracks
        assert selected.selectorConfig.ptMin == 0.9
        assert selected.selectorConfig.maxHoles == selected.selectorConfig.maxOutliers == 2
        assert profile.selectorConfig.ptMin == 0.9
        assert not hasattr(profile.selectorConfig, 'maxHoles')
        assert not hasattr(profile.selectorConfig, 'maxOutliers')
        assert selected.selectorConfig.minMeasurements == 2


@pytest.mark.parametrize(
    'cuts', [{}, {'pt_min_gev': 1.2, 'reco_pt_min_gev': 0.8}, {'max_holes': None, 'max_outliers': None}]
)
def test_writer_axes_and_subdetector_summaries(pipeline, cuts):
    import numpy as np

    pipeline.evaluate(**cuts)
    truth_min, reco_min = cuts.get('pt_min_gev', 1), cuts.get('reco_pt_min_gev', 0.9)
    for writer in pipeline.writers:
        cfg = writer.config
        if writer.kind != "PythonPatternRecognitionPerformanceWriter":
            continue
        assert cfg.trackQualityPlotToolConfig.varBinning["Eta"][:3] == (30, -3, 3)
        assert cfg.trackQualityPlotToolConfig.varBinning["Eta"][3] == r"Truth $\eta$"
        edges, _ = cfg.trackQualityPlotToolConfig.varBinning["Pt"]
        assert (len(edges), edges[0], edges[-1]) == pytest.approx((41, truth_min, 100))
        np.testing.assert_allclose(edges, np.geomspace(truth_min, 100, 41))
        default_kf = (
            "_selected_kf_tracks" in cfg.inputTracks
            and "@" not in cfg.inputTrackParticleMatching
            and cfg.inputParticles != "particles"
        ) or "_profile_kf_tracks" in cfg.inputTracks
        assert hasattr(cfg, "subDetectorTrackSummaryVolumes") == default_kf
        if default_kf:
            uncapped = cuts.get('max_holes', 2) is None and cuts.get('max_outliers', 2) is None
            regions = {"pixel": {9, 10}, "innermost_pixel": {9}}
            collect_regions = uncapped or "_profile_kf_tracks" in cfg.inputTracks
            assert cfg.subDetectorTrackSummaryVolumes == (regions if collect_regions else {})
            np.testing.assert_allclose(
                cfg.trackSummaryPlotToolConfig.varBinning['Pt'][0], np.geomspace(reco_min, 100, 41)
            )
            assert cfg.trackSummaryPlotToolConfig.varBinning["Eta"][:3] == (30, -3, 3)


def test_resolution_binning_preserves_fitter_and_other_axes(pipeline):
    from tracking_core.eval_helpers import add_fit_writer

    writer = add_fit_writer(
        SimpleNamespace(addWriter=pipeline.writers.append),
        tracks="kf",
        particles="particles",
        matching="matching",
        eta_max=3,
    )
    cfg = writer.config
    import numpy as np

    assert cfg.fitFunction == 'histogram_fit'
    assert (cfg.fitIterations, cfg.fitSigmaRange, cfg.fitMinEntries) == (3, 3, 10)
    assert cfg.resPlotToolConfig.varBinning['Eta'] == (30, -3, 3, '#eta')
    for name, (bins, lo, hi) in {
        'd0': (800, -2, 2),
        'z0': (1200, -3, 3),
        'phi': (400, -0.05, 0.05),
        'theta': (400, -0.02, 0.02),
        'qop': (400, -0.05, 0.05),
        'qopt': (400, -1.5, 1.5),
        'qopt_rel': (400, -0.3, 0.3),
    }.items():
        edges, label = cfg.resPlotToolConfig.varBinning['Residual_' + name]
        assert label == name and len(edges) == bins + 1
        np.testing.assert_array_equal(edges, np.linspace(lo, hi, bins + 1))


def test_native_writer_construction():
    """Exercise the actual pybind config setters and writer constructors, without a detector run."""
    pytest.importorskip("acts.examples")
    pytest.importorskip("scipy")
    from tracking_core.eval_helpers import add_fit_writer, add_performance_writer

    writers = []
    sequencer = SimpleNamespace(addWriter=writers.append)
    for tracks, volumes in (("proto", None), ("seed", None), ("kf", {"pixel": {9, 10}})):
        add_performance_writer(
            sequencer,
            tracks=tracks,
            particles="particles",
            matching_key="matching",
            eta_max=3,
            subregion_volumes=volumes,
        )
    add_fit_writer(sequencer, tracks="kf", particles="particles", matching="matching", eta_max=3)
    assert len(writers) == 4


def test_shared_fitter_preserves_default_and_validates_override(monkeypatch):
    examples = pytest.importorskip('acts.examples')
    from tracking_core.eval import make_kalman_fitter

    monkeypatch.setattr(examples, 'makeKalmanFitterFunction', lambda *args, **kwargs: kwargs)
    assert make_kalman_fitter(None, None)['chi2Cut'] == 100
    assert make_kalman_fitter(None, None, chi2_cut=50)['chi2Cut'] == 50
    for invalid in (0, -1, float('nan')):
        with pytest.raises(ValueError):
            make_kalman_fitter(None, None, chi2_cut=invalid)


@pytest.mark.parametrize(
    "failure,message",
    [
        ("predictions", "result discarded"),
        ("fitted_events", "Prototrack and fitted counters recorded different events"),
        ("missing_event", "Expected 2 events"),
        ("measurement_count", "Pre-fit and measurement-selected counts disagree"),
    ],
)
def test_pipeline_rejects_inconsistent_counts(pipeline, failure, message):
    def corrupt():
        counters = pipeline.counters
        if failure == "predictions":
            counters["prototracks"].by_event[2] = (2, 2)
        elif failure == "fitted_events":
            del counters["input_selected_kf_tracks"].by_event[3]
        elif failure == "missing_event":
            del counters["input_measurement_selected_prototracks"].by_event[3]
            del counters["input_selected_kf_tracks"].by_event[3]
        elif failure == "measurement_count":
            counters["input_measurement_selected_prototracks"].by_event[2] = (0, 0)

    pipeline.before_run = corrupt
    with pytest.raises((RuntimeError, ValueError), match=message):
        pipeline.evaluate()
