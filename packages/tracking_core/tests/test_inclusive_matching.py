"""Target metrics and inclusive fake rates must retain distinct matching populations."""

from types import SimpleNamespace

import pytest
from tracking_core import eval_helpers, histogram_counts


def inclusive_stats():
    return dict(
        nTotalTracks=7,
        nTotalMatchedTracks=4,
        nTotalDuplicateTracks=1,
        nTotalFakeTracks=3,
        nTotalUnmatchedTracks=0,
        nTotalQualityTracks=4,
        meanPurity=0.9,
        meanCompleteness=0.8,
    )


def test_inclusive_association_assertion():
    assert histogram_counts.inclusive_fake_counts(inclusive_stats()) == {"accepted": 3, "total": 7}
    with pytest.raises(AssertionError, match="associated.*all tracks"):
        histogram_counts.inclusive_fake_counts(
            inclusive_stats() | {"nTotalMatchedTracks": 3, "nTotalUnmatchedTracks": 1}
        )


@pytest.mark.parametrize("level", ["proto", "kf"])
def test_summary_uses_inclusive_fakes_but_target_efficiency_and_duplicates(level):
    from test_native_stats import stats
    from test_summary import bundle
    from tracking_core.summary import rates, summarize

    data = bundle()
    data["native_statistics"] = {"input": {level: stats()}}
    data["inclusive_native_statistics"] = {"input": {level: inclusive_stats()}}
    if level == "proto":
        data["prefit_classification"]["input"][level] = histogram_counts.classification_from_stats(stats(), 7)
    result = summarize(data)
    assert rates(result, level, selection="technical") == {
        "efficiency": {"accepted": 2, "total": 5},
        "fake_rate": {"accepted": 3, "total": 7},
        "duplicate_rate": {"accepted": 1, "total": 5},
    }
    assert result["native_statistics"]["input"][level] == stats()


def test_histograms_only_replace_reco_fake_ratios(monkeypatch):
    monkeypatch.setattr(eval_helpers, "_to_bh", lambda value: value)
    target = {
        "trackeff_vs_eta": "target efficiency",
        "duplicationRatio_vs_phi": "target duplicates",
        "nFakeTracks_vs_eta": "target multiplicity",
        "fakeRatio_vs_phi": "target fakes",
    }
    inclusive = {"fakeRatio_vs_phi": "inclusive fakes", "trackeff_vs_eta": "inclusive efficiency"}
    writers = eval_helpers.SampleWriters(
        performance={"kf": SimpleNamespace(histograms=lambda: target)},
        inclusive={"kf": SimpleNamespace(histograms=lambda: inclusive)},
    )
    hists = eval_helpers.collect_histograms({"input": writers})["input"]["kf"]
    assert hists == target | {"fakeRatio_vs_phi": "inclusive fakes"}


def test_inclusive_writer_checks_population_and_association():
    from test_native_stats import stats

    target = SimpleNamespace(stats=stats)
    values = inclusive_stats()
    writers = eval_helpers.SampleWriters(
        performance={"kf": target}, inclusive={"kf": SimpleNamespace(stats=lambda: values)}
    )
    assert eval_helpers.collect_inclusive_statistics({"input": writers})["input"]["kf"] == values
    values["nTotalTracks"] = 8
    with pytest.raises(AssertionError):
        eval_helpers.collect_inclusive_statistics({"input": writers})


@pytest.mark.parametrize("missing_truth", [False, True])
def test_native_target_and_inclusive_matching(tmp_path, missing_truth):
    acts = pytest.importorskip("acts")
    ex = pytest.importorskip("acts.examples")
    from tracking_core.eval import _add_matching_writers

    class Source(ex.IAlgorithm):
        def __init__(self):
            super().__init__("Source", acts.logging.WARNING)
            self.handles = []
            for kind, name in (
                (ex.ProtoTrackContainer, "protos"),
                (ex.MeasurementSubset, "measurement_subset"),
                (ex.SimParticleContainer, "particles"),
                (ex.SimParticleContainer, "selected_particles"),
                (ex.SimParticleContainer, "selected_particles_physics"),
                (ex.MeasurementParticlesMap, "measurement_particles_map"),
                (ex.ParticleMeasurementsMap, "particle_measurements_map"),
            ):
                handle = ex.WriteDataHandle(self, kind, name)
                handle.initialize(name)
                self.handles.append(handle)

        def execute(self, ctx):
            particles, selected, physics = (ex.SimParticleContainer() for _ in range(3))
            mapping, measurements = ex.MeasurementParticlesMap(), ex.MeasurementContainer()
            for index in range(4):
                barcode = ex.SimBarcode()
                barcode.vertexPrimary, barcode.particle = 1, index + 1
                particle = ex.SimParticle(barcode, acts.PdgParticle.eMuon)
                particle.direction, particle.absoluteMomentum = acts.Vector3(1, 0, 0), 10
                particles.insert(particle)
                if index == 0:
                    selected.insert(particle)
                    physics.insert(particle)
                for hit in range(4):
                    measurements.emplaceMeasurement(acts.GeometryIdentifier(volume=10), [0], [0.0], [1.0])
                    mapping.insert(4 * index + hit, particle.particleId)
            # The mixed track's contributors are all outside the target selection.
            protos = [ex.ProtoTrack([0, 1, 2, 3]), ex.ProtoTrack([4, 8, 12])]
            if missing_truth:
                measurements.emplaceMeasurement(acts.GeometryIdentifier(volume=10), [0], [0.0], [1.0])
                protos.append(ex.ProtoTrack([16]))
            self.measurements = measurements
            subset = ex.MeasurementSubset(measurements, list(range(len(measurements))))
            values = (ex.ProtoTrackContainer(protos), subset, particles, selected, physics, mapping, mapping.invert())
            for handle, value in zip(self.handles, values, strict=True):
                handle(ctx, value)
            return ex.ProcessCode.SUCCESS

    seq = ex.Sequencer(events=1, numThreads=1, logLevel=acts.logging.WARNING, outputDir=str(tmp_path))
    seq.addAlgorithm(Source())
    for key in ("input_proto_tracks_container", "input_selected_kf_tracks"):
        seq.addAlgorithm(
            ex.ProtoTracksToTracks(
                level=acts.logging.WARNING,
                inputProtoTracks="protos",
                inputMeasurements="measurement_subset",
                outputTracks=key,
            )
        )
    writers = _add_matching_writers(
        seq, "input", selections=("technical", "physics"), working_points={}, eta_max=3, subregion_volumes={}
    )
    assert writers.inclusive["proto"] is writers.inclusive["proto[physics]"]
    assert writers.inclusive["kf"] is writers.inclusive["kf[physics]"]
    seq.run()
    if missing_truth:
        with pytest.raises(AssertionError, match="associated.*all tracks"):
            eval_helpers.collect_inclusive_statistics({"input": writers})
        return
    target = eval_helpers.collect_statistics({"input": writers})["input"]
    inclusive = eval_helpers.collect_inclusive_statistics({"input": writers})["input"]
    for level in inclusive:
        assert target[level]["nTotalFakeTracks"] == 0
        assert target[level]["nTotalUnmatchedTracks"] == 1
        assert target[level]["nTotalMatchedParticles"] == 1
        assert inclusive[level]["nTotalFakeTracks"] == 1
        assert inclusive[level]["nTotalUnmatchedTracks"] == 0
        assert inclusive[level]["nTotalTracks"] == 2
