"""Check the wheel's unfitted-track statistics and truth-kinematic profiles."""

import pytest


@pytest.mark.parametrize("pt", [10, 150])
def test_native_unfitted_performance(tmp_path, pt):
    acts = pytest.importorskip("acts")
    ex = pytest.importorskip("acts.examples")
    bh = pytest.importorskip("boost_histogram")
    from tracking_core.eval_helpers import add_performance_writer

    class Source(ex.IAlgorithm):
        def __init__(self):
            super().__init__("Source", acts.logging.WARNING)
            self.handles = []
            for kind, name in (
                (ex.ProtoTrackContainer, "protos"),
                (ex.MeasurementSubset, "measurement_subset"),
                (ex.SimParticleContainer, "particles"),
                (ex.MeasurementParticlesMap, "measurement_particles_map"),
                (ex.ParticleMeasurementsMap, "particle_measurements_map"),
            ):
                handle = ex.WriteDataHandle(self, kind, name)
                handle.initialize(name)
                self.handles.append(handle)

        def execute(self, ctx):
            particles = ex.SimParticleContainer()
            mapping = ex.MeasurementParticlesMap()
            measurements = ex.MeasurementContainer()
            for index in range(4):
                barcode = ex.SimBarcode()
                barcode.vertexPrimary = 1
                barcode.particle = index + 1
                particle = ex.SimParticle(barcode, acts.PdgParticle.eMuon)
                particle.direction = acts.Vector3(1, 0, 0)
                particle.absoluteMomentum = pt
                particles.insert(particle)
                for hit in range(4):
                    measurements.emplaceMeasurement(acts.GeometryIdentifier(volume=10), [0], [0.0], [1.0])
                    mapping.insert(4 * index + hit, particle.particleId)
            # Two good tracks for particle 1 (one duplicate); a low-purity fake;
            # one track with no selected truth association. No reference surfaces.
            protos = ex.ProtoTrackContainer(
                [
                    ex.ProtoTrack([0, 1, 2, 3]),
                    ex.ProtoTrack([0, 1, 2]),
                    ex.ProtoTrack([4, 8, 12]),
                    ex.ProtoTrack([16]),
                ]
            )
            measurements.emplaceMeasurement(acts.GeometryIdentifier(volume=10), [0], [0.0], [1.0])
            self.measurements = measurements
            subset = ex.MeasurementSubset(measurements, list(range(len(measurements))))
            for handle, value in zip(self.handles, (protos, subset, particles, mapping, mapping.invert()), strict=True):
                handle(ctx, value)
            return ex.ProcessCode.SUCCESS

    sequencer = ex.Sequencer(events=1, numThreads=1, logLevel=acts.logging.WARNING, outputDir=str(tmp_path))
    sequencer.addAlgorithm(Source())
    sequencer.addAlgorithm(
        ex.ProtoTracksToTracks(
            level=acts.logging.WARNING,
            inputProtoTracks="protos",
            inputMeasurements="measurement_subset",
            outputTracks="tracks",
        )
    )
    sequencer.addAlgorithm(
        ex.TrackTruthMatcher(
            level=acts.logging.WARNING,
            inputTracks="tracks",
            inputParticles="particles",
            inputMeasurementParticlesMap="measurement_particles_map",
            outputTrackParticleMatching="matching_track_particle_matching",
            outputParticleTrackMatching="matching_particle_track_matching",
            matchingRatio=0.5,
            doubleMatching=True,
        )
    )
    writer = add_performance_writer(
        sequencer, tracks="tracks", particles="particles", matching_key="matching", eta_max=3, table_pt_axis=True
    )
    sequencer.run()
    stats = writer.stats()
    efficiency = writer.histograms()["trackeff_vs_pT"]
    accepted, total = bh.Histogram(efficiency.accepted), bh.Histogram(efficiency.total)
    duplicates = bh.Histogram(writer.histograms()["nDuplicated_vs_pT"])
    assert list(accepted.axes[0].edges) == [1, 2, 5, 10, 15, 20, 50]
    from tracking_core.report import _prefit_table_rows

    rows = _prefit_table_rows(
        dict(table_trackeff_vs_pT=dict(accepted=accepted, total=total), table_nDuplicated_vs_pT=duplicates)
    )
    assert rows[0] == ['[1, 2)', '0 / 0', '—', '0 / 0', '—']
    if pt == 10:
        assert rows[2] == ['[5, 15)', '1 / 4', '25.00%', '1 / 2', '50.00%']
        assert rows[3] == ['[15, 50)', '0 / 0', '—', '0 / 0', '—']
        assert (accepted.values()[3], total.values()[3]) == (1, 4)
        assert duplicates.values()[3] * duplicates.counts()[3] == pytest.approx(1)
    else:
        assert total.values().sum() == 0
    assert {
        key: stats[key]
        for key in (
            "nTotalTracks",
            "nTotalMatchedTracks",
            "nTotalDuplicateTracks",
            "nTotalFakeTracks",
            "nTotalUnmatchedTracks",
            "nTotalTracksMissingRefSurface",
            "nTotalParticles",
            "nTotalMatchedParticles",
        )
    } == {
        "nTotalTracks": 4,
        "nTotalMatchedTracks": 2,
        "nTotalDuplicateTracks": 1,
        "nTotalFakeTracks": 1,
        "nTotalUnmatchedTracks": 1,
        "nTotalTracksMissingRefSurface": 4,
        "nTotalParticles": 4,
        "nTotalMatchedParticles": 1,
    }
    assert stats["nTotalQualityTracks"] == 2
    assert stats["meanCompleteness"] == pytest.approx(0.875)
    assert stats["meanPurity"] == 1
    for metric, expected in (("completeness", 0.875), ("purity", 1)):
        for axis, coordinate in (("eta", 0), ("pT", pt)):
            profile = bh.Histogram(writer.histograms()[f"{metric}_vs_{axis}"])
            if axis == "pT" and pt > 100:
                assert profile.counts().sum() == 0
                continue
            assert profile.counts().sum() == 2
            assert profile[bh.loc(coordinate)].value == pytest.approx(expected)
