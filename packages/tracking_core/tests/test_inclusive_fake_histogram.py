"""Check inclusive fake histograms against native totals using reference surfaces."""

import pytest


@pytest.mark.parametrize("pt", [10])
def test_native_inclusive_fake_histogram_matches_summary(tmp_path, pt):
    acts = pytest.importorskip("acts")
    ex = pytest.importorskip("acts.examples")
    from tracking_core.eval_helpers import add_performance_writer

    class Source(ex.IAlgorithm):
        def __init__(self):
            super().__init__("Source", acts.logging.WARNING)
            self.handles = []
            for kind, name in (
                (ex.ProtoTrackContainer, "protos"),
                (ex.MeasurementSubset, "measurement_subset"),
                (ex.SimParticleContainer, "particles"),
                (ex.SimParticleContainer, "selected_particles"),
                (ex.MeasurementParticlesMap, "measurement_particles_map"),
                (ex.ParticleMeasurementsMap, "particle_measurements_map"),
            ):
                handle = ex.WriteDataHandle(self, kind, name)
                handle.initialize(name)
                self.handles.append(handle)

        def execute(self, ctx):
            particles = ex.SimParticleContainer()
            selected = ex.SimParticleContainer()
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
                if index == 0:
                    selected.insert(particle)
                for hit in range(4):
                    measurements.emplaceMeasurement(acts.GeometryIdentifier(volume=10), [0], [0.0], [1.0])
                    mapping.insert(4 * index + hit, particle.particleId)
            # The mixed track is fake only when its non-target contributors are included.
            protos = ex.ProtoTrackContainer(
                [
                    ex.ProtoTrack([0, 1, 2, 3]),
                    ex.ProtoTrack([0, 1, 2]),
                    ex.ProtoTrack([4, 8, 12]),
                    ex.ProtoTrack([4, 5, 6, 7]),
                ]
            )
            measurements.emplaceMeasurement(acts.GeometryIdentifier(volume=10), [0], [0.0], [1.0])
            self.measurements = measurements
            subset = ex.MeasurementSubset(measurements, list(range(len(measurements))))
            for handle, value in zip(
                self.handles, (protos, subset, particles, selected, mapping, mapping.invert()), strict=True
            ):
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
    for key, particles in (("inclusive", "particles"), ("target", "selected_particles")):
        sequencer.addAlgorithm(
            ex.TrackTruthMatcher(
                level=acts.logging.WARNING,
                inputTracks="tracks",
                inputParticles=particles,
                inputMeasurementParticlesMap="measurement_particles_map",
                outputTrackParticleMatching=f"{key}_track_particle_matching",
                outputParticleTrackMatching=f"{key}_particle_track_matching",
                matchingRatio=0.5,
                doubleMatching=True,
            )
        )

    class AddSurface(ex.IAlgorithm):
        def __init__(self):
            super().__init__("AddSurface", acts.logging.WARNING)
            self.reader = ex.ReadDataHandle(self, ex.ConstTrackContainer, "tracks")
            self.reader.initialize("tracks")
            self.writer = ex.WriteDataHandle(self, ex.ConstTrackContainer, "with_surface")
            self.writer.initialize("with_surface")
            self.surface = acts.Surface.createPerigee(acts.Vector3(0, 0, 0))

        def execute(self, ctx):
            import math

            tracks = ex.TrackContainer()
            for original in self.reader(ctx.eventStore):
                track = tracks.makeTrack()
                track.nDoF = 1
                track.nMeasurements = original.nMeasurements
                track.referenceSurface = self.surface
                track.parameters = acts.BoundVector(0, 0, 0, math.pi / 2, 1 / pt, 0)
                track.particleHypothesis = acts.ParticleHypothesis.muon
            self.writer(ctx, tracks.makeConst())
            return ex.ProcessCode.SUCCESS

    sequencer.addAlgorithm(AddSurface())
    from tracking_core.eval_helpers import (
        SampleWriters,
        collect_histograms,
        collect_inclusive_statistics,
        collect_statistics,
    )
    from tracking_core.histogram_counts import histogram_counts, inclusive_counts_from_stats

    writers = SampleWriters(
        performance={
            "kf": add_performance_writer(
                sequencer, tracks="with_surface", particles="selected_particles", matching_key="target", eta_max=3
            )
        },
        inclusive={
            "kf": add_performance_writer(
                sequencer, tracks="with_surface", particles="particles", matching_key="inclusive", eta_max=3
            )
        },
    )
    sequencer.run()
    target = collect_statistics({"input": writers})["input"]["kf"]
    inclusive = collect_inclusive_statistics({"input": writers})["input"]["kf"]
    histogram = collect_histograms({"input": writers})["input"]["kf"]["fakeRatio_vs_phi"]
    assert target["nTotalUnmatchedTracks"] == 2
    assert target["nTotalFakeTracks"] == 0
    expected = {"accepted": 1, "total": 4}
    assert histogram_counts(histogram) == expected
    assert inclusive_counts_from_stats(target, inclusive)["fakeRatio_vs_phi"] == expected
