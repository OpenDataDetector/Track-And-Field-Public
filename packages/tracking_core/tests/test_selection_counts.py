"""Native ACTS selections on a tiny in-memory particle fixture."""

import pytest
from tracking_core.eval import add_particle_selections, selected_particles_key, selection_cuts

acts = pytest.importorskip("acts")
ex = pytest.importorskip("acts.examples")


def test_native_particle_selections(tmp_path):
    particles = ex.SimParticleContainer()
    measurements = ex.ParticleMeasurementsMap()
    # Good HS and pileup; neutral; secondary; displaced; forward vertex;
    # too few measurements; low pT; outside eta; zero measurements.
    cases = [
        (1, 1.0, 0, 0.0, 0.0, 2.0, (1.0, 0.0, 0.0), 7),
        (2, 1.0, 0, 0.0, 0.0, 2.0, (1.0, 0.0, 0.0), 7),
        (1, 0.0, 0, 0.0, 0.0, 2.0, (1.0, 0.0, 0.0), 7),
        (1, 1.0, 1, 0.0, 0.0, 2.0, (1.0, 0.0, 0.0), 7),
        (1, 1.0, 0, 3.0, 0.0, 2.0, (1.0, 0.0, 0.0), 7),
        (1, 1.0, 0, 0.0, 201.0, 2.0, (1.0, 0.0, 0.0), 7),
        (1, 1.0, 0, 0.0, 0.0, 2.0, (1.0, 0.0, 0.0), 6),
        (1, 1.0, 0, 0.0, 0.0, 0.5, (1.0, 0.0, 0.0), 7),
        (1, 1.0, 0, 0.0, 0.0, 100.0, (0.01, 0.0, 1.0), 7),
        (1, 1.0, 0, 0.0, 0.0, 2.0, (1.0, 0.0, 0.0), 0),
    ]
    for index, (vertex, charge, secondary, rho, z, momentum, direction, hits) in enumerate(cases, 1):
        barcode = ex.SimBarcode()
        barcode.vertexPrimary = vertex
        barcode.particle = index
        barcode.generation = secondary
        state = ex.SimParticle(barcode, acts.PdgParticle.ePionPlus, charge, 0.139)
        state.fourPosition = acts.Vector4(rho, 0.0, z, 0.0)
        state.direction = acts.Vector3(*direction)
        state.absoluteMomentum = momentum
        particles.insert(state)
        for measurement in range(hits):
            measurements.insert(barcode, index * 10 + measurement)

    class Source(ex.IAlgorithm):
        def __init__(self):
            super().__init__("Fixture", acts.logging.WARNING)
            self.particles = ex.WriteDataHandle(self, ex.SimParticleContainer, "particles")
            self.particles.initialize("particles")
            self.measurements = ex.WriteDataHandle(self, ex.ParticleMeasurementsMap, "measurements")
            self.measurements.initialize("particle_measurements_map")

        def execute(self, context):
            self.particles(context, particles)
            self.measurements(context, measurements)
            return ex.ProcessCode.SUCCESS

    class Counter(ex.IAlgorithm):
        def __init__(self, selection):
            super().__init__(f"Count_{selection}", acts.logging.WARNING)
            self.handle = ex.ReadDataHandle(self, ex.SimParticleContainer, "particles")
            self.handle.initialize(selected_particles_key(selection))
            self.ids = set()

        def execute(self, context):
            self.ids = {particle.particleId.particle for particle in self.handle(context.eventStore)}
            return ex.ProcessCode.SUCCESS

    selections = {name: selection_cuts(name) for name in ("technical", "physics", "physics_hs")}
    selections["pileup"] = {**selection_cuts("physics"), "minPrimaryVertexId": 2}
    seq = ex.Sequencer(events=1, numThreads=1, outputDir=str(tmp_path), logLevel=acts.logging.WARNING)
    seq.addAlgorithm(Source())
    add_particle_selections(seq, selections)
    counters = {name: Counter(name) for name in selections}
    for counter in counters.values():
        seq.addAlgorithm(counter)
    seq.run()
    assert counters["technical"].ids == {1, 2}
    assert counters["physics"].ids == {1, 2, 7, 10}
    assert counters["technical"].ids < counters["physics"].ids
    assert counters["physics_hs"].ids == {1, 7, 10}
    assert counters["pileup"].ids == {2}
    assert counters["physics"].ids == counters["physics_hs"].ids | counters["pileup"].ids
