import pytest


def test_proto_selector_keeps_boundary_and_order(tmp_path):
    acts = pytest.importorskip('acts')
    ex = pytest.importorskip('acts.examples')
    from tracking_core.track_counts import make_proto_selector

    class Source(ex.IAlgorithm):
        def __init__(self):
            super().__init__('Source', acts.logging.WARNING)
            self.output = ex.WriteDataHandle(self, ex.ProtoTrackContainer, 'output')
            self.output.initialize('raw')

        def execute(self, ctx):
            self.output(ctx, ex.ProtoTrackContainer([ex.ProtoTrack(list(range(n))) for n in (6, 7, 8, 0)]))
            return ex.ProcessCode.SUCCESS

    class Check(ex.IAlgorithm):
        def __init__(self):
            super().__init__('Check', acts.logging.WARNING)
            self.input = ex.ReadDataHandle(self, ex.ProtoTrackContainer, 'input')
            self.input.initialize('selected')

        def execute(self, ctx):
            assert [list(track) for track in self.input(ctx.eventStore)] == [list(range(7)), list(range(8))]
            return ex.ProcessCode.SUCCESS

    seq = ex.Sequencer(events=1, numThreads=1, outputDir=str(tmp_path), logLevel=acts.logging.WARNING)
    for algorithm in (Source(), make_proto_selector('raw', 'selected', 7), Check()):
        seq.addAlgorithm(algorithm)
    seq.run()


def test_pileup_counts_use_unselected_vertices_and_original_event_ids(tmp_path):
    import polars as pl
    from tracking_core.track_counts import read_pileup_counts

    pl.DataFrame({'event_id': [205, 101, 999], 'vertex_primary': [[3, 1, 2, 2], [1, 1], [1, 2]]}).write_parquet(
        tmp_path / 'particles.parquet'
    )
    assert read_pileup_counts(tmp_path, [101, 205]) == {101: 0, 205: 2}
    with pytest.raises(ValueError, match='cover'):
        read_pileup_counts(tmp_path, [404])
    pl.DataFrame({'event_id': [1], 'vertex_primary': [[1, 3]]}).write_parquet(tmp_path / 'invalid.parquet')
    with pytest.raises(ValueError, match='vertex labels'):
        read_pileup_counts(tmp_path / 'invalid.parquet', [1])


def test_proto_measurement_histograms_count_tracks_and_include_zero():
    from tracking_core.track_counts import proto_measurement_histograms

    groups = {'pixel': {10}, 'shortstrip': {20}, 'longstrip': {30}, 'first_layer': {10}}
    result = proto_measurement_histograms([[0, 1, 2], [2], []], [10, 10, 20], groups)
    assert result == {
        'total': {3: 1, 1: 1, 0: 1},
        'pixel': {2: 1, 0: 2},
        'shortstrip': {1: 2, 0: 1},
        'longstrip': {0: 3},
        'first_layer': {2: 1, 0: 2},
    }
    assert proto_measurement_histograms([], [], groups) == {key: {} for key in result}


def test_native_proto_counter(tmp_path):
    acts = pytest.importorskip('acts')
    ex = pytest.importorskip('acts.examples')
    from tracking_core.track_counts import make_proto_track_counter

    class Source(ex.IAlgorithm):
        def __init__(self):
            super().__init__('Source', acts.logging.WARNING)
            self.tracks = ex.WriteDataHandle(self, ex.ProtoTrackContainer, 'tracks')
            self.tracks.initialize('tracks')
            self.measurements = ex.WriteDataHandle(self, ex.MeasurementContainer, 'measurements')
            self.measurements.initialize('measurements')

        def execute(self, ctx):
            measurements = ex.MeasurementContainer()
            for volume in (10, 10, 20):
                indices = [0, 1] if volume == 10 else [0]
                measurements.emplaceMeasurement(
                    acts.GeometryIdentifier(volume=volume), indices, [0.0] * len(indices), [1.0] * len(indices)
                )
            self.measurements(ctx, measurements)
            self.tracks(
                ctx,
                ex.ProtoTrackContainer([ex.ProtoTrack([0, 1, 2]), ex.ProtoTrack([2])] if ctx.eventNumber == 5 else []),
            )
            return ex.ProcessCode.SUCCESS

    seq = ex.Sequencer(events=2, skip=4, numThreads=2, outputDir=str(tmp_path), logLevel=acts.logging.WARNING)
    counter = make_proto_track_counter('tracks', {'pixel': {10}, 'shortstrip': {20}})
    seq.addAlgorithm(Source())
    seq.addAlgorithm(counter)
    seq.run()
    assert counter.by_event == {4: (0, 0), 5: (2, 4)}
    assert counter.measurement_histograms() == {'total': {3: 1, 1: 1}, 'pixel': {2: 1, 0: 1}, 'shortstrip': {1: 2}}


def test_event_counts_keep_zeros_and_original_ids():
    from tracking_core.track_counts import event_track_counts

    assert event_track_counts({5: (3, 9), 4: (0, 0)}, {4: 0, 5: 2}, {4: 101, 5: 305}) == [
        {'event_id': 101, 'n_prototracks': 0, 'n_selected_fitted_tracks': 0},
        {'event_id': 305, 'n_prototracks': 3, 'n_selected_fitted_tracks': 2},
    ]
    with pytest.raises(ValueError, match='events'):
        event_track_counts({0: (1, 2)}, {})


def test_native_fitted_counter(tmp_path):
    acts = pytest.importorskip('acts')
    ex = pytest.importorskip('acts.examples')
    from tracking_core.track_counts import make_fitted_track_counter

    class Source(ex.IAlgorithm):
        def __init__(self):
            super().__init__('Source', acts.logging.WARNING)
            self.handle = ex.WriteDataHandle(self, ex.ConstTrackContainer, 'tracks')
            self.handle.initialize('tracks')

        def execute(self, ctx):
            tracks = ex.TrackContainer()
            for _ in range(ctx.eventNumber - 4):
                tracks.makeTrack()
            self.handle(ctx, tracks.makeConst())
            return ex.ProcessCode.SUCCESS

    seq = ex.Sequencer(events=3, skip=4, numThreads=2, outputDir=str(tmp_path), logLevel=acts.logging.WARNING)
    counter = make_fitted_track_counter('tracks')
    seq.addAlgorithm(Source())
    seq.addAlgorithm(counter)
    seq.run()
    assert counter.by_event == {4: 0, 5: 1, 6: 2}
