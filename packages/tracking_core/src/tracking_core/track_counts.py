"""Collection sizes and measurement counts, independent of truth matching."""

from collections import Counter


def make_proto_selector(input_key, output_key, min_measurements):
    """Apply the measurement-entry cut before pre-fit matching and KF seeding."""
    import acts
    import acts.examples as ex

    class ProtoSelector(ex.IAlgorithm):
        def __init__(self):
            super().__init__(f'ProtoSelector_{input_key}', acts.logging.WARNING)
            self.input = ex.ReadDataHandle(self, ex.ProtoTrackContainer, 'inputProtoTracks')
            self.input.initialize(input_key)
            self.output = ex.WriteDataHandle(self, ex.ProtoTrackContainer, 'outputProtoTracks')
            self.output.initialize(output_key)

        def execute(self, ctx):
            self.output(
                ctx,
                ex.ProtoTrackContainer(
                    [track for track in self.input(ctx.eventStore) if len(track) >= min_measurements]
                ),
            )
            return ex.ProcessCode.SUCCESS

    return ProtoSelector()


def read_pileup_counts(particles, event_ids):
    """Count unselected primary vertex labels, excluding hard-scatter vertex 1."""
    from pathlib import Path

    import polars as pl

    path = Path(particles)
    source = str(path / '**/*.parquet') if path.is_dir() else str(path)
    events = set(event_ids)
    vertices = (
        pl.scan_parquet(source)
        .filter(pl.col('event_id').is_in(sorted(events)))
        .select('event_id', pl.col('vertex_primary').list.unique().alias('vertices'))
        .collect(engine='streaming')
    )
    result = {}
    for event, ids in vertices.iter_rows():
        if (
            event in result
            or not ids
            or any(value is None for value in ids)
            or sorted(ids) != list(range(1, max(ids) + 1))
        ):
            raise ValueError(f'Event {event}: duplicate event or incomplete primary vertex labels')
        result[event] = len(ids) - 1
    if result.keys() != events:
        raise ValueError('Particle table does not cover the evaluated events')
    return result


def proto_measurement_histograms(tracks, measurement_volumes, groups):
    """Count measurement entries per track, not their 1D/2D coordinate dimensions."""
    histograms = {name: Counter() for name in ('total', *groups)}
    for track in tracks:
        histograms['total'][len(track)] += 1
        volumes = Counter(measurement_volumes[index] for index in track)
        for name, selected in groups.items():
            histograms[name][sum(count for volume, count in volumes.items() if volume in selected)] += 1
    return {name: dict(hist) for name, hist in histograms.items()}


def make_proto_track_counter(input_key, measurement_groups):
    import acts
    import acts.examples as ex

    class ProtoTrackCounter(ex.IAlgorithm):
        def __init__(self):
            super().__init__(f'ProtoTrackCounter_{input_key}', acts.logging.WARNING)
            self.tracks = ex.ReadDataHandle(self, ex.ProtoTrackContainer, 'inputProtoTracks')
            self.tracks.initialize(input_key)
            self.measurements = ex.ReadDataHandle(self, ex.MeasurementContainer, 'inputMeasurements')
            self.measurements.initialize('measurements')
            self.by_event = {}
            self.measurements_by_event = {}

        def execute(self, ctx):
            tracks = self.tracks(ctx.eventStore)
            measurements = self.measurements(ctx.eventStore)
            indices = {index for track in tracks for index in track}
            volumes = {index: measurements[index].geometryId.volume for index in indices}
            self.by_event[ctx.eventNumber] = (len(tracks), sum(len(track) for track in tracks))
            self.measurements_by_event[ctx.eventNumber] = proto_measurement_histograms(
                tracks, volumes, measurement_groups
            )
            return ex.ProcessCode.SUCCESS

        def measurement_histograms(self):
            histograms = {name: Counter() for name in ('total', *measurement_groups)}
            for event in self.measurements_by_event.values():
                for name, hist in event.items():
                    histograms[name].update(hist)
            return {name: dict(hist) for name, hist in histograms.items()}

    return ProtoTrackCounter()


def make_fitted_track_counter(input_key):
    import acts
    import acts.examples as ex

    class FittedTrackCounter(ex.IAlgorithm):
        def __init__(self):
            super().__init__(f"FittedTrackCounter_{input_key}", acts.logging.WARNING)
            self.handle = ex.ReadDataHandle(self, ex.ConstTrackContainer, "inputTracks")
            self.handle.initialize(input_key)
            self.by_event = {}

        def execute(self, ctx):
            self.by_event[ctx.eventNumber] = len(self.handle(ctx.eventStore))
            return ex.ProcessCode.SUCCESS

    return FittedTrackCounter()


def event_track_counts(proto_by_event, fitted_by_event, event_id_remap=None):
    if proto_by_event.keys() != fitted_by_event.keys():
        raise ValueError("Prototrack and fitted counters recorded different events")
    return [
        {
            "event_id": event_id_remap[position] if event_id_remap is not None else position,
            "n_prototracks": proto_by_event[position][0],
            "n_selected_fitted_tracks": fitted_by_event[position],
        }
        for position in sorted(proto_by_event)
    ]
