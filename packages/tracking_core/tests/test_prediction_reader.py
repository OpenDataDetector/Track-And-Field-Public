"""make_prediction_reader's event/hit consistency checks, with a fake `acts` (no pyacts needed)."""

from __future__ import annotations

import sys
from types import SimpleNamespace

import polars as pl
import pytest
from tracking_core.colliderml_readers import make_prediction_reader

N_MEASUREMENTS = 4


@pytest.fixture
def fake_acts(monkeypatch):
    written = []

    class IAlgorithm:
        def __init__(self, name, level):
            pass

    class ReadDataHandle:
        def __init__(self, algorithm, type_, name):
            pass

        def initialize(self, key):
            assert key == "measurements"

        def __call__(self, event_store):
            # pyacts' ReadDataHandle takes context.eventStore, not the context.
            assert event_store == "store"
            return [object()] * N_MEASUREMENTS

    class WriteDataHandle(ReadDataHandle):
        def initialize(self, key):
            assert key == "prototracks"

        def __call__(self, context, container):
            written.append(container)

    examples = SimpleNamespace(
        IAlgorithm=IAlgorithm,
        ReadDataHandle=ReadDataHandle,
        WriteDataHandle=WriteDataHandle,
        MeasurementContainer=list,
        ProtoTrackContainer=list,
        ProtoTrack=list,
        ProcessCode=SimpleNamespace(SUCCESS="success"),
    )
    acts = SimpleNamespace(examples=examples)
    monkeypatch.setitem(sys.modules, "acts", acts)
    monkeypatch.setitem(sys.modules, "acts.examples", examples)
    return written


def predictions(event_id=7, hit_ids=(0, 1, 2, 3), track_ids=(0, 0, -1, 1)):
    return pl.DataFrame(
        {"event_id": [event_id] * len(hit_ids), "hit_id": list(hit_ids), "predicted_track_id": list(track_ids)}
    )


def test_builds_prototracks_for_the_mapped_event(fake_acts):
    reader = make_prediction_reader(predictions(), level=None, event_id_remap={0: 7})
    assert reader.execute(SimpleNamespace(eventNumber=0, eventStore="store")) == "success"
    assert fake_acts == [[[0, 1], [3]]]


def test_missing_event_raises(fake_acts):
    reader = make_prediction_reader(predictions(event_id=7), level=None)
    with pytest.raises(ValueError, match="no predictions for event_id 0.*event_id_remap"):
        reader.execute(SimpleNamespace(eventNumber=0, eventStore="store"))
    assert not fake_acts


def test_hit_id_beyond_measurements_raises(fake_acts):
    reader = make_prediction_reader(predictions(event_id=0, hit_ids=(0, 1, 2, N_MEASUREMENTS)), level=None)
    with pytest.raises(ValueError, match=f"hit_id {N_MEASUREMENTS} .* {N_MEASUREMENTS} measurements"):
        reader.execute(SimpleNamespace(eventNumber=0, eventStore="store"))
    assert not fake_acts
