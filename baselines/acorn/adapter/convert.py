"""Pure conversion: acorn's track-building output -> the canonical predictions schema.

acorn's `ConnectedComponents` stage (upstream) writes, per event graph, a
`hit_id` array (the positional index of the hit within its event's ColliderML
`tracker_hits` list columns — see `colliderml_reader.py`'s `hit_id = arange(...)`
assignment) and a `hit_track_labels` array (-1 for hits not assigned to any
track). This is a direct rename onto `tracking_core.schema`'s four-column
contract; no value transformation is needed.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import polars as pl
from tracking_core.schema import PREDICTIONS_COLUMNS

_SCHEMA = {
    "event_id": pl.UInt64,
    "hit_id": pl.UInt64,
    "predicted_track_id": pl.Int64,
    "score": pl.Float32,
}


@dataclass(frozen=True)
class GraphTracks:
    """One event's acorn track-building output, as plain sequences."""

    event_id: int
    hit_id: Sequence[int]
    predicted_track_id: Sequence[int]

    def __post_init__(self) -> None:
        if len(self.hit_id) != len(self.predicted_track_id):
            raise ValueError(
                f"event {self.event_id}: hit_id has {len(self.hit_id)} entries, "
                f"predicted_track_id has {len(self.predicted_track_id)}"
            )


def graphs_to_predictions(graphs: Sequence[GraphTracks]) -> pl.DataFrame:
    """Convert acorn track-building graphs to the canonical predictions schema.

    acorn's per-hit `score` is not meaningful (scores live on edges, not
    nodes), so `score` is always NaN.
    """
    rows = [
        {
            "event_id": graph.event_id,
            "hit_id": hit_id,
            "predicted_track_id": track_id,
            "score": float("nan"),
        }
        for graph in graphs
        for hit_id, track_id in zip(graph.hit_id, graph.predicted_track_id, strict=True)
    ]
    if not rows:
        return pl.DataFrame(schema=_SCHEMA)
    return pl.DataFrame(rows, schema=_SCHEMA).select(PREDICTIONS_COLUMNS)
