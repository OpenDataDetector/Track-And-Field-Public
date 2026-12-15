"""Canonical coverage must include filtered hits and preserve arbitrary raw IDs."""

import pytest
import torch
from ml_tracking.experiments.colliderml.prediction_writer import (
    CanonicalPredictionWriter,
    assign_hits,
    shared_assignments,
)
from tracking_core.schema import RunMeta, read_predictions


def prediction():
    return {
        "final": {
            "flow_valid": {"flow_valid_prob": torch.tensor([[0.9, 0.05]])},
            "flow_sihit_assignment": {"flow_sihit_valid_prob": torch.tensor([[[0.8, 0.4], [0.95, 0.99]]])},
        }
    }


def batch():
    return (
        {
            "sihit_valid": torch.tensor([[True, True]]),
            "sihit_original_hit_id": torch.tensor([[8, 3]]),
            "raw_hit_ids": torch.tensor([[9, 3, 8, 2]]),
        },
        {"event_id": torch.tensor([71])},
    )


def test_filtered_hits_remain_unassigned(tmp_path):
    writer = CanonicalPredictionWriter(str(tmp_path), object_threshold=0.1, assignment_policy='legacy')
    writer.add_batch(prediction(), batch())
    frame = writer._frames[0]
    assert frame["hit_id"].to_list() == [9, 3, 8, 2]
    assert frame["predicted_track_id"].to_list() == [-1, -1, 0, -1]
    assert frame["event_id"].to_list() == [71] * 4
    assert frame["score"].is_nan().to_list() == [True, True, False, True]


def test_shared_is_the_default_and_filtered_hits_remain_unassigned(tmp_path):
    writer = CanonicalPredictionWriter(str(tmp_path), object_threshold=0.1)
    assert writer.assignment_policy == 'shared'
    writer.add_batch(prediction(), batch())
    frame = writer._frames[0]
    assert sorted(zip(frame["hit_id"], frame["predicted_track_id"], strict=True)) == [(2, -1), (3, -1), (8, 0), (9, -1)]
    assert frame["event_id"].to_list() == [71] * 4


def shared_prediction():
    # Query 0 and 1 valid, query 2 not; retained hit 3 (column 1) is in queries 0 and 1, hit 8 (column 0) in query 1.
    return {
        "final": {
            "flow_valid": {"flow_valid_prob": torch.tensor([[0.9, 0.6, 0.1]])},
            "flow_sihit_assignment": {
                "flow_sihit_valid_prob": torch.tensor([[[0.2, 0.7], [0.95, 0.55], [0.99, 0.99]]])
            },
        }
    }


def test_shared_assignment_keeps_every_valid_query_mask():
    hits, tracks, scores = shared_assignments(
        torch.tensor([0.9, 0.6, 0.1]), torch.tensor([[0.2, 0.7], [0.95, 0.55], [0.99, 0.99]]), 0.5, 0.5
    )
    assert sorted(zip(hits.tolist(), tracks.tolist(), strict=True)) == [(0, 1), (1, 0), (1, 1)]
    pairs = {(h, t): s for h, t, s in zip(hits.tolist(), tracks.tolist(), scores.tolist(), strict=True)}
    assert pairs[(1, 0)] == pytest.approx(0.7) and pairs[(1, 1)] == pytest.approx(0.55)
    legacy, _ = assign_hits(
        torch.tensor([0.9, 0.6, 0.1]), torch.tensor([[0.2, 0.7], [0.95, 0.55], [0.99, 0.99]]), 0.5, 0.5
    )
    assert legacy.tolist() == [1, 0]
    with pytest.raises(ValueError, match='exclusive'):
        assign_hits(torch.tensor([0.9]), torch.tensor([[0.9]]), 0.5, 0.5, 'shared')


def test_shared_writer_rows_round_trip(tmp_path):
    writer = CanonicalPredictionWriter(str(tmp_path), object_threshold=0.5, mask_threshold=0.5)
    writer.add_batch(shared_prediction(), batch())
    writer.write(RunMeta('test', 'test', {}, 'test'))
    frame, meta = read_predictions(tmp_path)
    rows = sorted(zip(frame["hit_id"], frame["predicted_track_id"], strict=True))
    assert rows == [(2, -1), (3, 0), (3, 1), (8, 1), (9, -1)]
    assert frame["hit_id"].n_unique() == 4  # every raw hit once in the distinct set
    assert meta.config['assignment_policy'] == 'shared'
    shared = frame.filter(frame["hit_id"] == 3).sort("predicted_track_id")["score"].to_list()
    assert shared == pytest.approx([0.7, 0.55])


def test_unknown_retained_hit_is_rejected(tmp_path):
    inputs, targets = batch()
    inputs["sihit_original_hit_id"][0, 0] = 99
    writer = CanonicalPredictionWriter(str(tmp_path))
    with pytest.raises(ValueError, match="absent"):
        writer.add_batch(prediction(), (inputs, targets))


def test_weighted_assignment_keeps_raw_mask_score_and_checks_metadata(tmp_path):
    objects = torch.tensor([0.4, 0.9])
    masks = torch.tensor([[0.95, 0.95, 0.95, 0.0, 0.0, 0.0], [0.8] * 6])
    legacy, _ = assign_hits(objects, masks, 0.3, 0.5)
    weighted, scores = assign_hits(objects, masks, 0.3, 0.5, 'object_weighted')
    assert legacy.tolist() == [0, 0, 0, 1, 1, 1]
    assert weighted.tolist() == [1] * 6
    torch.testing.assert_close(scores, torch.full((6,), 0.8))
    writer = CanonicalPredictionWriter(str(tmp_path), 0.3, 0.5, 'object_weighted')
    with pytest.raises(ValueError, match='Metadata disagrees'):
        writer.write(RunMeta('test', 'test', {'assignment_policy': 'legacy'}, 'test'))
