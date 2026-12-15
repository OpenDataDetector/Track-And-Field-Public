"""Upload persisted ACTS results without depending on a live W&B service."""

import json
import sys
from types import SimpleNamespace

import pytest
from ml_tracking.experiments.colliderml.pilot.score.wandb_metrics import wandb_metrics
from ml_tracking.experiments.colliderml.pilot.score.wandb_summary import write_run_summary


def summary():
    counts = {
        "trackeff_vs_eta": {"accepted": 3, "total": 4},
        "fakeRatio_vs_phi": {"accepted": 0, "total": 0},
        "duplicationRatio_vs_phi": {"accepted": 0, "total": 0},
    }
    levels = ["proto", "proto@very_loose", "proto[physics]", "proto[physics_hs]@tight"]
    return {
        "events": [17],
        "min_measurements": 7,
        "inclusive_metrics": {"input": dict.fromkeys(levels, counts)},
        "prefit_classification": {
            "input": {
                name: {"tracks": 10, "matched": 3, "duplicate": 1, "fake": 2, "unassociated": 4} for name in levels
            }
        },
    }


def test_metric_names_and_associated_denominators():
    metrics = wandb_metrics(summary(), "test")
    for level in ("technical/proto@very_loose", "proto@very_loose", "physics_hs/proto@tight"):
        prefix = f"eval/test/{level}"
        assert metrics[f"{prefix}/efficiency"] == 0.75
        assert metrics[f"{prefix}/fake_rate"] == pytest.approx(2 / 6)
        assert metrics[f"{prefix}/duplicate_rate"] == pytest.approx(1 / 6)
    assert metrics["eval/test/events"] == 1


def test_empty_rates_are_omitted():
    data = summary()
    data["prefit_classification"] = {}
    assert not any("fake_rate" in key or "duplicate_rate" in key for key in wandb_metrics(data, "test"))


def test_standalone_upload_targets_existing_run_and_can_retry(tmp_path, monkeypatch):
    path = tmp_path / "summary.json"
    path.write_text(json.dumps(summary()))
    calls = []
    updates = []

    def run(name):
        calls.append(name)
        return SimpleNamespace(summary=SimpleNamespace(update=updates.append))

    monkeypatch.setitem(sys.modules, "wandb", SimpleNamespace(Api=lambda: SimpleNamespace(run=run)))
    for _ in range(2):
        write_run_summary("run-id", path, "validation", "team/project")
    assert calls == ["team/project/run-id"] * 2
    assert updates[0] == updates[1]
    assert updates[0]["eval/validation/summary"] == str(path)
