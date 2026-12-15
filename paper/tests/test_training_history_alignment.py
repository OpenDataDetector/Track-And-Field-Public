import json

import pytest
from figscripts.figures.training_history import BENCHMARK, STYLE, alignment, read, update_seconds


def test_each_run_cost_covers_its_own_updates_from_the_branch_point():
    times = read("training-time-pu200.csv")
    seconds = update_seconds(times)
    updates = {model: n for model, (_, n) in seconds.items()}
    assert updates == {
        "EdgeGeo": 84000,
        "FlexGeo": 84000,
        "MaskFormer window 512": 69000,
        "MaskFormer window 2048 (from 49k)": 35000,
    }
    assert set(seconds) == {name for name, (*_, start) in STYLE.items() if start is not None}


def test_gnn_alignment_factor_is_the_update_weighted_mean_over_the_gnn_update_time():
    times = read("training-time-pu200.csv")
    gnn = json.loads(BENCHMARK.read_text())["mean_step_ms"] / 1000
    factor, mean, per_model = alignment(times, gnn)
    seconds = update_seconds(times)
    assert mean == pytest.approx(sum(s for s, _ in seconds.values()) / sum(n for _, n in seconds.values()))
    assert factor == round(mean / gnn) == 31
    assert "EdgeGeo + dynamic kNN (84k)" not in per_model
    assert per_model["MaskFormer window 2048 (from 49k)"] == pytest.approx(29.78, abs=0.01)
