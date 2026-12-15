from pathlib import Path

import pytest
from ml_tracking.experiments.colliderml.filter_contract import uses_filter


def test_unfiltered_hybrid_refuses_added_filter():
    config = {"mode": "hybrid", "cache_config": {"filter_dir": None}}
    assert uses_filter(config, None) is False
    with pytest.raises(ValueError):
        uses_filter(config, Path("calibration"))


def test_paper_vanilla_requires_matching_filter():
    config = {"mode": "vanilla", "cache_config": {"filter_dir": "calibration/keep"}}
    assert uses_filter(config, Path("calibration")) is True
    with pytest.raises(ValueError):
        uses_filter(config, None)
    config["cache_config"]["filter_dir"] = None
    with pytest.raises(ValueError):
        uses_filter(config, None)


def test_relocated_filter_accepts_explicit_calibration_directory(tmp_path):
    config = {"mode": "hybrid", "cache_config": {"filter_dir": "/original/calibration/keep"}}
    calibration = tmp_path / 'calibration'
    assert uses_filter(config, calibration)


def test_relocation_cannot_add_filter_to_unfiltered_tracker(tmp_path):
    config = {"mode": "hybrid", "cache_config": {}}
    with pytest.raises(ValueError):
        uses_filter(config, tmp_path / 'calibration')
