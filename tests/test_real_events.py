"""Optional: the ACTS evaluator on three real ColliderML PU0 events (truth track candidates).

Runs when `$COLLIDERML_DATA_DIR` holds the ColliderML Release 1 PU0 tables, as `scripts/download_data.py` or the
`colliderml` package lays them out (`CERN__ColliderML-Release-1/ttbar_pu0_{tracker_hits,particles}/data/...`).
Needs pyacts (the `eval` extra of tracking_core).
"""

import importlib.util
import os
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
EVENTS = 3


def release_dir(kind):
    base = Path(os.environ.get("COLLIDERML_DATA_DIR", "/nonexistent")) / "CERN__ColliderML-Release-1"
    folder = base / f"ttbar_pu0_{kind}" / "data" / f"ttbar_pu0_{kind}"
    files = sorted(folder.glob("*.parquet")) if folder.is_dir() else []
    return files[0] if files else None


pytestmark = [
    pytest.mark.slow,
    pytest.mark.data,
    pytest.mark.skipif(
        release_dir("tracker_hits") is None or release_dir("particles") is None,
        reason="set COLLIDERML_DATA_DIR to a ColliderML Release 1 download with ttbar_pu0 tables",
    ),
]


def truth_helpers():
    spec = importlib.util.spec_from_file_location(
        "tracking_core_test_helpers", ROOT / "packages/tracking_core/tests/conftest.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_truth_candidates_on_real_events_are_found_by_the_evaluator(tmp_path):
    pytest.importorskip("acts", reason="pyacts not installed")
    import polars as pl
    from tracking_core.eval import dump_eval_histograms
    from tracking_core.summary import efficiency, summarize

    helpers = truth_helpers()
    directories = {}
    for kind in ("tracker_hits", "particles"):
        table = pl.read_parquet(release_dir(kind)).sort("event_id").head(EVENTS)
        folder = tmp_path / kind
        folder.mkdir()
        table.write_parquet(folder / "train-00000-of-00001.parquet")
        directories[kind] = folder
    hits = pl.read_parquet(directories["tracker_hits"] / "train-00000-of-00001.parquet")
    particles = pl.read_parquet(directories["particles"] / "train-00000-of-00001.parquet")
    predictions = helpers.build_truth_predictions(hits, particles, tmp_path / "truth", run_id="real_events")
    summary = summarize(
        dump_eval_histograms(
            predictions_dir=predictions,
            hits_dir=directories["tracker_hits"],
            particles_dir=directories["particles"],
            geoid_map=ROOT / "config/geoid_map.csv.zst",
            odd_json=ROOT / "config/odd.json.zst",
            material_map=ROOT / "config/material_map.json.zst",
            output_pickle=tmp_path / "histograms.pkl",
            num_events=EVENTS,
            selections=("technical",),
            working_points=None,
        )
    )
    assert efficiency(summary, "proto", "input", selection="technical")["eff"] >= 0.95
