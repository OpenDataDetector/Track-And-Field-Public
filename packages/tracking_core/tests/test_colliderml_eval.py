"""ColliderML → ACTS integration checks using the five-event mini fixture.

Each test gets truth predictions independently. Reconstruction also requires
pyacts and the geometry/material maps in config/.
"""

from __future__ import annotations

from pathlib import Path

import polars as pl
import pytest

from conftest import ODD_JSON, build_truth_predictions

PROJECT_ROOT = Path(__file__).parents[3]
PARTICLES_DIR = (
    PROJECT_ROOT / "baselines/acorn/tests/fixtures/colliderml_mini_hf" / "ttbar_pu0_particles/data/ttbar_pu0_particles"
)
HITS_DIR = (
    PROJECT_ROOT
    / "baselines/acorn/tests/fixtures/colliderml_mini_hf"
    / "ttbar_pu0_tracker_hits/data/ttbar_pu0_tracker_hits"
)
GEOID_MAP = PROJECT_ROOT / "config/geoid_map.csv.zst"
MATERIAL_MAP = PROJECT_ROOT / "config/material_map.json.zst"

requires_data = pytest.mark.skipif(
    not GEOID_MAP.exists() or not (HITS_DIR / "train-00000-of-00001.parquet").exists(),
    reason="ColliderML geoid map or the colliderml_mini_hf parquet fixture not found (the fixture README says how "
    "to slice it; build the map with scripts/build_colliderml_geoid_map.py)",
)


@pytest.fixture
def truth_predictions_dir(tmp_path):
    particles_df = pl.read_parquet(PARTICLES_DIR / "train-00000-of-00001.parquet")
    hits_df = pl.read_parquet(HITS_DIR / "train-00000-of-00001.parquet")
    return build_truth_predictions(hits_df, particles_df, tmp_path / "truth", run_id="test_truth")


@requires_data
def test_truth_predictions(truth_predictions_dir):
    """Build truth predictions.parquet from ColliderML truth (pT>1 GeV, |eta|<3) and validate."""
    from tracking_core.schema import read_predictions

    df_read, _meta = read_predictions(truth_predictions_dir)
    assert set(df_read.columns) >= {"event_id", "hit_id", "predicted_track_id"}
    assert len(df_read) > 0

    assigned = df_read.filter(pl.col("predicted_track_id") >= 0)
    assert assigned["predicted_track_id"].n_unique() > 0, "No tracks in truth predictions"
    hits_per_track = assigned.group_by("predicted_track_id").agg(pl.len().alias("n"))
    assert hits_per_track["n"].min() >= 1


@requires_data
def test_kf_efficiency(tmp_path, truth_predictions_dir):
    """KF with truth proto-tracks: validates that measurement local coords are correct."""
    pytest.importorskip("acts", reason="pyacts not installed")

    from tracking_core.eval import dump_eval_histograms
    from tracking_core.summary import efficiency, summarize

    summary = summarize(
        dump_eval_histograms(
            predictions_dir=truth_predictions_dir,
            hits_dir=HITS_DIR,
            particles_dir=PARTICLES_DIR,
            geoid_map=GEOID_MAP,
            odd_json=ODD_JSON,
            material_map=MATERIAL_MAP,
            output_pickle=tmp_path / "histograms.pkl",
            num_events=5,
            min_measurements=5,
            selections=("technical",),
            working_points=None,
        )
    )
    metrics = {
        f"{sample}_{level}_efficiency": efficiency(summary, level, sample, selection="technical")["eff"]
        for sample in ("input", "truth")
        for level in ("proto", "kf")
    }
    print(f"\nKF efficiency:          {metrics['input_kf_efficiency']:.3f}")
    print(f"Proto-track efficiency: {metrics['input_proto_efficiency']:.3f}")
    # Allow fit-resolution losses on this small fixture.
    assert metrics["input_kf_efficiency"] >= 0.90, f"KF efficiency too low: {metrics['input_kf_efficiency']:.3f}"
    assert metrics["input_proto_efficiency"] >= 0.95, (
        f"Proto-track efficiency too low: {metrics['input_proto_efficiency']:.3f}"
    )
    # input == truth assignment here (see build_truth_predictions), same threshold.
    assert metrics["truth_kf_efficiency"] >= 0.90, f"Truth KF efficiency too low: {metrics['truth_kf_efficiency']:.3f}"


@requires_data
def test_shifted_event_ids_without_remap_raise(tmp_path, truth_predictions_dir):
    """Predictions for other event ids than the Sequencer reads must fail, not score silently."""
    pytest.importorskip("acts", reason="pyacts not installed")

    from tracking_core.eval import dump_eval_histograms
    from tracking_core.schema import read_predictions, write_predictions

    df, meta = read_predictions(truth_predictions_dir)
    shifted = write_predictions(df.with_columns(pl.col("event_id") + 100), tmp_path, meta).parent
    with pytest.raises(ValueError, match="no predictions for event_id 0"):
        dump_eval_histograms(
            predictions_dir=shifted,
            hits_dir=HITS_DIR,
            particles_dir=PARTICLES_DIR,
            geoid_map=GEOID_MAP,
            odd_json=ODD_JSON,
            material_map=MATERIAL_MAP,
            output_pickle=tmp_path / "histograms.pkl",
            num_events=5,
        )
