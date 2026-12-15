"""Integration test for tracking_core.eval/report — network-free, uses the
tiny mini fixture shared with the acorn baseline's CI (5 events).

Builds synthetic truth predictions (same trick as test_acts_readers.py's
test_truth_predictions), runs dump_eval_histograms() + render_report()
against them, and checks the resulting PDF is well-formed without adding a
PDF-parsing dependency just for the test.
"""

from __future__ import annotations

import pickle
import subprocess
import sys
from pathlib import Path

import polars as pl
import pytest

from conftest import ODD_JSON, build_truth_predictions

pytest.importorskip("acts", reason="pyacts not installed")
pytest.importorskip("matplotlib", reason="matplotlib not installed")

PROJECT_ROOT = Path(__file__).parents[3]
FIXTURE = PROJECT_ROOT / "baselines/acorn/tests/fixtures/colliderml_mini_hf"
PARTICLES_DIR = FIXTURE / "ttbar_pu0_particles/data/ttbar_pu0_particles"
HITS_DIR = FIXTURE / "ttbar_pu0_tracker_hits/data/ttbar_pu0_tracker_hits"
GEOID_MAP = PROJECT_ROOT / "config/geoid_map.csv.zst"
MATERIAL_MAP = PROJECT_ROOT / "config/material_map.json.zst"

requires_data = pytest.mark.skipif(
    not GEOID_MAP.exists() or not (HITS_DIR / "train-00000-of-00001.parquet").exists(),
    reason="ColliderML geoid map or the colliderml_mini_hf parquet fixture not found (the fixture README says how "
    "to slice it; build the map with scripts/build_colliderml_geoid_map.py)",
)


@requires_data
def test_dump_and_render_report(tmp_path):
    from tracking_core.eval import dump_eval_histograms

    particles_df = pl.read_parquet(PARTICLES_DIR / "train-00000-of-00001.parquet")
    hits_df = pl.read_parquet(HITS_DIR / "train-00000-of-00001.parquet")
    predictions_dir = build_truth_predictions(hits_df, particles_df, tmp_path / "predictions", run_id="test_report")

    histograms_pickle = dump_eval_histograms(
        predictions_dir=predictions_dir,
        hits_dir=HITS_DIR,
        particles_dir=PARTICLES_DIR,
        geoid_map=GEOID_MAP,
        odd_json=ODD_JSON,
        material_map=MATERIAL_MAP,
        output_pickle=tmp_path / "histograms.pkl",
        num_events=5,
    )
    bundle = pickle.loads(histograms_pickle.read_bytes())
    assert bundle["meta"]["run_id"] == "test_report"
    assert bundle["provenance"]["prediction_event_ids"] == sorted(hits_df["event_id"].unique().to_list())
    assert bundle["provenance"]["quality_coordinates"] == "truth"

    from tracking_core.summary import load, write_summary

    summary = write_summary(bundle, tmp_path / "summary.json")
    assert load(tmp_path / "summary.json")["native_statistics"] == bundle["native_statistics"]
    for sample, levels in bundle["native_statistics"].items():
        assert "proto_direction" not in bundle["hists"][sample]
        assert bundle["track_stats"][sample]["proto_measurements"]["total"]
        for level, stats in levels.items():
            assert stats["nTotalTracks"] > 0
            assert summary["inclusive_metrics"][sample][level]["trackeff_vs_eta"] == {
                "accepted": stats["nTotalMatchedParticles"],
                "total": stats["nTotalParticles"],
            }
            if level.startswith("proto"):
                assert bundle["prefit_classification"][sample][level]["matched"] == (
                    stats["nTotalMatchedTracks"] - stats["nTotalDuplicateTracks"]
                )
            for metric in ("completeness", "purity"):
                profile = bundle["hists"][sample][level][f"{metric}_vs_eta"]
                assert profile.counts().sum() == stats["nTotalQualityTracks"]
                assert "Truth" in profile.axes[0].metadata

    from tracking_core.report import render_report

    output_pdf = render_report(histograms_pickle, tmp_path / "report.pdf")

    assert output_pdf.exists()
    data = output_pdf.read_bytes()
    assert data.startswith(b"%PDF-")
    assert len(data) > 10_000  # a real multi-page report, not an empty shell


@requires_data
def test_render_report_does_not_import_acts(tmp_path):
    """render_report must not need pyacts -- that's the point of the
    dump/render split (dump_eval_histograms runs the expensive ACTS chain
    once; render_report replots from its pickle as often as needed). Run
    in a subprocess: an in-process check can't observe a clean sys.modules
    table, since dump_eval_histograms above already imported acts.
    """
    from tracking_core.eval import dump_eval_histograms

    particles_df = pl.read_parquet(PARTICLES_DIR / "train-00000-of-00001.parquet")
    hits_df = pl.read_parquet(HITS_DIR / "train-00000-of-00001.parquet")
    predictions_dir = build_truth_predictions(
        hits_df, particles_df, tmp_path / "predictions", run_id="test_report_no_acts"
    )
    histograms_pickle = dump_eval_histograms(
        predictions_dir=predictions_dir,
        hits_dir=HITS_DIR,
        particles_dir=PARTICLES_DIR,
        geoid_map=GEOID_MAP,
        odd_json=ODD_JSON,
        material_map=MATERIAL_MAP,
        output_pickle=tmp_path / "histograms.pkl",
        num_events=5,
    )

    probe = f"""
import sys
from tracking_core.report import render_report
render_report({str(histograms_pickle)!r}, {str(tmp_path / "report2.pdf")!r})
assert "acts" not in sys.modules, sys.modules.keys()
print("ok")
"""
    result = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip().splitlines()[-1] == "ok"
