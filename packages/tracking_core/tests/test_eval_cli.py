"""Standalone evaluation CLI, independent of the ML orchestration package."""

import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest


@pytest.fixture
def cli():
    path = Path(__file__).parents[1] / "scripts/run_eval.py"
    spec = importlib.util.spec_from_file_location("core_eval_cli", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("extended", [False, True])
def test_core_cli_passes_explicit_settings_and_writes_optional_outputs(cli, tmp_path, monkeypatch, extended):
    from tracking_core import eval as evaluation
    from tracking_core import report, summary

    calls = {}

    def dump(**kwargs):
        calls.update(kwargs)
        return kwargs["output_pickle"]

    monkeypatch.setattr(evaluation, "dump_eval_histograms", dump)
    monkeypatch.setattr(summary, "write_summary", lambda bundle, output: calls.update(summary=output))
    monkeypatch.setattr(report, "render_report", lambda bundle, output: calls.update(report=output))
    mapping = tmp_path / "mapping.json"
    mapping.write_text(json.dumps({"position_to_event_id": {"0": 17}}))
    args = [
        "--predictions-dir",
        "pred",
        "--hits-dir",
        "hits",
        "--particles-dir",
        "particles",
        "--geoid-map",
        "map",
        "--odd-json",
        "odd",
        "--output",
        str(tmp_path / "h.pkl"),
        "--event-map",
        str(mapping),
        "--num-events",
        "1",
    ]
    if extended:
        args += [
            "--selections",
            "technical",
            "--no-working-points",
            "--prefit-pt-table",
            "--min-measurements",
            "5",
            "--summary-output",
            str(tmp_path / "custom.json"),
            "--report-output",
            str(tmp_path / "report.pdf"),
        ]
    cli.main(args)
    assert calls["event_id_remap"] == {0: 17}
    assert calls["num_events"] == 1
    assert calls["prefit_pt_table"] is extended
    assert calls["num_threads"] == 4
    assert calls["min_measurements"] == (5 if extended else 7)
    assert tuple(calls["selections"]) == (("technical",) if extended else ("physics", "physics_hs", "technical"))
    assert calls["working_points"] == (None if extended else evaluation.WORKING_POINTS)
    assert calls["summary"] == tmp_path / ("custom.json" if extended else "summary.json")
    assert ("report" in calls) == extended


def test_help_needs_no_ml_tracking_or_acts(tmp_path):
    script = Path(__file__).parents[1] / "scripts/run_eval.py"
    environment = dict(os.environ, PYTHONPATH=str(script.parents[1] / "src"))
    result = subprocess.run(
        [sys.executable, "-S", str(script), "--help"], capture_output=True, text=True, env=environment
    )
    assert result.returncode == 0, result.stderr
    assert "--selections" in result.stdout
