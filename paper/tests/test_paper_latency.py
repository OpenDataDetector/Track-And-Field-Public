import csv
import gzip
import json
import runpy
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "benchmark_paper_latency.sh"


def test_network_result_requires_warmed_timing_on_the_requested_events():
    validate = runpy.run_path(str(SCRIPT.with_name("paper_latency.py")))["validate_network_result"]
    event = dict(event_id=35, compilation_observed=[False], cuda_ms=[1.0], wall_ms=[1.1])
    report = dict(
        config=dict(
            torch="2.10.0+cu130",
            autocast_dtype="torch.bfloat16",
            parameter_dtypes=["torch.float32"],
            matmul_allow_tf32=True,
            cudnn_allow_tf32=True,
            num_threads=4,
            warmup_sweeps=1,
            measured_sweeps=1,
            shuffle_seed=42,
        ),
        events=[event],
        compilation_observed=False,
        warmup_compiler_counter_delta={"unique_graphs": 1},
    )
    validate(report, [35], smoke=True)
    for changed in (
        {"config": {**report["config"], "torch": "2.11.0"}},
        {"warmup_compiler_counter_delta": {"unique_graphs": 0}},
        {"compilation_observed": True},
        {"events": []},
        {"events": [{**event, "event_id": 36}]},
        {"events": [{**event, "compilation_observed": [True]}]},
        {"events": [{**event, "cuda_ms": []}]},
        {"events": [{**event, "wall_ms": [float("nan")]}]},
    ):
        with pytest.raises(ValueError):
            validate({**report, **changed}, [35], smoke=True)


@pytest.mark.parametrize("capability", [(8, 0), (8, 9), (9, 0)])
def test_common_flash_backend(capability, monkeypatch):
    func = object()
    flash = SimpleNamespace(__version__="2.8.3", flash_attn_func=func)
    dispatch = {"flash": func}
    monkeypatch.setitem(
        sys.modules, "torch", SimpleNamespace(cuda=SimpleNamespace(get_device_capability=lambda: capability))
    )
    monkeypatch.setitem(sys.modules, "flash_attn", flash)
    monkeypatch.setitem(sys.modules, "hepattn.models.attention", SimpleNamespace(ATTN_TYPES=dispatch))
    check = runpy.run_path(str(SCRIPT.with_name("paper_latency.py")))["flash_backend"]
    assert check() == "FA2"
    flash.__version__ = "2.8.2"
    with pytest.raises(ValueError):
        check()
    flash.__version__ = "2.8.3"
    dispatch["flash"] = object()
    with pytest.raises(ValueError):
        check()


def test_component_selection_without_gpu():
    listing = subprocess.check_output(["bash", SCRIPT, "--list"], text=True).splitlines()
    assert len(listing) == len(set(listing)) == 16
    assert set(listing) == {
        "modulemap",
        "gnn128",
        "edge_filter",
        "flex_filter",
        "published_filter",
        "edgegeo",
        "edgegeo_dynknn",
        "edgegeo_nofilter",
        "flexgeo_nofilter",
        "flexgeo",
        "flexgeo_edge",
        "vanilla512",
        "vanilla2048",
        "cc",
        "ccjr",
        "fastwalk",
    }
    assert subprocess.check_output(["bash", SCRIPT, "--list", "--only", "ccjr"], text=True) == "ccjr\n"
    assert subprocess.run(["bash", SCRIPT, "--list", "--only", "missing"]).returncode != 0


def test_all_hits_selects_graph_positions_in_original_order(tmp_path):
    torch = pytest.importorskip("torch")
    pytest.importorskip("ml_tracking.experiments.colliderml.graph_data")
    worker = runpy.run_path(str(SCRIPT.with_name("paper_latency.py")))
    entries = []
    for index, hit_ids in enumerate(([802, 11, 36], [98])):
        path = tmp_path / f"event{index}.pyg.gz"
        with gzip.open(path, "wb") as stream:
            torch.save({"hit_id": torch.tensor(hit_ids)}, stream)
        entries.append({"path": path})
    assert [ids.tolist() for ids in worker["all_hit_indices"](entries)] == [[0, 1, 2], [0]]


def test_extra_checkpoint_needs_only_a_declaration(tmp_path):
    launcher = tmp_path / "suite.sh"
    (tmp_path / "run_paper_latency.py").symlink_to(SCRIPT.with_name("run_paper_latency.py"))
    text = SCRIPT.read_text().replace(
        "algorithm modulemap\n",
        "network new512 vanilla checkpoint.example calibration.example\nalgorithm modulemap\n",
    )
    launcher.write_text(text)
    assert subprocess.check_output(["bash", launcher, "--list", "--only", "new512"], text=True) == "new512\n"


def test_failed_preparation_skips_only_that_component(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(SCRIPT.parent))
    import run_paper_latency as suite

    calls = []
    out = tmp_path / "results"
    monkeypatch.setenv("PAPER_ACORN_RUNNER", "acorn-runner")

    def worker(cmd, **kwargs):
        action = cmd[cmd.index(suite.WORKER) + 1]
        calls.append((cmd[0], action))
        if action == "scores":
            raise subprocess.CalledProcessError(1, cmd)
        if action in ("algorithm", "network"):
            row = cmd[cmd.index(suite.WORKER) + 5]
            spread = dict(median_ms=2, p16_ms=1, p84_ms=3)
            (out / row).mkdir()
            (out / row / "result.json").write_text(
                json.dumps(dict(summary=spread, wall_summary=spread, provenance={}, scope="test"))
            )

    monkeypatch.setattr(suite.subprocess, "run", worker)
    args = ["--raw", ".", "--graphs", ".", "--out", str(out), "--work", str(tmp_path / "work"), "--smoke"]
    assert suite.main(args, ["algorithm cc", "algorithm modulemap", "network gnn128 acorn checkpoint"]) == 1
    assert calls == [
        ("uv", "manifest"),
        ("uv", "scores"),
        ("uv", "maps"),
        ("acorn-runner", "algorithm"),
        ("uv", "network"),
    ]
    with (out / "summary.csv").open() as stream:
        assert [(r["component"], r["status"]) for r in csv.DictReader(stream)] == [
            ("cc", "failed"),
            ("modulemap", "ok"),
            ("gnn128", "ok"),
        ]
    assert "scores" in (out / "cc.log").read_text()


def test_frozen_scores_are_verified_before_reuse(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")

    worker = runpy.run_path(str(SCRIPT.with_name("paper_latency.py")))
    entries = [{"event_id": 35}]
    cached = worker["cached_inputs"]
    monkeypatch.delenv("PAPER_PREPARED", raising=False)
    path = cached(tmp_path, "checkpoint.example", entries, lambda: [torch.tensor([0.5])], "scores")
    monkeypatch.setenv("PAPER_PREPARED", str(path.parent))

    def unexpected():
        pytest.fail("Attempted to regenerate frozen inputs")

    assert cached(tmp_path, "checkpoint.example", entries, unexpected, "scores") == path
    (path / "scores-35.pt").write_bytes(b"incomplete transfer")
    with pytest.raises(ValueError, match="Invalid prepared inputs"):
        cached(tmp_path, "checkpoint.example", entries, unexpected, "scores")
