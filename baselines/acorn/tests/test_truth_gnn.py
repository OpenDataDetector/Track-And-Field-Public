"""Adapter unit tests; Acorn itself is only needed for the container smoke run."""

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

sys.path.insert(0, str(Path(__file__).parents[1]))
from adapter import run
from adapter.truth_gnn import set_truth_scores


@pytest.mark.parametrize("labels", [[True, False, True], [1, 0, 1], [1.0, 0.0, 1.0], []])
def test_truth_scores_preserve_graph(labels):
    edges = torch.tensor([[0, 1, 3], [1, 2, 4]])[:, :len(labels)]
    graph = SimpleNamespace(edge_index=edges, edge_y=torch.tensor(labels),
                            hit_id=torch.tensor([12, 18, 22, 40, 41]), event_id=[7])
    set_truth_scores(graph)
    assert graph.edge_index is edges
    assert graph.hit_id.tolist() == [12, 18, 22, 40, 41]
    assert graph.event_id == [7]
    assert graph.edge_scores.dtype == torch.float32
    assert graph.edge_scores.tolist() == [float(x) for x in labels]
    if labels:
        graph.edge_scores[0] = 0
        assert graph.edge_y[0] == 1


@pytest.mark.parametrize("labels", [None, [1], [[1, 0]], [1, 0.5], [1, float("nan")], [1, -1]])
def test_invalid_truth_labels(labels):
    graph = SimpleNamespace(edge_index=torch.tensor([[0, 1], [1, 2]]))
    if labels is not None:
        graph.edge_y = torch.tensor(labels)
    with pytest.raises(ValueError, match="edge_y"):
        set_truth_scores(graph)


def cli_args(tmp_path):
    return ["--max-events", "2", "--out", str(tmp_path / "out"),
            "--models-dir", str(tmp_path), "--module-map-name", "map.root", "--data-dir", str(tmp_path)]


def test_checkpoint_only_required_for_full_mode(tmp_path):
    assert run._parse_args(cli_args(tmp_path) + ["--gnn-mode", "truth"]).checkpoint_name is None
    with pytest.raises(SystemExit):
        run._parse_args(cli_args(tmp_path))
    assert run._parse_args(cli_args(tmp_path) + ["--checkpoint-name", "gnn.ckpt"]).gnn_mode == "full"


@pytest.mark.parametrize("cut", ["0", "1", "-1", "nan"])
def test_truth_requires_binary_separating_cut(tmp_path, cut):
    with pytest.raises(SystemExit):
        run._parse_args(cli_args(tmp_path) + ["--gnn-mode", "truth", "--score-cut", cut])


@pytest.mark.parametrize("mode", ["full", "truth"])
def test_stage_routing(tmp_path, monkeypatch, mode):
    args = run._parse_args(cli_args(tmp_path) + ["--gnn-mode", mode, "--checkpoint-name", "gnn.ckpt"])
    monkeypatch.setitem(sys.modules, "acorn.core.infer_stage", SimpleNamespace(infer=object()))
    calls = []
    monkeypatch.setattr(run, "_run_stage", lambda infer, cfgdir, name, config, **kw: calls.append((name, config, kw)))
    monkeypatch.setattr(run, "_count_pyg", lambda path: 2)
    truth_calls = []
    monkeypatch.setattr(run, "write_truth_graphs", lambda src, dst: truth_calls.append((src, dst)))
    dirs = {name: tmp_path / name for name in run._STAGES}
    run._run_pipeline(args, tmp_path / "gnn.ckpt", tmp_path / "map.root", tmp_path / "hits",
                      tmp_path / "particles", tmp_path / "configs", dirs)
    assert [c[0] for c in calls] == (["data_reader", "module_map", "gnn", "track_building"]
                                    if mode == "full" else ["data_reader", "module_map", "track_building"])
    assert bool(truth_calls) == (mode == "truth")
    assert calls[-1][1]["input_dir"] == str(dirs["gnn"])


def module_map_stage_config(tmp_path, monkeypatch, *extra):
    args = run._parse_args(cli_args(tmp_path) + ["--checkpoint-name", "gnn.ckpt", *extra])
    monkeypatch.setitem(sys.modules, "acorn.core.infer_stage", SimpleNamespace(infer=object()))
    calls = {}
    monkeypatch.setattr(run, "_run_stage", lambda infer, cfgdir, name, config, **kw: calls.setdefault(name, config))
    monkeypatch.setattr(run, "_count_pyg", lambda path: 2)
    dirs = {name: tmp_path / name for name in run._STAGES}
    run._run_pipeline(args, tmp_path / "gnn.ckpt", tmp_path / "maps/mm.triplets.root", tmp_path / "hits",
                      tmp_path / "particles", tmp_path / "configs", dirs)
    return calls["module_map"]


def test_default_graph_builder_is_pymodulemap(tmp_path, monkeypatch):
    config = module_map_stage_config(tmp_path, monkeypatch)
    assert config["model"] == "PyModuleMap"
    assert config["module_map"]["path"] == str(tmp_path / "maps/mm.triplets.root")


def test_pymmg_graph_builder_uses_pattern_path(tmp_path, monkeypatch):
    config = module_map_stage_config(tmp_path, monkeypatch, "--graph-builder", "pymmg")
    assert config["model"] == "PyMMGGraphBuilder"
    assert config["module_map_pattern_path"] == str(tmp_path / "maps/mm")
    assert config["variable_with_prefix"] is True
    assert config["input_dir"] == str(tmp_path / "data_reader")
    assert config["stage_dir"] == str(tmp_path / "module_map")


def test_unknown_graph_builder_rejected(tmp_path):
    with pytest.raises(SystemExit):
        run._parse_args(cli_args(tmp_path) + ["--gnn-mode", "truth", "--graph-builder", "other"])


def test_pymmg_needs_triplets_and_doublets_files(tmp_path):
    triplets = tmp_path / "mm.triplets.root"
    triplets.touch()
    with pytest.raises(FileNotFoundError, match="doublets"):
        run._module_map_pattern(triplets)
    (tmp_path / "mm.doublets.root").touch()
    assert run._module_map_pattern(triplets) == tmp_path / "mm"
    with pytest.raises(ValueError, match="triplets.root"):
        run._module_map_pattern(tmp_path / "mm.root")


@pytest.mark.parametrize("importable", [False, True])
def test_pymmg_import_checked_before_any_stage(tmp_path, monkeypatch, importable):
    (tmp_path / "mm.triplets.root").touch()
    (tmp_path / "mm.doublets.root").touch()
    (tmp_path / "ttbar_pu0_tracker_hits").mkdir()
    (tmp_path / "ttbar_pu0_particles").mkdir()
    args = run._parse_args(["--max-events", "2", "--out", str(tmp_path / "out"), "--models-dir", str(tmp_path),
                            "--module-map-name", "mm.triplets.root", "--data-dir", str(tmp_path),
                            "--gnn-mode", "truth", "--graph-builder", "pymmg"])
    monkeypatch.setattr(run, "_parse_args", lambda: args)
    monkeypatch.setitem(sys.modules, "pymmg", SimpleNamespace() if importable else None)
    pipeline_calls = []

    def stop_after_pipeline(*a):
        pipeline_calls.append(a)
        raise RuntimeError("pipeline reached")

    monkeypatch.setattr(run, "_run_pipeline", stop_after_pipeline)
    if importable:
        with pytest.raises(RuntimeError, match="pipeline reached"):
            run.main()
    else:
        with pytest.raises(ImportError, match="/cvmfs"):
            run.main()
        assert not pipeline_calls


def stage_configs(tmp_path, monkeypatch, *extra):
    args = run._parse_args(cli_args(tmp_path) + ["--checkpoint-name", "gnn.ckpt", *extra])
    monkeypatch.setitem(sys.modules, "acorn.core.infer_stage", SimpleNamespace(infer=object()))
    calls = {}
    monkeypatch.setattr(run, "_run_stage", lambda infer, cfgdir, name, config, **kw: calls.setdefault(name, config))
    monkeypatch.setattr(run, "_count_pyg", lambda path: 2)
    dirs = {name: tmp_path / name for name in run._STAGES}
    run._run_pipeline(args, tmp_path / "gnn.ckpt", tmp_path / "map.root", tmp_path / "hits",
                      tmp_path / "particles", tmp_path / "configs", dirs)
    return calls


def test_default_track_builder_is_connected_components(tmp_path, monkeypatch):
    config = stage_configs(tmp_path, monkeypatch, "--score-cut", "0.3")["track_building"]
    assert config["model"] == "ConnectedComponents"
    assert config["score_cut"] == 0.3


def test_fastwalkthrough_track_builder(tmp_path, monkeypatch):
    config = stage_configs(tmp_path, monkeypatch, "--track-builder", "fastwalkthrough")["track_building"]
    assert config["model"] == "FastWalkthrough"
    assert "score_cut" not in config
    assert {"score_cut_cc", "score_cut_walk", "lookback", "walk_mode"} <= config.keys()
    # One label per hit: the prediction reader reads hit_track_labels as is.
    assert not config.get("reuse_hits", False)
    assert config["save_graph"] is True
    assert config["variable_with_prefix"] is True
    assert config["input_dir"] == str(tmp_path / "gnn")
    assert config["stage_dir"] == str(tmp_path / "track_building")
    assert config["data_split"] == [0, 0, 2]


def test_unknown_track_builder_rejected(tmp_path):
    with pytest.raises(SystemExit):
        run._parse_args(cli_args(tmp_path) + ["--gnn-mode", "truth", "--track-builder", "other"])


def pipeline_calls(tmp_path, monkeypatch, *extra):
    args = run._parse_args(cli_args(tmp_path) + ["--checkpoint-name", "gnn.ckpt", *extra])
    monkeypatch.setitem(sys.modules, "acorn.core.infer_stage", SimpleNamespace(infer=object()))
    monkeypatch.setitem(sys.modules, "acorn.core.eval_stage", SimpleNamespace(evaluate=object()))
    calls = []
    monkeypatch.setattr(run, "_run_stage", lambda infer, cfgdir, name, config, **kw: calls.append(("infer", name, config)))
    monkeypatch.setattr(run, "_run_eval", lambda evaluate, cfgdir, name, config, out, **kw: calls.append(
        ("eval", name, config, out, kw)))
    monkeypatch.setattr(run, "_count_pyg", lambda path: 5)
    dirs = {name: tmp_path / name for name in run._STAGES}
    run._run_pipeline(args, tmp_path / "gnn.ckpt", tmp_path / "map.root", tmp_path / "hits",
                      tmp_path / "particles", tmp_path / "configs", dirs)
    return args, calls


def test_acorn_eval_off_by_default(tmp_path, monkeypatch):
    _, calls = pipeline_calls(tmp_path, monkeypatch)
    assert [c[0] for c in calls] == ["infer"] * 4


def test_acorn_eval_after_each_stage(tmp_path, monkeypatch):
    args, calls = pipeline_calls(tmp_path, monkeypatch, "--acorn-eval-events", "3", "--track-builder", "fastwalkthrough")
    assert [c[:2] for c in calls] == [
        ("infer", "data_reader"),
        ("infer", "module_map"), ("eval", "module_map"),
        ("infer", "gnn"), ("eval", "gnn"), ("eval", "gnn_roc"),
        ("infer", "track_building"), ("eval", "track_building"),
    ]
    evals = {c[1]: c for c in calls if c[0] == "eval"}
    infers = {c[1]: c[2] for c in calls if c[0] == "infer"}
    for name, (_, _, config, out, _) in evals.items():
        stage = name.removesuffix("_roc")
        assert config["plots"], name
        assert config["data_split"] == [0, 0, 3]
        assert config["stage_dir"] == infers[stage]["stage_dir"]
        assert config["model"] == infers[stage]["model"]
        assert out == args.out / "acorn_eval" / stage
    assert list(evals["gnn"][2]["plots"]) == ["graph_scoring_efficiency"]
    assert list(evals["gnn_roc"][2]["plots"]) == ["graph_roc_curve"]
    assert evals["gnn"][4]["checkpoint"] == evals["gnn_roc"][4]["checkpoint"] == str(tmp_path / "gnn.ckpt")
    assert evals["gnn"][2]["score_cut"] == 0.5
    assert {"pt", "eta", "n_true_hits"} <= evals["track_building"][2]["target_tracks"].keys()
    # PyModuleMap saves module_map_<method>_event<id>.pyg; acorn's eval dataset finds them only with this prefix.
    assert evals["module_map"][2]["event_prefix"] == "module_map_meanrms"
    assert "event_prefix" not in infers["module_map"]


def test_pymmg_eval_has_no_pymodulemap_prefix(tmp_path, monkeypatch):
    _, calls = pipeline_calls(tmp_path, monkeypatch, "--acorn-eval-events", "3", "--graph-builder", "pymmg")
    module_map_eval = next(c[2] for c in calls if c[:2] == ("eval", "module_map"))
    assert module_map_eval["model"] == "PyMMGGraphBuilder"
    assert "event_prefix" not in module_map_eval


def test_roc_has_its_own_event_cap(tmp_path, monkeypatch):
    _, calls = pipeline_calls(tmp_path, monkeypatch, "--acorn-eval-events", "5", "--acorn-roc-events", "2")
    splits = {c[1]: c[2]["data_split"] for c in calls if c[0] == "eval"}
    assert splits == {"module_map": [0, 0, 5], "gnn": [0, 0, 5], "gnn_roc": [0, 0, 2], "track_building": [0, 0, 5]}


def test_acorn_eval_capped_by_available_events(tmp_path, monkeypatch):
    _, calls = pipeline_calls(tmp_path, monkeypatch, "--acorn-eval-events", "100")
    assert all(c[2]["data_split"] == [0, 0, 5] for c in calls if c[0] == "eval")


def test_acorn_eval_skips_gnn_in_truth_mode(tmp_path, monkeypatch):
    monkeypatch.setattr(run, "write_truth_graphs", lambda src, dst: None)
    _, calls = pipeline_calls(tmp_path, monkeypatch, "--acorn-eval-events", "3", "--gnn-mode", "truth")
    assert [c[1] for c in calls if c[0] == "eval"] == ["module_map", "track_building"]


def test_run_eval_copies_plots_only(tmp_path):
    stage_dir = tmp_path / "stage"
    (stage_dir / "testset").mkdir(parents=True)
    (stage_dir / "testset" / "event1.pyg").touch()
    seen = []

    def fake_evaluate(cfg_path, verbose=False, checkpoint=None, dataset="valset"):
        seen.append((Path(cfg_path).name, checkpoint, dataset))
        (stage_dir / "eff_pt.png").write_text("png")
        (stage_dir / "results_summary_ATLAS.txt").write_text("eff")

    run._run_eval(fake_evaluate, tmp_path / "configs", "gnn", {"stage_dir": str(stage_dir)},
                  tmp_path / "out" / "gnn", checkpoint="gnn.ckpt")
    assert seen == [("gnn_eval.yaml", "gnn.ckpt", "testset")]
    assert (tmp_path / "configs" / "gnn_eval.yaml").is_file()
    assert sorted(p.name for p in (tmp_path / "out" / "gnn").iterdir()) == ["eff_pt.png", "results_summary_ATLAS.txt"]


def test_truth_run_needs_no_checkpoint_and_records_mode(tmp_path, monkeypatch):
    from tracking_core.schema import read_predictions

    (tmp_path / "map.root").touch()
    (tmp_path / "ttbar_pu0_tracker_hits").mkdir()
    (tmp_path / "ttbar_pu0_particles").mkdir()
    args = run._parse_args(cli_args(tmp_path) + ["--gnn-mode", "truth", "--checkpoint-name", "missing.ckpt"])
    monkeypatch.setattr(run, "_parse_args", lambda: args)
    monkeypatch.setattr(run, "_run_pipeline", lambda *a: None)
    monkeypatch.setattr(run, "_read_track_building_output", lambda path: [
        run.GraphTracks(event_id=7, hit_id=[12, 18, 22], predicted_track_id=[0, 0, -1])])
    run.main()
    predictions, meta = read_predictions(args.out)
    assert predictions["predicted_track_id"].to_list() == [0, 0, -1]
    assert meta.implementation == "baselines:acorn"
    assert meta.config["gnn_mode"] == "truth"
    assert meta.config["checkpoint"] is None
    assert meta.config["track_builder"] == "cc"
    assert meta.config["graph_builder"] == "pymodulemap"


def test_truth_graph_serialization_preserves_paths_and_source(tmp_path, monkeypatch):
    from adapter.truth_gnn import write_truth_graphs

    source = tmp_path / "module_map"
    path = source / "nested/event7.pyg"
    path.parent.mkdir(parents=True)
    original = SimpleNamespace(edge_index=torch.tensor([[0, 1], [1, 2]]), edge_y=torch.tensor([True, False]),
                               hit_id=torch.tensor([12, 18, 22]), event_id=[7])
    torch.save(original, path)
    monkeypatch.setitem(sys.modules, "acorn.utils.loading_utils", SimpleNamespace(
        load_datafiles_in_dir=lambda *a, **kw: [str(path)], load_pyg=torch.load, save_pyg=torch.save))
    write_truth_graphs(source, tmp_path / "truth")
    result = torch.load(tmp_path / "truth/nested/event7.pyg", weights_only=False)
    assert result.edge_scores.tolist() == [1.0, 0.0]
    assert torch.equal(result.edge_index, original.edge_index)
    assert torch.equal(result.hit_id, original.hit_id)
    assert not hasattr(torch.load(path, weights_only=False), "edge_scores")


@pytest.mark.parametrize("event_ids", [["1", "12"], [1, 12], [["1"], ["12"]]])
def test_truth_graphs_keep_multidigit_ids_for_acorn_track_writer(tmp_path, monkeypatch, event_ids):
    from adapter.truth_gnn import write_truth_graphs

    source = tmp_path / "module_map"
    source.mkdir()
    paths = []
    for number, event_id in zip((1, 12), event_ids, strict=True):
        path = source / f"event{number}.pyg"
        torch.save(SimpleNamespace(event_id=event_id, edge_index=torch.tensor([[0], [1]]),
                                   edge_y=torch.tensor([True])), path)
        paths.append(str(path))
    monkeypatch.setitem(sys.modules, "acorn.utils.loading_utils", SimpleNamespace(
        load_datafiles_in_dir=lambda *a, **kw: paths, load_pyg=torch.load, save_pyg=torch.save))
    output = tmp_path / "truth"
    write_truth_graphs(source, output)
    # Acorn's track writer names outputs using graph.event_id[0].
    filenames = {f"event{torch.load(path, weights_only=False).event_id[0]}.pyg"
                 for path in output.glob("*.pyg")}
    assert filenames == {"event1.pyg", "event12.pyg"}
