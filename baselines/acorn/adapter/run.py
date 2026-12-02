"""Adapter entry-point for the acorn baseline's Docker image.

acorn has no pipeline orchestrator: `acorn infer <config.yaml>` runs exactly
one stage, chained to the next by directory (a stage's `stage_dir` becomes
the next stage's `input_dir`) — see the four sequential commands in acorn's
own `examples/Example_1/README.md`. This adapter drives that same four-stage
chain (data_reading -> graph_construction -> edge_classifier -> track_building)
by calling acorn's own per-stage entrypoint, `acorn.core.infer_stage.infer`,
once per stage, then converts the final track-building output into the
canonical `tracking_core.schema` predictions format.

The CLI signature (`--config-id --object-level --split --max-events --out
--run-id`) is the shared one across all baselines so a host-side dispatcher
can call any of them the same way; the remaining flags are acorn-specific.
"""

from __future__ import annotations

import argparse
import os
import shutil
import tempfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml
from tracking_core.schema import RunMeta, write_predictions

from adapter.convert import GraphTracks, graphs_to_predictions
from adapter.truth_gnn import write_truth_graphs

IMPLEMENTATION_NAME = "baselines:acorn"

_CONFIGS_DIR = Path(__file__).resolve().parent.parent / "configs"

# acorn stage order; each stage's stage_dir becomes the next stage's input_dir.
_STAGES = ("data_reader", "module_map", "gnn", "track_building")

_TRIPLETS_SUFFIX = ".triplets.root"


def main() -> None:
    args = _parse_args()

    # acorn's default pyg-saving is gzip-compressed (path + ".gz"). Older acorn
    # builds had a bug where load_datafiles_in_dir globbed only "*.pyg" and
    # missed "*.pyg.gz" entirely (fixed upstream by 'fix-graph-dataset-pygz',
    # merged 2026-07-22, in the pinned image). Force uncompressed output
    # anyway: it's simple, deterministic across acorn versions, and doesn't
    # lean on the newer dual-glob code path being bug-free.
    os.environ["ACORN_SAVE_PYG_UNCOMPRESSED"] = "1"

    checkpoint_path = args.models_dir / args.checkpoint_name if args.gnn_mode == "full" else None
    module_map_path = args.models_dir / args.module_map_name
    if checkpoint_path is not None and not checkpoint_path.is_file():
        raise FileNotFoundError(f"checkpoint not found: {checkpoint_path}")
    if not module_map_path.is_file():
        raise FileNotFoundError(f"module map not found: {module_map_path}")
    if args.graph_builder == "pymmg":
        _module_map_pattern(module_map_path)
        _require_pymmg()

    tracker_hits_dir = args.data_dir / f"{args.config_id}_tracker_hits"
    particles_dir = args.data_dir / f"{args.config_id}_particles"
    if not tracker_hits_dir.is_dir():
        raise FileNotFoundError(f"tracker hits dir not found: {tracker_hits_dir}")
    if not particles_dir.is_dir():
        raise FileNotFoundError(f"particles dir not found: {particles_dir}")

    owns_work_dir = args.work_dir is None
    work_dir = args.work_dir or Path(tempfile.mkdtemp(prefix="acorn-baseline-"))
    work_dir.mkdir(parents=True, exist_ok=True)
    cfg_dir = work_dir / "configs"
    cfg_dir.mkdir(exist_ok=True)
    stage_dirs = {name: work_dir / name for name in _STAGES}

    try:
        _run_pipeline(args, checkpoint_path, module_map_path, tracker_hits_dir, particles_dir, cfg_dir, stage_dirs)

        graphs = list(_read_track_building_output(stage_dirs["track_building"] / "testset"))
        if not graphs:
            print("warning: track_building produced 0 graphs; predictions will be empty")
        predictions = graphs_to_predictions(graphs)

        now = datetime.now(UTC)
        meta = RunMeta(
            run_id=args.run_id or now.strftime("%Y%m%dT%H%M%SZ"),
            implementation=IMPLEMENTATION_NAME,
            config={
                "config_id": args.config_id,
                "object_level": args.object_level,
                "split": args.split,
                "max_events": args.max_events,
                "score_cut": args.score_cut,
                "gnn_mode": args.gnn_mode,
                "checkpoint": args.checkpoint_name if args.gnn_mode == "full" else None,
                "module_map": args.module_map_name,
                "graph_builder": args.graph_builder,
                "track_builder": args.track_builder,
                "acorn_eval_events": args.acorn_eval_events,
                "acorn_roc_events": min(args.acorn_eval_events, args.acorn_roc_events),
                "stage_configs": {path.stem: yaml.safe_load(path.read_text()) for path in sorted(cfg_dir.glob("*.yaml"))},
            },
            wrote_at=now.isoformat(timespec="seconds"),
        )
        pred_path = write_predictions(predictions, args.out, meta)
        print(f"wrote {pred_path}")
    finally:
        if owns_work_dir:
            shutil.rmtree(work_dir, ignore_errors=True)


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config-id", default="ttbar_pu0")
    ap.add_argument("--object-level", default="tracker_hits")
    ap.add_argument("--split", choices=["train", "val", "test"], default="test")
    ap.add_argument(
        "--max-events",
        type=int,
        required=True,
        help=(
            "Number of events to run through acorn. Must not exceed the "
            "number of events present in --data-dir (acorn's ColliderMLReader "
            "assigns exactly this many events to its internal testset and "
            "raises if fewer are available)."
        ),
    )
    ap.add_argument(
        "--out",
        required=True,
        type=Path,
        help="Output directory for predictions.parquet + meta.json",
    )
    ap.add_argument("--run-id", default=None, help="Run id (defaults to a UTC timestamp)")
    ap.add_argument(
        "--models-dir",
        required=True,
        type=Path,
        help="Directory containing the acorn checkpoint + module map (mounted local_models/)",
    )
    ap.add_argument(
        "--checkpoint-name",
        help="GNN checkpoint path, relative to --models-dir (required in full mode)",
    )
    ap.add_argument(
        "--module-map-name",
        required=True,
        help="Module map path, relative to --models-dir",
    )
    ap.add_argument(
        "--data-dir",
        required=True,
        type=Path,
        help=(
            "ColliderML dataset root in HF layout: "
            "<data-dir>/<config-id>_tracker_hits/, <data-dir>/<config-id>_particles/"
        ),
    )
    ap.add_argument(
        "--graph-builder",
        choices=["pymodulemap", "pymmg"],
        default="pymodulemap",
        help=(
            "graph_construction implementation: acorn's pure-python PyModuleMap, or "
            "PyMMGGraphBuilder (needs pymmg importable; --module-map-name must be a "
            "*.triplets.root with its *.doublets.root sibling)"
        ),
    )
    ap.add_argument(
        "--track-builder",
        choices=["cc", "fastwalkthrough"],
        default="cc",
        help=(
            "track_building implementation: ConnectedComponents at --score-cut, or "
            "FastWalkthrough with the cuts in configs/track_building_fastwalkthrough.yaml"
        ),
    )
    ap.add_argument("--score-cut", type=float, default=0.5,
                    help="ConnectedComponents edge-score cut (ignored by FastWalkthrough)")
    ap.add_argument("--gnn-mode", choices=["full", "truth"], default="full",
                    help="Use learned scores or binary truth scores on the existing module-map edges")
    ap.add_argument(
        "--acorn-eval-events",
        type=int,
        default=0,
        help=(
            "Run acorn's own eval plots (configs/eval/*_eval.yaml) after each stage on the first N "
            "events; plots land in <out>/acorn_eval/<stage>/. 0 (default) skips them"
        ),
    )
    ap.add_argument(
        "--acorn-roc-events",
        type=int,
        default=200,
        help=(
            "Event cap for the GNN ROC curve and score distribution (configs/eval/gnn_roc_eval.yaml), "
            "which keep every edge in memory; the other acorn eval plots use --acorn-eval-events"
        ),
    )
    ap.add_argument(
        "--work-dir",
        type=Path,
        default=None,
        help="Scratch dir for intermediate .pyg files (default: a fresh temp dir, removed on exit)",
    )
    args = ap.parse_args(argv)
    if args.gnn_mode == "full" and not args.checkpoint_name:
        ap.error("--checkpoint-name is required for --gnn-mode full")
    if args.gnn_mode == "truth" and not 0 < args.score_cut < 1:
        ap.error("--gnn-mode truth requires 0 < --score-cut < 1")
    return args


def _run_pipeline(
    args: argparse.Namespace,
    checkpoint_path: Path | None,
    module_map_path: Path,
    tracker_hits_dir: Path,
    particles_dir: Path,
    cfg_dir: Path,
    stage_dirs: dict[str, Path],
) -> None:
    # acorn has no pipeline orchestrator of its own; we reuse its per-stage
    # entrypoint (rather than reimplementing its Lightning-vs-plain-stage
    # branching) once per stage, in order.
    from acorn.core.infer_stage import infer as acorn_infer

    acorn_evaluate = None
    if args.acorn_eval_events:
        from acorn.core.eval_stage import evaluate as acorn_evaluate

    def run_eval(name: str, stage_cfg: dict[str, Any], checkpoint: str | None = None, max_events: int | None = None) -> None:
        if acorn_evaluate is None:
            return
        config = {**stage_cfg, **_load_config(f"eval/{name}_eval.yaml")}
        n_events = min(args.acorn_eval_events, max_events or args.acorn_eval_events, stage_cfg["data_split"][2])
        config["data_split"] = [0, 0, n_events]
        if config.get("model") == "PyModuleMap":
            # PyModuleMap saves module_map_<method>_event<id>.pyg; acorn's eval dataset finds them only with this prefix.
            config["event_prefix"] = f"module_map_{config['module_map']['method']}"
        out_dir = args.out / "acorn_eval" / name.removesuffix("_roc")
        _run_eval(acorn_evaluate, cfg_dir, name, config, out_dir, checkpoint=checkpoint)

    data_reader_cfg = _load_config("data_reader.yaml")
    data_reader_cfg.update(
        tracker_hits_dir=str(tracker_hits_dir),
        particles_dir=str(particles_dir),
        stage_dir=str(stage_dirs["data_reader"]),
        data_split=[0, 0, args.max_events],
        max_events=args.max_events,
        random_seed=42,
    )
    _run_stage(acorn_infer, cfg_dir, "data_reader", data_reader_cfg)

    if args.graph_builder == "pymmg":
        module_map_cfg = _load_config("module_map_pymmg.yaml")
        module_map_cfg["module_map_pattern_path"] = str(_strip_triplets_suffix(module_map_path))
    else:
        module_map_cfg = _load_config("module_map.yaml")
        module_map_cfg["module_map"]["path"] = str(module_map_path)
    module_map_cfg.update(
        input_dir=str(stage_dirs["data_reader"]),
        stage_dir=str(stage_dirs["module_map"]),
        data_split=[0, 0, _count_pyg(stage_dirs["data_reader"] / "testset")],
    )
    _run_stage(acorn_infer, cfg_dir, "module_map", module_map_cfg)
    run_eval("module_map", module_map_cfg)

    if args.gnn_mode == "truth":
        write_truth_graphs(stage_dirs["module_map"] / "testset", stage_dirs["gnn"] / "testset")
    else:
        gnn_cfg = _load_config("gnn.yaml")
        gnn_cfg.update(
            input_dir=str(stage_dirs["module_map"]),
            stage_dir=str(stage_dirs["gnn"]),
            data_split=[0, 0, _count_pyg(stage_dirs["module_map"] / "testset")],
            project="acorn-baseline",
            log_wandb=False,
            log_csv=False,
        )
        _run_stage(acorn_infer, cfg_dir, "gnn", gnn_cfg, checkpoint=str(checkpoint_path))
        run_eval("gnn", gnn_cfg, checkpoint=str(checkpoint_path))
        run_eval("gnn_roc", gnn_cfg, checkpoint=str(checkpoint_path), max_events=args.acorn_roc_events)

    if args.track_builder == "fastwalkthrough":
        track_building_cfg = _load_config("track_building_fastwalkthrough.yaml")
    else:
        track_building_cfg = _load_config("track_building.yaml")
        track_building_cfg["score_cut"] = args.score_cut
    track_building_cfg.update(
        input_dir=str(stage_dirs["gnn"]),
        stage_dir=str(stage_dirs["track_building"]),
        data_split=[0, 0, _count_pyg(stage_dirs["gnn"] / "testset")],
    )
    _run_stage(acorn_infer, cfg_dir, "track_building", track_building_cfg)
    run_eval("track_building", track_building_cfg)


def _run_stage(acorn_infer, cfg_dir: Path, name: str, config: dict[str, Any], checkpoint: str | None = None) -> None:
    cfg_path = cfg_dir / f"{name}.yaml"
    cfg_path.write_text(yaml.safe_dump(config))
    acorn_infer(str(cfg_path), verbose=False, checkpoint=checkpoint)


def _run_eval(
    acorn_evaluate, cfg_dir: Path, name: str, config: dict[str, Any], out_dir: Path, checkpoint: str | None = None
) -> None:
    """acorn eval writes its plots and summaries next to the stage's graphs; keep the files, not the graphs."""
    cfg_path = cfg_dir / f"{name}_eval.yaml"
    cfg_path.parent.mkdir(parents=True, exist_ok=True)
    cfg_path.write_text(yaml.safe_dump(config))
    acorn_evaluate(str(cfg_path), verbose=False, checkpoint=checkpoint, dataset="testset")
    out_dir.mkdir(parents=True, exist_ok=True)
    for path in Path(config["stage_dir"]).iterdir():
        if path.is_file():
            shutil.copy2(path, out_dir / path.name)


def _load_config(name: str) -> dict[str, Any]:
    return yaml.safe_load((_CONFIGS_DIR / name).read_text())


def _module_map_pattern(triplets_path: Path) -> Path:
    """pymmg's pattern path: `<pattern>.triplets.root` minus the suffix; both files must exist."""
    if not triplets_path.name.endswith(_TRIPLETS_SUFFIX):
        raise ValueError(f"pymmg needs a *{_TRIPLETS_SUFFIX} module map, got {triplets_path}")
    pattern = _strip_triplets_suffix(triplets_path)
    doublets = pattern.with_name(pattern.name + ".doublets.root")
    if not doublets.is_file():
        raise FileNotFoundError(f"pymmg needs the doublets file next to the triplets: {doublets}")
    return pattern


def _require_pymmg() -> None:
    """Fail before data reading (hours at pu200) rather than at graph_construction."""
    try:
        import pymmg  # noqa: F401
    except ImportError as err:
        raise ImportError(
            "--graph-builder pymmg needs pymmg importable, with /cvmfs (LCG_107_cuda) bound into the "
            "container for its ROOT/Boost/tbb libraries; see baselines/acorn/README.md "
            "(or use the default --graph-builder pymodulemap)"
        ) from err


def _strip_triplets_suffix(path: Path) -> Path:
    return path.with_name(path.name.removesuffix(_TRIPLETS_SUFFIX))


def _count_pyg(directory: Path) -> int:
    """Count *.pyg files the same way acorn's own load_datafiles_in_dir does."""
    return len(list(directory.rglob("*.pyg"))) if directory.is_dir() else 0


def _read_track_building_output(testset_dir: Path):
    """Yield a GraphTracks for every scored .pyg graph acorn wrote."""
    from acorn.utils.loading_utils import load_datafiles_in_dir, load_pyg

    for path in sorted(load_datafiles_in_dir(str(testset_dir), data_name=None, data_num=None)):
        # Host-side read: we only .tolist() these tensors below, so there's
        # no reason to pull them onto GPU. Not a CPU-fallback leftover.
        graph = load_pyg(path, map_location="cpu", weights_only=False)
        event_id = graph.event_id[0] if hasattr(graph.event_id, "__len__") else graph.event_id
        yield GraphTracks(
            event_id=int(event_id),
            hit_id=graph.hit_id.tolist(),
            predicted_track_id=graph.hit_track_labels.tolist(),
        )


if __name__ == "__main__":
    main()
