"""Workers for benchmark_paper_latency.sh. One timed component per process."""

import csv
import hashlib
import json
import math
import os
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
COHORT = Path(__file__).with_name("paper_latency_cohort.tsv")
GNN = "checkpoint.acorn.9n4w1opj.step1616000"
GNN_REV = "7e10a43fb3ad2bfa5a39c1f233e8cd6ec183e51d"
BUILDER_REV = "48b703b63b6eb2a1467e17105f1ec7eb75798315"
NETWORK_TORCH = "2.10.0"


def sha(path):
    with Path(path).open("rb") as stream:
        h = hashlib.sha256()
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
        return h.hexdigest()


def write(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def registry():
    from tracking_core.released_models import Manifest

    return Manifest(ROOT / "models/manifest.json", cache=os.environ.get("MODEL_CACHE"))


def git_head(path):
    return subprocess.check_output(["git", "-C", str(path), "rev-parse", "HEAD"], text=True).strip()


def environment():
    packages = {}
    for name in ("torch", "triton", "hepattn", "flash-attn", "torch-scatter"):
        try:
            packages[name] = version(name)
        except PackageNotFoundError:
            continue
    return packages


def use_acorn(variable, revision):
    path = Path(os.environ[variable]).resolve()
    if git_head(path) != revision:
        raise ValueError(f"{variable} must point to the Acorn checkout at {revision}")
    sys.path.insert(0, str(path))


def manifest(graph_root, raw_root, out):
    import pyarrow.dataset as ds

    ids = dict((int(e), h) for e, h in csv.reader(COHORT.read_text().splitlines(), delimiter="\t"))
    root = Path(raw_root)
    hit_root = next(
        (
            p
            for p in (root / "ttbar_pu200_tracker_hits", root / "reco/tracker_hits", root)
            if p.is_dir() and (p != root or "tracker_hits" in p.name)
        ),
        None,
    )
    if hit_root is None:
        raise ValueError("Raw root must contain ttbar_pu200_tracker_hits or reco/tracker_hits")
    raw = ds.dataset(str(hit_root), format="parquet", exclude_invalid_files=True)
    records = {}
    for batch in raw.to_batches(
        columns=["event_id", "particle_id"],
        filter=ds.field("event_id").isin(list(ids)),
        batch_size=1,
        batch_readahead=0,
        fragment_readahead=1,
    ):
        for eid, hits in zip(batch.column(0), batch.column(1), strict=True):
            key = eid.as_py()
            if key in records:
                raise ValueError(f"Duplicate raw event {key}")
            records[key] = len(hits.values)
    graphs = {}
    for p in Path(graph_root).rglob("event*.pyg.gz"):
        name = p.name[5:-7]
        if name.isdigit() and int(name) in ids:
            if int(name) in graphs:
                raise ValueError(f"Duplicate graph {name}; select the test split")
            graphs[int(name)] = p.resolve()
    entries = []
    for eid, expected in ids.items():
        if eid not in records or eid not in graphs or sha(graphs[eid]) != expected:
            raise ValueError(f"Missing raw event or wrong graph for event {eid}")
        entries.append(dict(event_id=eid, path=str(graphs[eid]), graph_sha256=expected, raw_hits=records[eid]))
    out = Path(out)
    write(out / "manifest.json", dict(splits=dict(diagnostic=entries)))
    driver = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name,uuid,driver_version,memory.total", "--format=csv,noheader"], text=True
    ).splitlines()
    write(
        out / "run.json",
        dict(
            review_commit=git_head(ROOT),
            cohort_sha256=sha(COHORT),
            hardware=driver,
            started_utc=datetime.now(timezone.utc).isoformat(),  # noqa: UP017 - Acorn also imports this module on 3.10
            gnn_revision=GNN_REV,
            builder_revision=BUILDER_REV,
        ),
    )


def flash_backend():
    import flash_attn
    import torch
    from hepattn.models.attention import ATTN_TYPES

    major, minor = torch.cuda.get_device_capability()
    if (major, minor) not in {(8, 0), (8, 9), (9, 0)}:
        raise ValueError(f"Unqualified GPU architecture sm_{major}{minor}")
    if flash_attn.__version__ != "2.8.3" or ATTN_TYPES["flash"] is not flash_attn.flash_attn_func:
        raise ValueError("Expected hepattn to dispatch to flash-attn 2.8.3")
    return "FA2"


def runtime():
    import torch

    if torch.__version__.split("+")[0] != NETWORK_TORCH:
        raise ValueError(f"Expected torch {NETWORK_TORCH}, found {torch.__version__}")
    torch.set_num_threads(4)
    if hasattr(os, "sched_getaffinity"):
        os.sched_setaffinity(0, sorted(os.sched_getaffinity(0))[:4])
    torch.set_num_interop_threads(1)
    torch.manual_seed(42)
    torch.set_float32_matmul_precision("highest")
    torch._inductor.config.triton.max_tiles = 2
    torch._dynamo.config.cache_size_limit = 64


def cached_inputs(work, identity, entries, generate, prefix="keep"):
    """Publish a complete portable selection atomically and verify it on reuse."""
    import torch

    frozen = os.environ.get("PAPER_PREPARED")
    directory = (Path(frozen) if frozen else work / "prepared") / identity
    if not directory.exists():
        if frozen:
            raise FileNotFoundError(f"Missing frozen inputs: {directory}")
        directory.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=directory.parent) as temp:
            stage = Path(temp) / "data"
            stage.mkdir()
            hashes = {}
            for entry, tensor in zip(entries, generate(), strict=True):
                file = stage / f"{prefix}-{entry['event_id']}.pt"
                torch.save(tensor.detach().contiguous().cpu(), file)
                hashes[file.name] = sha(file)
            write(stage / "receipt.json", dict(identity=identity, cohort_sha256=sha(COHORT), files=hashes))
            stage.rename(directory)
    receipt = json.loads((directory / "receipt.json").read_text())
    expected = {f"{prefix}-{e['event_id']}.pt" for e in entries}
    if (
        receipt["identity"] != identity
        or receipt["cohort_sha256"] != sha(COHORT)
        or set(receipt["files"]) != expected
        or any(sha(directory / name) != h for name, h in receipt["files"].items())
    ):
        raise ValueError(f"Invalid prepared inputs at {directory}")
    return directory


def all_hit_indices(entries):
    import torch
    from ml_tracking.experiments.colliderml.graph_data import load_graph

    for entry in entries:
        yield torch.arange(len(load_graph(entry["path"])["hit_id"]))


def keep_indices(entries, checkpoint, calibration):
    import torch
    from ml_tracking.experiments.colliderml.graph_data import adapt_graph, load_graph
    from ml_tracking.experiments.colliderml.paper_model import filter_from_checkpoint
    from tracking_core.benchmarking.execution import forward, inference_models
    from tracking_core.benchmarking.inputs import move_copy

    if sha(checkpoint) != calibration["checkpoint_sha256"]:
        raise ValueError("Filter and calibration disagree")
    model = filter_from_checkpoint(torch.load(checkpoint, map_location="cpu", weights_only=False))
    device = torch.device("cuda:0")
    with inference_models([model], device, True):
        for e in entries:
            inputs, _ = adapt_graph(load_graph(e["path"]), build_masks=False)
            pred = forward(model, move_copy(inputs, device), device, torch.bfloat16)
            scores = pred["final"]["hit_filter"]["sihit_logit"][0].float().sigmoid()
            if not torch.isfinite(scores).all():
                raise ValueError(f"Nonfinite filter scores on event {e['event_id']}")
            yield torch.where(scores >= calibration["threshold"])[0]


def gnn_scores(entries, checkpoint):
    import torch
    from acorn.stages.edge_classifier.edge_classifier_stage import GraphDataset
    from acorn.stages.edge_classifier.models.interaction_gnn import InteractionGNN2
    from adapter.benchmark_gnn import AcornScores
    from adapter.benchmark_inputs import load_graph

    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    config = dict(state["hyper_parameters"], checkpointing=False)
    if config.get("hard_cuts"):
        raise ValueError("Truth-dependent cuts in score preparation")
    model = InteractionGNN2(config)
    model.load_state_dict(state["state_dict"], strict=True)
    model = AcornScores(model).cuda().eval()
    processor = GraphDataset(".", num_events=0, stage="predict", hparams=config, preprocess=True)
    with torch.no_grad():
        for e in entries:
            g = load_graph(e, Path("."))
            edges, ids = g.edge_index.clone(), g.hit_id.clone()
            g = processor.preprocess_event(g)
            if not torch.equal(g.edge_index, edges) or not torch.equal(g.hit_id, ids):
                raise ValueError("GNN preprocessing changed edge or hit order")
            scores = model(g.cuda()).float().reshape(-1)
            if scores.numel() != edges.shape[1] or not torch.isfinite(scores).all():
                raise ValueError("Invalid GNN scores")
            yield scores


def validate_network_result(report, event_ids, smoke):
    repeats = 1 if smoke else 40
    config = report["config"]
    expected = dict(
        autocast_dtype="torch.bfloat16",
        parameter_dtypes=["torch.float32"],
        matmul_allow_tf32=True,
        cudnn_allow_tf32=True,
        num_threads=4,
        warmup_sweeps=1 if smoke else 5,
        measured_sweeps=repeats,
        shuffle_seed=42,
    )
    if config["torch"].split("+")[0] != NETWORK_TORCH or any(config[k] != v for k, v in expected.items()):
        raise ValueError("Network runtime differs from the paper protocol")
    if report["compilation_observed"] or report["warmup_compiler_counter_delta"]["unique_graphs"] < 1:
        raise ValueError("Expected compilation during warm-up only")
    events = report["events"]
    if [e["event_id"] for e in events] != event_ids or len(set(event_ids)) != len(event_ids):
        raise ValueError("Measured events differ from the required unique cohort")
    for event in events:
        if event["compilation_observed"] != [False] * repeats:
            raise ValueError("Compilation observed during measurement")
        for clock in ("cuda_ms", "wall_ms"):
            samples = event[clock]
            if len(samples) != repeats or any(not math.isfinite(t) or t <= 0 for t in samples):
                raise ValueError(f"Incomplete or invalid {clock} samples")


def network(out, work, smoke, row, architecture, artifact, *selection):
    runtime()
    reg = registry()
    checkpoint = reg.resolve(artifact, download=True)
    manifest_path = out / "manifest.json"
    entries = json.loads(manifest_path.read_text())["splits"]["diagnostic"]
    args = [
        "--checkpoint",
        str(checkpoint),
        "--manifest",
        str(manifest_path),
        "--out",
        str(out / row),
        "--precision",
        "bf16",
        "--allow-tf32",
        "--warmup",
        "1" if smoke else "5",
        "--repeats",
        "1" if smoke else "40",
    ]
    attn = None
    prepared = None
    if architecture == "acorn":
        use_acorn("PAPER_GNN_SOURCE", GNN_REV)
        from adapter.benchmark_gnn import main

        args += ["--backend", "compile"]
    else:
        from ml_tracking.experiments.colliderml.inference_benchmark import main

        if architecture in ("flash-filter", "vanilla"):
            attn = flash_backend()
        args += ["--compile", "--architecture", "filter" if architecture == "flash-filter" else architecture]
        if selection == ("all-hits",):
            prepared = cached_inputs(work, "all-hits", entries, lambda: all_hit_indices(entries))
        elif selection:
            (calibration_id,) = selection
            (source_id,) = reg.artifacts[calibration_id]["depends_on"]
            source = reg.resolve(source_id, download=True)
            calibration = json.loads(reg.resolve(calibration_id, download=True).read_text())
            prepared = cached_inputs(
                work, calibration_id, entries, lambda: keep_indices(entries, source, calibration)
            )
        if prepared:
            args += ["--decoder-masks", "contiguous", "--prepared", str(prepared)]
    main(args)
    path = out / row / "result.json"
    result = json.loads(path.read_text())
    validate_network_result(result, [entry["event_id"] for entry in entries], smoke)
    result["provenance"].update(
        artifact_id=artifact,
        flash_backend=attn,
        max_tiles=2,
        packages=environment(),
        cohort_sha256=sha(COHORT),
        selection_sha256=sha(prepared / "receipt.json") if prepared else None,
    )
    write(path, result)


def algorithm(out, work, smoke, name):
    import torch
    from acorn.utils.loading_utils import load_pyg

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    entries = json.loads((out / "manifest.json").read_text())["splits"]["diagnostic"]

    def graphs():
        for entry in entries:
            eid = entry["event_id"]
            graph = load_pyg(entry["path"], map_location="cpu")
            if int(graph["event_id"]) != eid:
                raise ValueError(f"Wrong graph event {eid}")
            yield eid, graph

    timing = dict(event_ids=[e["event_id"] for e in entries], warmup=1 if smoke else 5, repeats=1 if smoke else 40)
    if name == "modulemap":
        from adapter import benchmark_module_map

        result = benchmark_module_map.measure(graphs(), out / "map", **timing)
    else:
        from adapter import benchmark_track_builder

        scores = Path(os.environ.get("PAPER_PREPARED", work / "prepared")) / GNN
        result = benchmark_track_builder.measure(graphs(), scores, name, **timing)
    result["provenance"]["acorn_revision"] = json.loads((out / "run.json").read_text())["builder_revision"]
    (out / name).mkdir()
    write(out / name / "result.json", result)


def summary(out):
    out = Path(out)
    with (out / "summary.csv").open("w") as stream:
        writer = csv.writer(stream)
        writer.writerow(["component", "status", "clock", "median_ms", "p16_ms", "p84_ms", "backend", "scope"])
        for row, kind, status in csv.reader((out / "rows.tsv").read_text().splitlines(), delimiter="\t"):
            if status == "failed":
                writer.writerow([row, status, "", "", "", "", "", f"{row}.log"])
                continue
            result = json.loads((out / row / "result.json").read_text())
            clock = "wall" if kind == "algorithm" else "cuda"
            spread = result["wall_summary" if clock == "wall" else "summary"]
            provenance = result["provenance"]
            writer.writerow(
                [
                    row,
                    status,
                    clock,
                    *(spread[k] for k in ("median_ms", "p16_ms", "p84_ms")),
                    provenance.get("flash_backend") or provenance.get("backend") or "native",
                    result["scope"],
                ]
            )


if __name__ == "__main__":
    action, *args = sys.argv[1:]
    if action == "manifest":
        manifest(*args)
    elif action == "summary":
        summary(*args)
    else:
        out, work = map(Path, args[:2])
        smoke = bool(int(args[2]))
        if action == "network":
            network(out, work, smoke, *args[3:])
        elif action == "algorithm":
            use_acorn("PAPER_BUILDER_SOURCE", BUILDER_REV)
            algorithm(out, work, smoke, args[3])
        elif action == "scores":
            runtime()
            use_acorn("PAPER_GNN_SOURCE", GNN_REV)
            reg = registry()
            entries = json.loads((out / "manifest.json").read_text())["splits"]["diagnostic"]
            cached_inputs(work, GNN, entries, lambda: gnn_scores(entries, reg.resolve(GNN, download=True)), "scores")
        elif action == "maps":
            reg = registry()
            for kind in ("doublets", "triplets"):
                target = reg.resolve("modulemap.newcuts.selected996-clean." + kind, download=True)
                (out / f"map.{kind}.root").symlink_to(target)
        else:
            raise ValueError(f"Unknown worker action {action}")
