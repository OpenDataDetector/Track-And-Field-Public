"""Export complete-event attention predictions through the existing ColliderML writer.

Writes <out>/event<id>/ canonical predictions with per-event timing and peak memory; score them with
mltr-evaluate (pilot.score.prediction_run, ACTS), the only evaluation.
"""

import argparse
import hashlib
import json
import time
from datetime import UTC, datetime
from pathlib import Path

import torch
from tracking_core.schema import RunMeta

from ml_tracking.experiments.colliderml.graph_data import adapt_graph, load_graph
from ml_tracking.experiments.colliderml.paper_model import filter_from_checkpoint
from ml_tracking.experiments.colliderml.prediction_writer import (
    ASSIGNMENT_POLICIES,
    DEFAULT_ASSIGNMENT_POLICY,
    CanonicalPredictionWriter,
)

from ..execution import execution_id
from .checkpoint import load_model, require_flash_attention


def digest(path):
    """Hex SHA-256 of a file."""
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    """`mltr-infer`: predictions of a tracker checkpoint on the events of a cache manifest (needs CUDA)."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--split", choices=["train", "validation", "test", "diagnostic"], default="validation")
    parser.add_argument("--events", type=int, default=4)
    parser.add_argument(
        "--calibration",
        type=Path,
        help="Frozen filter directory containing calibration.json and source_checkpoint.pt; may be relocated.",
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--object-threshold",
        type=float,
        default=0.2,
        help="Queries with object probability at least this are tracks (default 0.2, the value of "
        "the PU200 results of the paper).",
    )
    parser.add_argument(
        "--mask-threshold",
        type=float,
        default=0.5,
        help="Hits with mask probability at least this join the track (default 0.5).",
    )
    parser.add_argument(
        '--assignment-policy',
        choices=list(ASSIGNMENT_POLICIES),
        default=DEFAULT_ASSIGNMENT_POLICY,
        help="shared (upstream hepattn, default) or the exclusive legacy / object_weighted policies.",
    )
    parser.add_argument(
        '--decoder-masks',
        choices=['contiguous', 'as-trained'],
        default='contiguous',
        help='Contiguous decoder attention masks (fused SDPA; same weights, outputs equal up to bf16 '
        'rounding) or the decoder attention recorded in the checkpoint config.',
    )
    args = parser.parse_args()
    job_id = execution_id()
    if not torch.cuda.is_available():
        raise SystemExit("GPU inference requires CUDA.")
    if args.events < 1 or (args.out / "result.json").exists():
        raise SystemExit("Select a positive event count and a new output directory.")
    torch.set_num_threads(4)
    model, config, training_step = load_model(args.checkpoint, "cuda", decoder_masks=args.decoder_masks)
    manifest = json.loads(args.manifest.read_text())
    if config["cache_config"].get("target_vertices") != manifest.get("target_vertices"):
        raise ValueError("Tracker checkpoint and inference manifest use different vertex selections.")
    if config["scope"] != "complete_events":
        raise ValueError("Cropped diagnostic checkpoints cannot be exported as a full-event trained model.")
    from ml_tracking.experiments.colliderml.filter_contract import uses_filter

    filtered = uses_filter(config, args.calibration)
    filter_model = None
    filter_provenance = {
        "filter_applied": False,
        "filter_checkpoint_sha256": None,
        "filter_calibration_sha256": None,
        "filter_window_size": None,
    }
    if filtered:
        calibration_path = args.calibration / "calibration.json"
        calibration = json.loads(calibration_path.read_text())
        filter_checkpoint = args.calibration / "source_checkpoint.pt"
        if digest(filter_checkpoint) != calibration["checkpoint_sha256"]:
            raise ValueError("Filter calibration checkpoint checksum mismatch.")
        filter_state = torch.load(filter_checkpoint, weights_only=False, map_location="cpu")
        if filter_state["config"].get("encoder", "window") == "window":
            require_flash_attention(f"The hit filter {filter_checkpoint} (window encoder)")
        filter_model = filter_from_checkpoint(filter_state).cuda().eval()
        filter_provenance = {
            "filter_applied": True,
            "filter_checkpoint_sha256": calibration["checkpoint_sha256"],
            "filter_calibration_sha256": digest(calibration_path),
            "filter_window_size": filter_state["config"].get("window_size", 1024),
            "filter_threshold": calibration["threshold"],
        }
        del filter_state
    provenance = {
        "checkpoint_sha256": digest(args.checkpoint),
        "training_step": training_step,
        "training_config": config,
        **filter_provenance,
        "manifest_sha256": digest(args.manifest),
        "split": args.split,
        "scope": "complete_events",
        "precision": "bf16-mixed",
        "object_threshold": args.object_threshold,
        "mask_threshold": args.mask_threshold,
        'assignment_policy': args.assignment_policy,
        "decoder_masks": args.decoder_masks,
        "gpu": torch.cuda.get_device_name(),
        "job_id": job_id,
        "timing_note": "Per-event observed time; first event includes kernel warmup. Cached graph construction excluded.",
        "timing_version": "v2: filter_seconds includes filter input preparation and transfer",
    }
    entries = manifest["splits"][args.split][: args.events]
    if len(entries) != args.events:
        raise ValueError("Manifest has fewer events than requested.")
    args.out.mkdir(parents=True, exist_ok=True)
    records = []
    for entry in entries:
        tick = time.perf_counter()
        graph = load_graph(entry["path"])
        load_seconds = time.perf_counter() - tick
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        keep = None
        filter_seconds = 0.0
        if filter_model is not None:
            tick = time.perf_counter()
            source_inputs, _ = adapt_graph(graph, build_masks=False)
            filter_inputs = {
                key: value.cuda()
                for key, value in source_inputs.items()
                if key.startswith("sihit_") or key == "graph_edge_index"
            }
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                filter_logits = filter_model(filter_inputs)["final"]["hit_filter"]["sihit_logit"]
            keep = torch.where(filter_logits[0].float().sigmoid() >= calibration["threshold"])[0].cpu()
            torch.cuda.synchronize()
            filter_seconds = time.perf_counter() - tick
            del filter_inputs, filter_logits, source_inputs
        tick = time.perf_counter()
        inputs, targets = adapt_graph(graph, keep_ids=keep, build_masks=False)
        if config.get('repair', {}).get('geometry'):
            from ml_tracking.experiments.colliderml.repair_model import attach_sidecar

            sidecar = torch.load(
                Path(config['repair_sidecars']) / f"event{int(graph['event_id'])}.pt", weights_only=True
            )
            inputs, targets = attach_sidecar((inputs, targets), sidecar, {'geometry': True})
        gpu_inputs = {key: value.cuda() for key, value in inputs.items() if key != "raw_hit_ids"}
        torch.cuda.synchronize()
        graph_prepare_seconds = time.perf_counter() - tick
        tick = time.perf_counter()
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            outputs = model(gpu_inputs)
        # Release intermediate outputs before constructing final probabilities.
        final_outputs = {"final": outputs["final"]}
        del outputs
        predictions = model.predict(final_outputs)
        torch.cuda.synchronize()
        tracker_seconds = time.perf_counter() - tick
        event_id = int(graph["event_id"])
        tick = time.perf_counter()
        writer = CanonicalPredictionWriter(
            str(args.out / f"event{event_id}"), args.object_threshold, args.mask_threshold, args.assignment_policy
        )
        writer.add_batch(predictions, (inputs, targets))
        record = {
            "event_id": event_id,
            "raw_hits": len(graph["hit_id"]),
            "retained_hits": inputs["sihit_valid"].shape[-1],
            "edges": inputs["graph_edge_index"].shape[-1],
            "load_seconds": load_seconds,
            "filter_seconds": filter_seconds,
            "graph_prepare_seconds": graph_prepare_seconds,
            "tracker_seconds": tracker_seconds,
            "track_assignment_seconds": time.perf_counter() - tick,
            "peak_memory_gb": torch.cuda.max_memory_allocated() / 1e9,
        }
        writer.write(
            RunMeta(
                run_id=f"{args.out.name}-event{event_id}",
                implementation="ml_tracking:" + config["mode"],
                config={**provenance, "event": record},
                wrote_at=datetime.now(UTC).isoformat(),
            )
        )
        records.append(record)
        (args.out / "progress.json").write_text(json.dumps(records, indent=2) + "\n")
        print(json.dumps(record), flush=True)
        del graph, inputs, targets, gpu_inputs, final_outputs, predictions, writer
    (args.out / "result.json").write_text(json.dumps({**provenance, "events": records}, indent=2) + "\n")


if __name__ == "__main__":
    main()
