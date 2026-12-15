"""Choose a shared filter working point on calibration events, then export node indices."""

import argparse
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
import torch
from ml_tracking.experiments.colliderml.paper_model import filter_from_checkpoint

from ..execution import execution_id


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--recall", type=float, default=0.995)
    parser.add_argument(
        "--frozen-calibration",
        type=Path,
        help="Replay this existing threshold with the same checkpoint, without recalibration.",
    )
    args = parser.parse_args()
    execution_id()
    if not torch.cuda.is_available():
        raise SystemExit("Use the pilot budget runner.")
    if (args.out / "calibration.json").exists():
        raise SystemExit("Calibration is immutable; select a fresh output directory.")
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "keep").mkdir(exist_ok=True)
    (args.out / "probabilities").mkdir(exist_ok=True)
    shutil.copyfile(args.checkpoint, args.out / "source_checkpoint.pt")
    state = torch.load(args.out / "source_checkpoint.pt", map_location="cpu", weights_only=False)
    model = filter_from_checkpoint(state).cuda().eval()
    cache = json.loads(args.cache.read_text())

    def evaluate(item):
        inputs, targets = torch.load(item["path"], weights_only=True, mmap=True)
        gpu_inputs = {
            key: tensor.cuda()
            for key, tensor in inputs.items()
            if key.startswith("sihit_") or key == "graph_edge_index"
        }
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(gpu_inputs)["final"]["hit_filter"]["sihit_logit"]
        probability = logits[0].float().sigmoid().cpu().numpy()
        truth = targets["sihit_on_valid_particle"][0].numpy()
        return probability, truth

    validation = []
    signal = []
    for item in cache["splits"]["validation"]:
        probability, truth = evaluate(item)
        np.save(args.out / "probabilities" / f'event{item["event_id"]}.npy', probability)
        validation.append((item, probability, truth))
        signal.append(probability[truth])
    signal = np.concatenate(signal)
    if not len(signal) or not np.isfinite(signal).all():
        raise RuntimeError("Calibration requires finite selected-signal probabilities.")
    threshold = float(np.quantile(signal, 1 - args.recall, method="lower"))
    frozen = None
    if args.frozen_calibration:
        frozen = json.loads(args.frozen_calibration.read_text())
        if frozen['checkpoint_sha256'] != hashlib.sha256((args.out / 'source_checkpoint.pt').read_bytes()).hexdigest():
            raise ValueError('Frozen calibration belongs to another checkpoint.')
        threshold = frozen['threshold']
    report = {
        "checkpoint_sha256": hashlib.sha256((args.out / "source_checkpoint.pt").read_bytes()).hexdigest(),
        "checkpoint_step": state["step"],
        "target_hit_recall": args.recall,
        "window_size": state["config"].get("window_size", 1024),
        "training_config": state["config"],
        "calibration_cache_config": cache["config"],
        "threshold": threshold,
        "source_default_threshold": 0.1,
        "calibration_role": "validation",
        "per_event": [],
        "working_points": {},
    }
    if frozen is not None:
        report.update(
            calibration_role='frozen_validation_replay',
            frozen_calibration={
                'path': str(args.frozen_calibration),
                'sha256': hashlib.sha256(args.frozen_calibration.read_bytes()).hexdigest(),
            },
        )
    for label, cut in (("source_default", 0.1), ("calibrated", threshold)):
        all_hits = kept_hits = signal_hits = kept_signal = 0
        for item, probability, truth in validation:
            keep = probability >= cut
            all_hits += len(keep)
            kept_hits += int(keep.sum())
            signal_hits += int(truth.sum())
            kept_signal += int((keep & truth).sum())
            if label == "calibrated":
                np.save(args.out / "keep" / f'event{item["event_id"]}.npy', np.flatnonzero(keep))
                report["per_event"].append(
                    {
                        "event_id": item["event_id"],
                        "raw_hits": len(keep),
                        "kept_hits": int(keep.sum()),
                        "signal_hits": int(truth.sum()),
                        "kept_signal_hits": int((keep & truth).sum()),
                    }
                )
        report["working_points"][label] = {
            "threshold": cut,
            "kept_fraction": kept_hits / all_hits,
            "hit_recall": kept_signal / signal_hits,
        }
    print(json.dumps(report["working_points"]), flush=True)
    for item in cache["splits"]["train"]:
        probability, _ = evaluate(item)
        np.save(args.out / "keep" / f'event{item["event_id"]}.npy', np.flatnonzero(probability >= threshold))
    (args.out / "calibration.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"Calibrated exports ready: {args.out}", flush=True)


if __name__ == "__main__":
    main()
