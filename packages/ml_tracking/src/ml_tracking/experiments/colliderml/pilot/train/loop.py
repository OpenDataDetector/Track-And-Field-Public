"""Budgeted small training runs using the pinned model/loss and ColliderML inputs."""
import argparse
import gc
import json
import os
import random
import time
from datetime import UTC, datetime
from pathlib import Path

import torch
from lion_pytorch import Lion

from ml_tracking.experiments.colliderml.graph_attention import target_edge_truth
from ml_tracking.experiments.colliderml.graph_data import materialize_masks
from ml_tracking.experiments.colliderml.paper_model import build_model

from .schedule import event_index, paper_scheduler, restore_rng, rng_state


def move(batch, device):
    inputs, targets = tuple({key: value.to(device) if key not in {"raw_hit_ids", "event_id", "particle_sihit_shape"} else value
                             for key, value in part.items()} for part in batch)
    if "graph_edge_index" in inputs and "particle_sihit_indptr" in targets:
        # Edge truth for the oracle graph study; unused unless a model sets graph_oracle.
        inputs["graph_edge_target"] = target_edge_truth(inputs["graph_edge_index"], targets["particle_sihit_indptr"],
                                                        targets["particle_sihit_indices"], inputs["sihit_valid"].shape[1])
    return inputs, materialize_masks(targets)


def aggregate(losses):
    return sum(value for layer in losses.values() for task in layer.values() for value in task.values())


@torch.no_grad()
def metrics(model, outputs, targets, object_threshold=0.1, mask_threshold=0.5):
    predictions = model.predict({"final": outputs["final"]})["final"]
    objects = predictions["flow_valid"]["flow_valid_prob"][0]
    masks = predictions["flow_sihit_assignment"]["flow_sihit_valid_prob"][0]
    keep = objects >= object_threshold
    assignments = torch.full((masks.shape[-1],), -1, device=masks.device, dtype=torch.long)
    if bool(keep.any()):
        scores, winner = masks[keep].max(dim=0)
        ids = torch.where(keep)[0]
        assignments[scores >= mask_threshold] = ids[winner[scores >= mask_threshold]]
    true = targets["particle_sihit_valid"][0][targets["particle_valid"][0]]
    true_counts = true.sum(-1)
    pred_counts = torch.bincount(assignments[assignments >= 0], minlength=len(objects))
    eligible = pred_counts >= 3
    num_true = len(true_counts)
    intersections = torch.zeros((len(objects), num_true), device=masks.device)
    if num_true:
        truth_index, hit_index = torch.where(true)
        pred_index = assignments[hit_index]
        valid = pred_index >= 0
        flat = pred_index[valid] * num_true + truth_index[valid]
        intersections = torch.bincount(flat, minlength=len(objects) * num_true).reshape(len(objects), num_true)
    matching = ((intersections / true_counts.clamp_min(1)) >= 0.5) & (
        (intersections / pred_counts.clamp_min(1).unsqueeze(-1)) >= 0.5)
    matching &= eligible.unsqueeze(-1)
    if num_true:
        # One predicted track can match only its dominant truth particle. A
        # 50/50 tie must not count twice or create a negative duplicate rate.
        dominant = intersections.argmax(dim=1)
        matching &= torch.arange(num_true, device=masks.device).unsqueeze(0) == dominant.unsqueeze(1)
    found = matching.any(0).sum().item()
    matched_predictions = matching.any(1).sum().item()
    predicted = eligible.sum().item()
    return {
        "efficiency": found / max(num_true, 1),
        "fake_rate": (predicted - matched_predictions) / max(predicted, 1),
        "duplicate_rate": (matched_predictions - found) / max(predicted, 1),
        "found": found, "truth": num_true, "predicted": predicted,
        "matched_predictions": matched_predictions,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--mode", choices=["vanilla", "hybrid"], required=True)
    parser.add_argument("--events", type=int, default=1)
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--dim", type=int, default=64)
    parser.add_argument("--encoder-layers", type=int, default=2)
    parser.add_argument("--decoder-layers", type=int, default=2)
    parser.add_argument("--lr", type=float, default=0.00005)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--log-every", type=int, default=25)
    parser.add_argument("--backend", choices=["flash", "torch"], default="flash")
    parser.add_argument("--decoder-attention", choices=["native", "contiguous"], default="native")
    parser.add_argument("--decoder-chunk-rows", type=int, default=0)
    initialization = parser.add_mutually_exclusive_group()
    initialization.add_argument("--resume", type=Path)
    initialization.add_argument("--initialize-from", type=Path,
                                help="Transfer model weights only; reset next-stage optimizer/schedule/RNG.")
    parser.add_argument("--expand-queries", action="store_true",
                        help="With --initialize-from, preserve learned queries and initialize additional queries freshly.")
    parser.add_argument("--stop-after-steps", type=int,
                        help="Pause after this many updates in this allocation; preserve --steps as scheduler horizon.")
    parser.add_argument("--max-wall-seconds", type=float,
                        help="Pause at an update boundary after this elapsed time, leaving scheduler teardown headroom.")
    parser.add_argument("--schedule", choices=["constant", "paper"], default="paper")
    parser.add_argument("--sparse-matching-costs", action="store_true")
    parser.add_argument("--collect-event-garbage", action="store_true",
                        help="Collect checkpoint/autograd Python cycles between complete events")
    parser.add_argument("--assignment-solver", choices=["scipy", "lap1015_late", "lap1015_late64"], default="scipy")
    args = parser.parse_args()
    if args.expand_queries and not args.initialize_from:
        raise ValueError("Query expansion requires weights-only initialization.")
    if args.events < 1 or args.steps < 1:
        raise ValueError("Events and steps must be positive.")
    if ((args.stop_after_steps is not None and args.stop_after_steps < 1)
            or (args.max_wall_seconds is not None and args.max_wall_seconds <= 0)):
        raise ValueError("Allocation pause limits must be positive.")
    launch_started = time.monotonic()
    if (args.out / "checkpoint.pt").exists() and args.resume is None:
        raise ValueError("Use a new run directory or explicitly resume its checkpoint.")
    if "SLURM_JOB_ID" not in os.environ or not torch.cuda.is_available():
        raise SystemExit("Run inside a Slurm GPU job.")
    torch.set_num_threads(4)
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    cache = json.loads(args.cache.read_text())
    config = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}
    config.update(scope=cache["scope"], cache_config=cache["config"], job_id=os.environ["SLURM_JOB_ID"],
                  truth_scope=cache["config"].get("truth_scope", "acorn_training_legacy"),
                  memory_checkpoints={"encoder": True, "decoder": True, "losses": True},
                  contiguous_decoder_masks=args.decoder_attention == "contiguous", unified_single_input=True,
                  gpu=torch.cuda.get_device_name(), torch=torch.__version__,
                  assignment_solver=args.assignment_solver, compile_disabled=os.environ.get("TORCH_COMPILE_DISABLE") == "1",
                  started_at_utc=datetime.now(UTC).isoformat())
    args.out.mkdir(parents=True, exist_ok=True)
    data = [torch.load(item["path"], weights_only=True, mmap=True)
            for item in cache["splits"]["train"][:args.events]]
    if len(data) != args.events:
        raise SystemExit("Cache has fewer training events than requested.")
    model = build_model(mode=args.mode, num_queries=cache["config"]["queries"], dim=args.dim,
                        encoder_layers=args.encoder_layers, decoder_layers=args.decoder_layers,
                        backend=args.backend, checkpoint_encoder=True,
                        contiguous_decoder_masks=args.decoder_attention == "contiguous",
                        decoder_chunk_rows=args.decoder_chunk_rows,
                        sparse_matching_costs=args.sparse_matching_costs,
                        assignment_solver=args.assignment_solver).cuda()
    from ml_tracking.experiments.colliderml.reference_matcher import solver_provenance
    config["assignment_solver_provenance"] = solver_provenance(args.assignment_solver)
    if args.initialize_from:
        from ml_tracking.experiments.colliderml.initialization import initialize_weights
        config["initialization"] = initialize_weights(model, args.initialize_from, config,
                                                      expand_queries=args.expand_queries)
    optimizer = Lion(model.parameters(), lr=args.lr, weight_decay=1e-5)
    scheduler, schedule_config = (paper_scheduler(optimizer, args.steps, "tracking")
                                  if args.schedule == "paper" else (None, {"lr": args.lr}))
    config.update(schedule_config=schedule_config, event_order="deterministic_epoch_shuffle",
                  diagnostic_metrics="dominant_truth_double_majority; final physics uses common ACTS evaluator")
    start_step = 0
    if args.resume:
        state = torch.load(args.resume, weights_only=False, map_location="cpu")
        if "initialization" in state["config"]:
            config["initialization"] = state["config"]["initialization"]
        if state["config"].get("contiguous_decoder_masks", True) != config["contiguous_decoder_masks"]:
            raise ValueError("Resume must preserve the recorded decoder attention implementation.")
        if state["config"].get("decoder_chunk_rows", 0) != args.decoder_chunk_rows:
            raise ValueError("Resume must preserve decoder row chunking.")
        if state["config"].get("assignment_solver", "scipy") != args.assignment_solver:
            raise ValueError("Resume must preserve the assignment solver.")
        for key in ("mode", "cache", "events", "dim", "encoder_layers", "decoder_layers", "seed", "backend"):
            if config[key] != state["config"][key]:
                raise ValueError(f"Resume must preserve training configuration field {key}.")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        start_step = state["step"]
        if state["config"].get("schedule", "constant") != args.schedule:
            raise ValueError("Resume must preserve the checkpoint learning-rate schedule.")
        if scheduler is not None:
            if state["config"]["steps"] != args.steps:
                raise ValueError("Resume must preserve the predeclared scheduler horizon.")
            scheduler.load_state_dict(state["scheduler"])
        if "rng" in state:
            restore_rng(state["rng"])
        del state
    if start_step >= args.steps:
        raise ValueError("Checkpoint has already reached the requested training horizon.")
    (args.out / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    model.train()
    torch.cuda.reset_peak_memory_stats()
    started = time.monotonic()
    with (args.out / "metrics.jsonl").open("a") as log:
        for step in range(start_step, args.steps):
            resident_before = torch.cuda.memory_allocated() / 1e9
            inputs, targets = move(data[event_index(step, len(data), args.seed)], "cuda")
            optimizer.zero_grad(set_to_none=True)
            torch.cuda.synchronize()
            tick = time.monotonic()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                outputs = model(inputs)
                # Do not retain returned targets in a long-lived underscore:
                # the next event must not keep the previous dense masks alive.
                losses = model.loss(outputs, targets)[0]
                loss = aggregate(losses)
            if not torch.isfinite(loss):
                raise RuntimeError(f"Nonfinite loss at step {step}.")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 0.1)
            step_lr = optimizer.param_groups[0]["lr"]
            optimizer.step()
            if scheduler is not None:
                scheduler.step()
            torch.cuda.synchronize()
            duration = time.monotonic() - tick
            pause_reason = None
            if step + 1 < args.steps:
                if args.stop_after_steps is not None and step + 1 - start_step >= args.stop_after_steps:
                    pause_reason = "allocation_step_limit"
                if args.max_wall_seconds is not None and time.monotonic() - launch_started >= args.max_wall_seconds:
                    pause_reason = "allocation_wall_limit"
            if step % args.log_every == 0 or step + 1 == args.steps or pause_reason:
                record = {"step": step + 1, "loss": float(loss.detach()), "step_seconds": duration,
                          "learning_rate": step_lr,
                          "elapsed_seconds": time.monotonic() - started,
                          "peak_memory_gb": torch.cuda.max_memory_allocated() / 1e9,
                          "resident_before_event_gb": resident_before,
                          "event_id": int(targets["event_id"].item()),
                          "hits": inputs["sihit_valid"].shape[-1],
                          "edges": inputs["graph_edge_index"].shape[-1],
                          **metrics(model, outputs, targets)}
                log.write(json.dumps(record) + "\n")
                log.flush()
                print(json.dumps(record), flush=True)
            if (step + 1) % 100 == 0 or step + 1 == args.steps or pause_reason:
                temporary = args.out / "checkpoint.tmp"
                torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                            "step": step + 1, "config": config,
                            "scheduler": scheduler.state_dict() if scheduler else None,
                            "rng": rng_state()}, temporary)
                temporary.replace(args.out / "checkpoint.pt")
            del outputs, losses, loss, inputs, targets
            if args.collect_event_garbage:
                gc.collect()
            if pause_reason:
                paused = {"state": "paused", "reason": pause_reason, "step": step + 1,
                          "total_steps": args.steps, "job_id": os.environ["SLURM_JOB_ID"],
                          "checkpoint": str(args.out / "checkpoint.pt")}
                (args.out / "training_state.json").write_text(json.dumps(paused, indent=2) + "\n")
                print(json.dumps(paused), flush=True)
                return
    model.eval()
    checkpoint_metrics = []
    with torch.no_grad():
        for batch in data:
            inputs, targets = move(batch, "cuda")
            with torch.autocast("cuda", dtype=torch.bfloat16):
                outputs = model(inputs)
            checkpoint_metrics.append(metrics(model, outputs, targets))
            del inputs, targets, outputs
    record["checkpoint_training_evaluation"] = checkpoint_metrics
    (args.out / "result.json").write_text(json.dumps(record, indent=2) + "\n")
    (args.out / "training_state.json").write_text(json.dumps({"state": "complete", "step": args.steps}) + "\n")


if __name__ == "__main__":
    main()
