"""Mask-ladder inference: canonical predictions, inference time and one-layer own-track reach per arm.

For every arm directory (checkpoint.pt plus a complete, or with --allow-paused a paused, training_state.json):
load the model from its checkpoint (mask variant from config['encoder_mask']; a missing entry is treated as the
historical default, window 512 for vanilla and graph hops 1 for hybrid), infer the first --events validation
events of the arm's own cache under bf16 autocast and write canonical predictions at --object / --mask under
<out>/predictions/<arm>/. The raw validation truth each arm needs for scoring is resolved from the checkpoint
config, the arm's plan JSON, or the cache config, in that order, and recorded.

No metric is computed here. The only evaluation is the common ACTS evaluator (mltr-evaluate,
pilot.score.prediction_run). With --acts it runs for every arm in the torch-free eval env
(--working-points, one run per --acts-min-measurements value) into <out>/acts/min<m>/<arm>/; without it,
run it as a separate CPU step on <out>/predictions/<arm>.

One-layer own-track reach follows infer/graph_reachability.py: for a hit on a particle, the fraction
of its same-particle hits inside the attention field of one encoder layer (window: +-size/2 phi ranks, periodic;
graph: the k-hop closure of the symmetrised module-map graph; graph_window: the union; full: everything;
angle: periodic |dphi| <= half_width radians; graph_angle: the union of the k-hop closure and the angular window).

Outputs: summary.json, summary.md, predictions/<arm>/ (and acts/ with --acts).

Run in the ml_tracking environment:
  python -m ml_tracking.experiments.colliderml.pilot.score.mask_ladder --runs <dir> [<dir> ...] --out <report dir>
No side effects outside --out.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import subprocess
import time

# The hybrid's compiled edge kernel otherwise spawns an inductor worker pool that hangs 300s at exit.
os.environ.setdefault("TORCHINDUCTOR_COMPILE_THREADS", "1")
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import torch
from tracking_core.cli import DEFAULT_MIN_MEASUREMENTS
from tracking_core.schema import RunMeta

from ml_tracking.experiments.colliderml.prediction_writer import CanonicalPredictionWriter

from .. import process
from ..infer.checkpoint import checkpoint_of, load_model
from ..train.loop import move

DEFAULT_MASKS = {"vanilla": {"kind": "window", "size": 512}, "hybrid": {"kind": "graph", "hops": 1}}
SCOPE = (
    "Canonical predictions only (shared-hit assignment, bf16 autocast, canonical prediction writer); scored by the "
    "common ACTS evaluator (mltr-evaluate). Reach: fraction of an on-track hit's own-track hits inside one "
    "encoder layer's attention field, averaged over on-track hits of the inferred events."
)


# Section: arms and their inputs


def discover_arms(run_dirs: list[Path]) -> list[Path]:
    arms = []
    for run_dir in run_dirs:
        if checkpoint_of(run_dir) is not None:
            candidates = [run_dir]
        else:
            candidates = sorted(p for p in run_dir.iterdir() if p.is_dir() and checkpoint_of(p) is not None)
        if not candidates:
            print(f"warning: no arm with a checkpoint under {run_dir}", flush=True)
        arms += candidates
    names = [a.name for a in arms]
    duplicates = sorted({n for n in names if names.count(n) > 1})
    if duplicates:
        raise ValueError(f"Arm names must be unique across --runs; duplicated: {duplicates}")
    return arms


def training_state(arm_dir: Path) -> dict:
    path = arm_dir / "training_state.json"
    if not path.exists():
        return {"state": "running", "step": None, "note": "no training_state.json"}
    return json.loads(path.read_text())


def find_plan(arm_dir: Path) -> Path | None:
    for base in (arm_dir.parent, arm_dir.parent.parent):
        for plans in sorted(base.glob("plans*")):
            candidate = plans / f"{arm_dir.name}.json"
            if candidate.exists():
                return candidate
    return None


def resolve_raw_validation(config: dict, arm_dir: Path, cache: dict) -> tuple[Path, str]:
    """Raw truth directory (hits/, particles/, event_mapping.json) and where it came from."""
    if config.get("raw_validation"):
        return Path(config["raw_validation"]), "checkpoint config"
    plan = find_plan(arm_dir)
    if plan is not None:
        plan_config = json.loads(plan.read_text())
        if plan_config.get("raw_validation"):
            return Path(plan_config["raw_validation"]), f"plan {plan}"
    if cache.get("config", {}).get("raw_validation"):
        return Path(cache["config"]["raw_validation"]), "cache config"
    manifest = cache.get("config", {}).get("manifest")
    if manifest and (Path(manifest).parent / "raw/validation").exists():
        return Path(manifest).parent / "raw/validation", "fallback: raw/validation beside the cache manifest"
    raise ValueError(
        f"{arm_dir}: raw_validation is recorded neither in the checkpoint config, a plan JSON, nor the cache config."
    )


def level_of(config: dict, cache_path: str) -> str:
    match = re.search(r"pu(\d+)", cache_path)
    if match:
        return f"pu{match.group(1)}"
    if "pileup_collisions" in config:
        return f"pu{int(config['pileup_collisions'])}"
    return "pu0"


def mask_of(config: dict) -> tuple[dict, bool]:
    mask = config.get("encoder_mask")
    if mask is None:
        return dict(DEFAULT_MASKS[config["mode"]]), True
    return dict(mask), False


def variant_of(mask: dict, repair: dict | None = None) -> str:
    repair = repair or {}
    oracle = repair.get("graph_oracle")
    if oracle:
        rest = {k: v for k, v in repair.items() if k != "graph_oracle"}
        return (
            variant_of(mask, rest)
            + f"_eff{float(oracle['target_efficiency']) * 100:g}_oth{float(oracle['other_fraction']) * 100:g}"
        )
    keep = float(repair.get("graph_keep_fraction", 1.0))
    if keep < 1:
        return (
            variant_of(mask, {k: v for k, v in repair.items() if k != "graph_keep_fraction"})
            + f"_keep{round(keep * 100):02d}"
        )
    relational = repair.get("relational_encoder")
    if relational:  # mask_plans' edgegeo variants
        name = "edgegeo" + ("persist" if relational.get("persistent_edge_state", True) else "")
        if not relational.get("relative_geometry", False):
            name += "_nogeo"
        if not relational.get("edge_mlp", True):
            name += "_biasonly" if not relational.get("edge_values", True) else "_nomlp"
        elif not relational.get("edge_values", True):
            name += "_novalues"
        return name
    if repair.get("geometric_flex"):
        flex = repair["geometric_flex"]
        name = f"flexgeo{round(float(flex['dphi']) * 100):02d}"
        if float(flex.get("deta", 0.1)) != 0.1:
            name += f"eta{round(float(flex['deta']) * 100):02d}"
        return name + ("" if flex.get("rotary", True) else "_norope")
    if repair.get("rotary_geometry"):
        return variant_of(mask) + "rope"
    kind = mask["kind"]
    if kind == "window":
        return f"window{mask['size']}"
    if kind == "full":
        return "full"
    if kind == "graph":
        return f"graph{mask['hops']}"
    if kind in {"angle", "graph_angle"}:
        width = f"{float(mask['half_width']):g}".replace(".", "")  # 0.1 -> 01, matching mask_ladder_plans' angle01
        if kind == "angle":
            return f"angle{width}"
        return f"graphangle{width}" if mask["hops"] == 1 else f"graph{mask['hops']}angle{width}"
    return f"graphwindow{mask['size']}" if mask["hops"] == 1 else f"graph{mask['hops']}window{mask['size']}"


def mask_key(mask: dict) -> str:
    return json.dumps(mask, sort_keys=True)


# Section: one-layer own-track reach


def load_reach_event(path):
    inputs, targets = torch.load(path, mmap=True, weights_only=True)
    n = int(inputs["sihit_valid"].shape[1])
    edges = inputs["graph_edge_index"].numpy()
    phi = inputs["sihit_phi"][0].numpy()
    indptr, indices = targets["particle_sihit_indptr"].numpy(), targets["particle_sihit_indices"].numpy()
    hit_particle = np.full(n, -1, dtype=np.int64)
    for p in range(len(indptr) - 1):
        hit_particle[indices[indptr[p] : indptr[p + 1]]] = p
    return n, edges, phi, hit_particle


def one_layer_field(mask: dict, n: int, edges, phi, on) -> np.ndarray:
    """Boolean (queries, n): hits inside one encoder layer's attention field of each query hit."""
    kind = mask["kind"]
    field = np.zeros((len(on), n), dtype=bool)
    if kind == "full":
        field[:] = True
        return field
    if kind in {"window", "graph_window"}:
        rank = np.argsort(np.argsort(phi))
        d = np.abs(rank[on][:, None] - rank[None, :])
        d = np.minimum(d, n - d)  # periodic, as the wrapped vanilla encoder sees it
        field |= d <= mask["size"] // 2
    if kind in {"angle", "graph_angle"}:
        dphi = np.abs(phi[on][:, None] - phi[None, :])
        dphi = np.minimum(dphi, 2 * np.pi - dphi)  # periodic angular distance, self always inside
        field |= dphi <= float(mask["half_width"])
        field[np.arange(len(on)), on] = True
    if kind in {"graph", "graph_window", "graph_angle"}:
        a = sp.coo_matrix((np.ones(edges.shape[1]), (edges[0], edges[1])), shape=(n, n)).tocsr()
        a = ((a + a.T) > 0).astype(np.float32) + sp.eye(n, dtype=np.float32, format="csr")
        frontier = sp.csr_matrix((np.ones(len(on)), (np.arange(len(on)), on)), shape=(len(on), n))
        for _ in range(int(mask["hops"])):
            frontier = ((frontier @ a) > 0).astype(np.float32)
        field |= frontier.toarray().astype(bool)
    return field


def one_layer_reach(mask: dict, entries) -> dict:
    """infer/graph_reachability.py's k-hop / window statistics for a single encoder layer, over the given events."""
    reach_sum = size_sum = wrong_sum = 0.0
    queries = 0
    for entry in entries:
        n, edges, phi, hp = load_reach_event(entry["path"])
        on = np.nonzero(hp >= 0)[0]
        same = hp[on][:, None] == hp[None, :]
        same[np.arange(len(on)), on] = False
        n_same = same.sum(1)
        keep = n_same > 0
        on, same, n_same = on[keep], same[keep], n_same[keep]
        field = one_layer_field(mask, n, edges, phi, on)
        reach_sum += ((field & same).sum(1) / n_same).sum()
        size_sum += field.sum(1).sum()
        wrong_sum += (field & ~same & (np.arange(n)[None, :] != on[:, None])).sum(1).sum()
        queries += len(on)
    return {
        "reach": reach_sum / queries,
        "field_size": size_sum / queries,
        "wrong_particle_hits": wrong_sum / queries,
        "query_hits": queries,
        "events": len(entries),
    }


# Section: inference and the optional ACTS step


def run_arm(arm: str, checkpoint: Path, model, config, step, entries, device, out_dir: Path, object_t, mask_t):
    writer = CanonicalPredictionWriter(str(out_dir), object_t, mask_t)
    tick = time.perf_counter()
    for entry in entries:
        inputs, targets = move(torch.load(entry["path"], mmap=True, weights_only=True), device)
        with torch.no_grad(), torch.autocast(device, dtype=torch.bfloat16, enabled=device == "cuda"):
            outputs = model(inputs)
            writer.add_batch(model.predict({"final": outputs["final"]}), (inputs, targets))
        del inputs, targets, outputs
    seconds = time.perf_counter() - tick
    frame = writer.to_frame()
    writer.write(
        RunMeta(
            run_id=f"{arm}-step{step}-validation{len(entries)}",
            implementation=f"ml_tracking:{config['mode']}",
            config={
                "checkpoint": str(checkpoint),
                "step": step,
                "plan_sha256": config.get("plan_sha256"),
                "encoder_mask": config.get("encoder_mask"),
                "object_threshold": object_t,
                "mask_threshold": mask_t,
                "events": [int(e["event_id"]) for e in entries],
            },
            wrote_at=datetime.now(UTC).isoformat(),
        )
    )
    return frame, seconds


def run_acts(arm: str, predictions: Path, raw: Path, events: int, out: Path, min_measurements: int) -> dict:
    """mltr-evaluate --working-points on one arm's predictions, in the torch-free eval env."""
    destination = out / "acts" / f"min{min_measurements}" / arm
    if (destination / "summary.json").exists():
        return {"summary": str(destination / "summary.json"), "reused": True}
    destination.mkdir(parents=True, exist_ok=True)
    command = process.eval_python(
        "score.prediction_run",
        "--predictions",
        predictions,
        "--combined",
        "--raw",
        raw,
        "--events",
        events,
        "--min-measurements",
        min_measurements,
        "--working-points",
        "--out",
        destination,
    )
    environment = dict(os.environ, CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1")
    with (destination.parent / f"{arm}.log").open("w") as log:
        result = subprocess.run(command, env=environment, stdout=log, stderr=subprocess.STDOUT, check=False)
    if result.returncode:
        return {"error": f"mltr-evaluate exited {result.returncode}", "log": str(destination.parent / f"{arm}.log")}
    return {"summary": str(destination / "summary.json")}


# Section: reporting


def write_markdown(report: dict, path: Path):
    lines = [
        f"# Mask ladder: predictions on the first {report['events']} validation events",
        "",
        SCOPE,
        "",
        f"Thresholds object {report['object_threshold']} / mask {report['mask_threshold']}.",
        "",
        "| arm | level | variant | seed | step | state | one-layer reach | field size | inference s | raw truth (source) | notes |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for arm, r in report["arms"].items():
        notes = []
        if r["encoder_mask_assumed"]:
            notes.append("encoder_mask absent in config, historical default assumed")
        if r["state"] != "complete":
            notes.append(f"{r['state']} at step {r['step']}")
        for m, acts in r.get("acts", {}).items():
            notes.append(f"ACTS min{m}: {acts.get('summary') or acts.get('error')}")
        seconds = "n/a" if math.isnan(r["seconds"]) else f"{r['seconds']:.0f}"
        lines.append(
            f"| {arm} | {r['level']} | {r['variant']} | {r['seed']} | {r['step']} | {r['state']} | "
            f"{r['reach']['reach']:.3f} | {r['reach']['field_size']:.0f} | {seconds} | "
            f"{r['raw_validation']} ({r['raw_validation_source']}) | {'; '.join(notes)} |"
        )
    skipped = report.get("skipped", [])
    if skipped:
        lines += ["", "Skipped arms: " + "; ".join(f"{s['arm']} ({s['reason']})" for s in skipped) + "."]
    path.write_text("\n".join(lines) + "\n")


# Section: main


def parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument(
        "--runs", type=Path, nargs="+", required=True, help="arm directories, or directories of arm directories"
    )
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--events", type=int, default=128)
    ap.add_argument("--object", type=float, default=0.3)
    ap.add_argument("--mask", type=float, default=0.5)
    ap.add_argument(
        "--reference", help="Ignored; kept so older driver scripts still parse (the paired bootstrap was removed)."
    )
    ap.add_argument("--allow-paused", action="store_true", help="include arms whose training_state is paused")
    ap.add_argument(
        "--allow-running",
        action="store_true",
        help="include arms with a missing or running training_state (mid-training peek)",
    )
    ap.add_argument(
        "--skip-inference", action="store_true", help="reuse predictions already under --out/predictions/<arm>"
    )
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument(
        "--graph-keep",
        type=float,
        help="Infer with this fraction of module-map edges (graph_attention.keep_edges), "
        "overriding the fraction the arm trained with.",
    )
    ap.add_argument(
        "--acts", action="store_true", help="also run mltr-evaluate --working-points per arm in the eval env"
    )
    ap.add_argument("--acts-min-measurements", type=int, nargs="+", default=[DEFAULT_MIN_MEASUREMENTS])
    return ap


def main():
    args = parser().parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    device = args.device
    # Several models and event-size buckets in one process exceed torch.compile's default recompile limit (8);
    # past it FlexAttention runs its dense eager path (O(hits^2) memory: 112 GiB at PU50), as in step_profile.
    torch._dynamo.config.cache_size_limit = 256
    torch._dynamo.config.accumulated_cache_size_limit = 4096

    report = {
        "written_at": datetime.now(UTC).isoformat(),
        "device": device,
        "scope": SCOPE,
        "events": args.events,
        "object_threshold": args.object,
        "mask_threshold": args.mask,
        "args": {k: str(v) for k, v in vars(args).items()},
        "arms": {},
        "skipped": [],
    }
    reach_cache: dict = {}

    for arm_dir in discover_arms(args.runs):
        arm = arm_dir.name
        state = training_state(arm_dir)
        allowed = (
            state["state"] == "complete"
            or (state["state"] == "paused" and args.allow_paused)
            or (state["state"] not in {"complete", "paused"} and args.allow_running)
        )
        if not allowed:
            report["skipped"].append({"arm": arm, "reason": f"training_state {state['state']}", "dir": str(arm_dir)})
            print(f"skip {arm}: training_state {state['state']}", flush=True)
            continue
        checkpoint = checkpoint_of(arm_dir)
        tick = time.perf_counter()
        model, config, step = load_model(checkpoint, device)
        if args.graph_keep is not None:
            model.graph_keep_fraction = args.graph_keep
        mask, assumed = mask_of(config)
        cache_path = config["cache"]
        cache = json.loads(Path(cache_path).read_text())
        raw, raw_source = resolve_raw_validation(config, arm_dir, cache)
        level = level_of(config, cache_path)
        validation_ids = [int(e["event_id"]) for e in cache["splits"]["validation"]]
        mapping_path = raw / "event_mapping.json"
        if mapping_path.exists():
            mapping = json.loads(mapping_path.read_text())
            if [mapping[str(i)] for i in range(len(validation_ids))] != validation_ids:
                raise ValueError(f"{arm}: cache validation order differs from the raw validation event mapping.")
        entries = cache["splits"]["validation"][: args.events]
        if len(entries) != args.events:
            raise ValueError(f"{arm}: cache has only {len(entries)} validation events.")

        out_dir = args.out / "predictions" / arm
        if args.skip_inference and (out_dir / "predictions.parquet").exists():
            seconds = float("nan")
        else:
            _, seconds = run_arm(arm, checkpoint, model, config, step, entries, device, out_dir, args.object, args.mask)
        del model
        if device == "cuda":
            torch.cuda.empty_cache()

        rkey = (cache_path, mask_key(mask), args.events)
        if rkey not in reach_cache:
            reach_cache[rkey] = one_layer_reach(mask, entries)
        reach = reach_cache[rkey]

        record = {
            "arm": arm,
            "dir": str(arm_dir),
            "checkpoint": str(checkpoint),
            "variant": variant_of(mask, config.get("repair")),
            "encoder_mask": mask,
            "encoder_mask_assumed": assumed,
            "mode": config["mode"],
            "seed": config.get("seed"),
            "level": level,
            "step": step,
            "state": state["state"],
            "training_state": state,
            "planned_steps": config.get("steps"),
            "cache": cache_path,
            "raw_validation": str(raw),
            "raw_validation_source": raw_source,
            "predictions": str(out_dir),
            "seconds": seconds,
            "reach": reach,
            "event_ids": validation_ids[: args.events],
        }
        if args.acts:
            record["acts"] = {
                m: run_acts(arm, out_dir, raw, args.events, args.out, m) for m in args.acts_min_measurements
            }
        report["arms"][arm] = record
        print(
            f"{arm} [{level} {record['variant']} s{record['seed']} step {step} {state['state']}]: "
            f"reach {reach['reach']:.3f} (field {reach['field_size']:.0f}); inference {seconds:.0f}s, "
            f"total {time.perf_counter() - tick:.0f}s; raw truth from {raw_source}",
            flush=True,
        )

    if not report["arms"]:
        raise SystemExit("No arm was inferred.")
    (args.out / "summary.json").write_text(json.dumps(report, indent=1) + "\n")
    write_markdown(report, args.out / "summary.md")
    print(f"wrote {args.out / 'summary.md'}")


if __name__ == "__main__":
    main()
