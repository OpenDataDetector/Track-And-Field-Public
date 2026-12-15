"""Collect the default-MaskFormer decay-length comparison (window 2,048, PU200) into one condensed JSON.

Three schedules from the same run: the decay 63k to 69k, the paper schedule (constant to 78k, decay to 84k) and a
linear decay 63k to 84k down to 0.1x, held to 90k. Curves are the 128-event in-loop validation; points are the
1,000-event ACTS pre-fit tight technical efficiency (shared assignment) of saved checkpoints. All events are
development events.
"""

import argparse
import contextlib
import hashlib
import json
import math
import os
from pathlib import Path

RUNS = Path(os.path.expandvars("$RUN_ROOT/runs/post-lock/runs"))
MERGED = Path(os.path.expandvars("$SCRATCH/study-scoring-1000/merged"))
SCHEDULES = [
    ("decay_63k_69k", "pl_va_pu200_bg2_s42_w2048", 49000, 69000, [("VA_w2048_69k_shared", 69000)]),
    ("paper_wsd_78k_84k", "pl_va_pu200_w2048_ft_published", 63000, 84000, [("A_va_w2048_published_shared", 84000)]),
    (
        "linear_63k_84k_hold_90k",
        "pl_va_pu200_w2048_lin84k_hold90k",
        63000,
        90000,
        [
            ("VA_w2048_lin_69k_shared", 69000),
            ("VA_w2048_lin_75k_shared", 75000),
            ("VA_w2048_lin_84k_shared", 84000),
            ("VA_w2048_lin_90k_shared", 90000),
        ],
    ),
]


def rows(path):
    out = []
    for line in path.open():
        with contextlib.suppress(json.JSONDecodeError):
            out.append(json.loads(line))
    return out


def finite(value):
    return isinstance(value, (int, float)) and math.isfinite(value)


def point(name, step):
    record = json.loads((MERGED / name / "summary.json").read_text())
    counts = record["inclusive_metrics"]["input"]["proto@tight"]["trackeff_vs_eta"]
    events = sorted(record["events"])
    return {
        "step": step,
        "scored": name,
        "accepted": counts["accepted"],
        "total": counts["total"],
        "tight_efficiency_pct": 100 * counts["accepted"] / counts["total"],
        "events": len(events),
        "event_list_sha256": hashlib.sha256(json.dumps(events).encode()).hexdigest(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    out = {"description": __doc__.strip(), "split": "development", "schedules": []}
    hashes = set()
    for key, run, start, stop, scored in SCHEDULES:
        metrics = rows(RUNS / run / "metrics.jsonl")
        validation = rows(RUNS / run / "validation.jsonl")
        lr = [
            (r["step"], r["lr"])
            for r in metrics
            if finite(r.get("lr")) and start <= r["step"] <= stop and r["step"] % 500 == 0
        ]
        val = [
            (r["step"], r["val128/final_loss"], r.get("val128/acts/proto@tight/efficiency"))
            for r in validation
            if r.get("events") == 128 and finite(r.get("val128/final_loss")) and start <= r["step"] <= stop
        ]
        points = [point(name, step) for name, step in scored]
        hashes.update(p["event_list_sha256"] for p in points)
        out["schedules"].append(
            {
                "key": key,
                "run": run,
                "lr": lr,
                "val128": [
                    {"step": s, "final_loss": loss, "tight_efficiency_pct": None if eff is None else 100 * eff}
                    for s, loss, eff in val
                ],
                "dev1000": points,
            }
        )
    if len(hashes) != 1:
        raise ValueError(f"scored points use different event lists: {hashes}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(out, indent=1) + "\n")
    for s in out["schedules"]:
        print(
            s["key"],
            len(s["lr"]),
            len(s["val128"]),
            [(p["step"], round(p["tight_efficiency_pct"], 2)) for p in s["dev1000"]],
        )


if __name__ == "__main__":
    main()
