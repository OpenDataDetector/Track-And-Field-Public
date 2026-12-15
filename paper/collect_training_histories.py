"""Collect the PU200 MaskFormer training histories into results/compute-performance.

Each model follows the update history of its 84,000-update checkpoint as a chain of run segments (CHAINS). A point is
the saved checkpoint of that update evaluated on the 128 development events of the in-loop validation (the GNN
history cohort, results/hit-filter/graph-calibration.json.zst) with shared hit assignment (object 0.2, mask 0.5) and
scored with ACTS. Its efficiencies are the technical tight pre-fit efficiency over all pT and for pT >= 10 GeV (all
targets minus the trackeff_vs_pT bins below 10 GeV, so targets above the last bin edge are included).

Time sums the logged update times of the run segments (`step_seconds`, logged every 50 updates on rank 0, times the
update gap) over four A100s, interpolated linearly to the evaluated update. An update logged twice, because a run
was restarted from an earlier checkpoint, counts once with its last logged time. Data loading, validation,
checkpointing and restarts are not included.

Writes training-histories-pu200.csv (one row per evaluated checkpoint) and training-time-pu200.csv (cumulative time
at the boundaries of every chain segment, used for the per-run cost per update).

Inputs (not in the repository):
  RUNS/<run>/metrics.jsonl                       training metrics of each run segment
  EVALUATIONS/<run>/step-<update>/inference.json shared-assignment inference record of each checkpoint
  EVALUATIONS/<run>/step-<update>/evaluation     ACTS evaluation (summary.json, histograms.pkl) of each checkpoint

PYTHONPATH=packages/tracking_core/src uv run --locked --only-group paper \
  python paper/collect_training_histories.py RUNS EVALUATIONS paper/results/compute-performance
"""

import argparse
import csv
import json
import re
from pathlib import Path

import zstandard
from tracking_core import summary

ROOT = Path(__file__).resolve().parent
COHORT = ROOT / "results/hit-filter/graph-calibration.json.zst"
GPUS = 4
CHAINS = {
    "EdgeGeo": [("pl_eg_pu200_bg2_s42", 0, 63000), ("pl_eg_pu200_ext84k", 63000, 84000)],
    "FlexGeo": [("pl_fg_pu200_bg2_s42", 0, 63000), ("pl_fg_pu200_ext84k", 63000, 84000)],
    "FlexGeo, edge-aware filter (from 63k)": [
        ("pl_fg_pu200_bg2_s42", 0, 63000),
        ("pl_fg_pu200_ft_edgefilter", 63000, 84000),
    ],
    "MaskFormer window 512": [("pl_va_pu200_bg2_s42", 0, 69000)],
    "MaskFormer window 2048 (from 49k)": [
        ("pl_va_pu200_bg2_s42", 0, 49000),
        ("pl_va_pu200_bg2_s42_w2048", 49000, 63000),
        ("pl_va_pu200_w2048_ft_published", 63000, 84000),
    ],
}
# Models drawn only after their branch update; earlier points are the parent's curve.
FIRST_UPDATE = {"FlexGeo, edge-aware filter (from 63k)": 63000, "MaskFormer window 2048 (from 49k)": 49000}
FIELDS = [
    "model",
    "cumulative_a100_gpu_hours",
    "tight_eff_all_pt_pct",
    "tight_eff_pt_ge_10_gev_pct",
    "global_step",
    "tight_matched_all_pt",
    "targets_all_pt",
    "tight_matched_pt_ge_10_gev",
    "targets_pt_ge_10_gev",
    "checkpoint_sha256",
]
TIME_FIELDS = ["model", "global_step", "cumulative_a100_gpu_hours"]
POLICY = {"assignment_policy": "shared", "object_threshold": 0.2, "mask_threshold": 0.5}


def cohort_events():
    with zstandard.open(COHORT, "rt", encoding="utf-8") as stream:
        return sorted(int(event["event_id"]) for event in json.load(stream)["per_event"])


def update_times(metrics):
    """(update, step_seconds) per logged update, sorted; a repeated update keeps its last logged time."""
    seconds = {}
    with metrics.open() as stream:
        for line in stream:
            record = json.loads(line)
            if "step_seconds" in record:
                seconds[int(record["step"])] = float(record["step_seconds"])
    return sorted(seconds.items())


def evaluations(directory, events):
    """{update: (tight matched, targets, tight matched >= 10 GeV, targets >= 10 GeV, checkpoint sha256)} of a run."""
    out = {}
    for step in sorted(directory.glob("step-*")):
        update = int(re.fullmatch(r"step-(\d+)", step.name).group(1))
        record = json.loads((step / "inference.json").read_text())
        settings = {key: record.get(key) for key in POLICY}
        if settings != POLICY or record.get("checkpoint_step") != update:
            raise ValueError(f"{step}: inference {settings}, checkpoint step {record.get('checkpoint_step')}")
        evaluation = step / "evaluation"
        scored = summary.load(evaluation)
        if sorted(int(e) for e in record["events"]) != events or sorted(int(e) for e in scored["events"]) != events:
            raise ValueError(f"{step}: events differ from the 128-event development cohort")
        rates = summary.rates(scored, "proto@tight", selection="technical")["efficiency"]
        bins = summary.binned(evaluation, "proto@tight", "trackeff_vs_pT", selection="technical")
        if bins["lo"][0] > 0:
            raise ValueError(f"{evaluation}: pT bins start at {bins['lo'][0]}")
        low = bins["lo"] < 10.0 - 1e-9
        matched, targets = int(rates["accepted"]), int(rates["total"])
        out[update] = (
            matched,
            targets,
            matched - int(bins["accepted"][low].sum()),
            targets - int(bins["total"][low].sum()),
            record["checkpoint_sha256"],
        )
    return out


def cumulative_seconds(timing):
    """{update: A100 GPU-seconds up to that update} from sorted (update, step_seconds) rows."""
    cumulative, previous, total = {}, 0, 0.0
    for update, seconds in timing:
        total += seconds * (update - previous) * GPUS
        cumulative[update] = total
        previous = update
    return cumulative


def seconds_at(cumulative, update):
    steps = sorted(cumulative)
    lo = max((s for s in steps if s <= update), default=None)
    hi = min((s for s in steps if s >= update), default=None)
    if lo is None:
        return cumulative[hi] * update / hi
    if hi is None or hi == lo:
        return cumulative[lo]
    return cumulative[lo] + (cumulative[hi] - cumulative[lo]) * (update - lo) / (hi - lo)


def collect(runs, evaluated):
    events = cohort_events()
    timings, scores, rows, times = {}, {}, [], []
    for model, chain in CHAINS.items():
        timing, points = [], {}
        for run, lo, hi in chain:
            if run not in timings:
                timings[run] = update_times(runs / run / "metrics.jsonl")
                scores[run] = evaluations(evaluated / run, events)
            timing += [row for row in timings[run] if lo < row[0] <= hi]
            points.update({u: c for u, c in scores[run].items() if lo < u <= hi})
        cumulative = cumulative_seconds(timing)
        for update in sorted({0, *(hi for *_, hi in chain), FIRST_UPDATE.get(model, 0)}):
            hours = seconds_at(cumulative, update) / 3600 if update else 0.0
            times.append({"model": model, "global_step": update, "cumulative_a100_gpu_hours": f"{hours:.3f}"})
        for update in sorted(points):
            if update <= FIRST_UPDATE.get(model, 0):
                continue
            matched, targets, matched_high, targets_high, sha = points[update]
            rows.append(
                {
                    "model": model,
                    "cumulative_a100_gpu_hours": f"{seconds_at(cumulative, update) / 3600:.1f}",
                    "tight_eff_all_pt_pct": f"{100 * matched / targets:.2f}",
                    "tight_eff_pt_ge_10_gev_pct": f"{100 * matched_high / targets_high:.2f}",
                    "global_step": update,
                    "tight_matched_all_pt": matched,
                    "targets_all_pt": targets,
                    "tight_matched_pt_ge_10_gev": matched_high,
                    "targets_pt_ge_10_gev": targets_high,
                    "checkpoint_sha256": sha,
                }
            )
    return rows, times


def write(path, fields, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {len(rows)} rows to {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("runs", type=Path, help="Directory of run directories with metrics.jsonl")
    parser.add_argument("evaluations", type=Path, help="Directory of <run>/step-<update>/{inference.json,evaluation}")
    parser.add_argument("output", type=Path, help="Output directory, normally results/compute-performance")
    args = parser.parse_args()
    rows, times = collect(args.runs, args.evaluations)
    args.output.mkdir(parents=True, exist_ok=True)
    write(args.output / "training-histories-pu200.csv", FIELDS, rows)
    write(args.output / "training-time-pu200.csv", TIME_FIELDS, times)


if __name__ == "__main__":
    main()
