"""mltr-evaluate: the one ACTS evaluation of canonical predictions (torch-free; needs the tracking_core eval extra).

One evaluation: check the predictions cover exactly the raw validation events' hits, combine them under
<out>/combined, run tracking_core.eval.dump_eval_histograms (<out>/histograms.pkl) and write
tracking_core.summary.summarize (<out>/summary.json). Defaults: three particle selections in one ACTS pass
(physics: pT > 1 GeV, |eta| < 3, charged, primary, prompt (rho < 2 mm, |z| < 200 mm), no measurement requirement,
the headline; physics_hs: physics, hard scatter only; technical: pT > 1 GeV, |eta| < 3, at least
--min-measurements (7) measurements, as before 2026-10-05), every working point (the default proto/kf levels are
very_loose; proto@loose, proto@tight, proto@perfect and the kf ones are added; levels are named
proto[physics]@tight, technical keeps proto@tight), 4 Sequencer threads, no PDF (--report renders it).

  mltr-evaluate --predictions <dir> [--combined] --raw <raw validation dir> --out <dir> [--events 128]

Direct mode, for ColliderML object directories instead of a prepared raw fixture (no coverage check; the predictions
directory is scored as it is): --hits-dir, --particles-dir [--tracks-dir] [--event-map] with --events.

  mltr-evaluate --predictions <dir> --hits-dir <hits> --particles-dir <particles> --events 8 --out <dir>

Batch mode: --jobs <file> -P <N> runs one evaluation per line, N at a time, each in its own process with its log in
<out>.log, skipping lines whose <out>/summary.json exists. A line is either mltr-evaluate options
(`--predictions X --combined --raw Y --out Z`, merged over the options given next to --jobs) or the five columns of
reports/acts48/jobs.txt (`predictions combined|per-event raw min_measurements out`). Blank lines and `#` comments are
skipped.

--wandb-run <id> writes eval/<set>/<level>/{efficiency,fake_rate,duplicate_rate} (all working points; <set> is
--wandb-set, default the split role) to that run's summary in --wandb-project. The eval environment has no wandb, so
the upload runs in $PILOT_WANDB_PYTHON (default: this interpreter) when wandb cannot be imported here.
"""

import argparse
import json
import os
import shlex
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path

import polars as pl
from tracking_core.cli import add_eval_args, eval_kwargs
from tracking_core.eval import dump_eval_histograms
from tracking_core.schema import RunMeta, check_no_duplicate_pairs, read_predictions, write_predictions
from tracking_core.summary import summarize

from ..paths import REPO

MODULE = "ml_tracking.experiments.colliderml.pilot.score.prediction_run"
WANDB_PROJECT = "/".join(
    p for p in (os.environ.get("WANDB_ENTITY"), os.environ.get("WANDB_PROJECT", "track-and-field")) if p
)
WANDB_PYTHON = sys.executable


def parser():
    """Command-line options of `mltr-evaluate`."""
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--predictions", type=Path)
    p.add_argument("--raw", type=Path, help="Prepared raw fixture (event_mapping.json, hits/, particles/, oracle/).")
    p.add_argument("--hits-dir", type=Path, help="Direct mode: ColliderML tracker-hits object directory.")
    p.add_argument("--particles-dir", type=Path, help="Direct mode: ColliderML particles object directory.")
    p.add_argument(
        "--tracks-dir", type=Path, help="Direct mode: ColliderML tracks directory (adds a reference sample)."
    )
    p.add_argument(
        "--event-map",
        type=Path,
        help="Direct mode: JSON with position_to_event_id, for predictions made on a non-contiguous event selection.",
    )
    p.add_argument(
        "--repo", type=Path, default=REPO, help="Checkout holding config/ (geoid map, ODD json, material map)."
    )
    p.add_argument("--out", type=Path)
    p.add_argument("--split-role", choices=["validation", "test", "diagnostic"], default="validation")
    p.add_argument("--combined", action="store_true", help="Read one canonical combined prediction directory.")
    add_eval_args(p)
    p.add_argument("--report", action="store_true", help="Also render report.pdf from histograms.pkl.")
    p.add_argument("--no-report", action="store_true", help=argparse.SUPPRESS)  # the old opt-out; now the default
    p.add_argument("--wandb-run", help="W&B run id whose summary receives eval/<set>/<level>/... .")
    p.add_argument("--wandb-set", help="<set> in the W&B keys (default: --split-role).")
    p.add_argument("--wandb-project", default=WANDB_PROJECT)
    p.add_argument("--jobs", type=Path, help="Batch mode: one evaluation per line of this file.")
    p.add_argument("-P", "--parallel", type=int, default=1, help="Batch mode: evaluations run at once.")
    return p


# Section: one evaluation


def select_events(raw, events, skip):
    """Position -> event ID of `events` events (all if None) of a raw fixture's event_mapping.json, after `skip`."""
    mapping = {int(key): value for key, value in json.loads((raw / "event_mapping.json").read_text()).items()}
    count = events if events is not None else len(mapping) - skip
    if skip < 0 or count < 1 or skip + count > len(mapping):
        raise ValueError("Requested event range does not fit the raw mapping.")
    if sorted(mapping) != list(range(len(mapping))):
        raise ValueError("Raw event mapping must be contiguous from zero.")
    return dict(sorted(mapping.items())[skip : skip + count])


def combine(args, mapping):
    """Write the selected events' predictions to <out>/combined after checking each covers its raw hits exactly.

    Coverage compares the distinct hit IDs with the raw event; a shared hit (several rows, different tracks) counts once.
    """
    frames, metadata = [], []
    raw_coverage = pl.read_parquet(args.raw / "oracle" / "predictions.parquet", columns=["event_id", "hit_id"])
    raw_coverage = raw_coverage.filter(pl.col("event_id").is_in(list(mapping.values())))
    combined_frame, combined_meta = read_predictions(args.predictions) if args.combined else (None, None)
    if args.combined and set(combined_frame["event_id"].unique().to_list()) != set(mapping.values()):
        raise ValueError("Combined predictions must cover exactly the selected validation events.")
    for event_id in mapping.values():
        if args.combined:
            frame, meta = combined_frame.filter(pl.col("event_id") == event_id), combined_meta
        else:
            frame, meta = read_predictions(args.predictions / f"event{event_id}")
        if frame["event_id"].unique().to_list() != [event_id]:
            raise RuntimeError("Prediction directory and event ID disagree.")
        # Shared hits (one row per track of a hit) are allowed; a repeated (hit, track) row is not.
        try:
            check_no_duplicate_pairs(frame)
        except ValueError as error:
            raise RuntimeError(f"Event {event_id}: {error}") from error
        expected_ids = raw_coverage.filter(pl.col("event_id") == event_id)["hit_id"].unique().sort()
        if not frame["hit_id"].unique().sort().equals(expected_ids):
            raise RuntimeError(f"Predictions for event {event_id} do not cover exactly the raw event hits.")
        frames.append(frame)
        metadata.append(meta)
    write_predictions(
        pl.concat(frames),
        args.out / "combined",
        RunMeta(
            run_id=metadata[0].run_id,
            implementation=metadata[0].implementation,
            config={"source": str(args.predictions), "event_mapping": mapping},
            wrote_at=datetime.now(UTC).isoformat(),
        ),
    )


def missing_inputs(args):
    """Why `args` cannot run one evaluation, or None."""
    if args.predictions is None or args.out is None:
        return "--predictions and --out are required (or --jobs)."
    if args.raw is None and (args.hits_dir is None or args.particles_dir is None or args.num_events is None):
        return "Give --raw, or --hits-dir, --particles-dir and --events (direct mode)."
    if args.raw is not None and (args.hits_dir or args.particles_dir or args.tracks_dir or args.event_map):
        return "--raw and the direct-mode directories are exclusive."
    return None


def evaluate(args):
    """One ACTS evaluation: histograms.pkl and summary.json in `args.out` (optionally report.pdf and the W&B upload);
    returns the summary. `args` are the parsed options of `mltr-evaluate`."""
    if args.num_threads < 1:
        raise ValueError("Need at least one Sequencer thread.")
    args.out.mkdir(parents=True, exist_ok=True)
    common = dict(
        geoid_map=args.repo / "config/geoid_map.csv.zst",
        odd_json=args.repo / "config/odd.json.zst",
        material_map=args.repo / "config/material_map.json.zst",
        **eval_kwargs(args),
        output_pickle=args.out / "histograms.pkl",
    )
    if args.raw is not None:
        mapping = select_events(args.raw, args.num_events, args.skip_events)
        combine(args, mapping)
        common["num_events"] = len(mapping)
        bundle = dump_eval_histograms(
            args.out / "combined",
            hits_dir=args.raw / "hits",
            particles_dir=args.raw / "particles",
            tracks_dir=(args.raw / "tracks") if (args.raw / "tracks").exists() else None,
            event_id_remap=mapping,
            **common,
        )
        events = list(mapping.values())
    else:
        remap = None
        if args.event_map is not None:
            positions = json.loads(args.event_map.read_text())["position_to_event_id"]
            remap = {int(position): int(event) for position, event in positions.items()}
        bundle = dump_eval_histograms(
            args.predictions,
            hits_dir=args.hits_dir,
            particles_dir=args.particles_dir,
            tracks_dir=args.tracks_dir,
            event_id_remap=remap,
            **common,
        )
        events = None
    summary = summarize(bundle, scope=f"common ACTS metrics on frozen {args.split_role} events", events=events)
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    if args.report:
        from tracking_core.report import render_report

        render_report(bundle, args.out / "report.pdf")
    if args.wandb_run:
        upload(args.wandb_run, args.out / "summary.json", args.wandb_set or args.split_role, args.wandb_project)
    print(
        json.dumps(
            {
                key: summary[key]
                for key in ("events", "min_measurements", "levels", "inclusive_metrics", "prefit_classification")
            }
        ),
        flush=True,
    )
    return summary


# Section: W&B


def upload(run_id, summary_path, set_name, project=WANDB_PROJECT):
    """Write the summary's eval/<set>/... keys to W&B run `run_id` (here, or in $PILOT_WANDB_PYTHON)."""
    try:
        import wandb  # noqa: F401
    except ImportError:
        python = os.environ.get("PILOT_WANDB_PYTHON", WANDB_PYTHON)
        subprocess.run(
            [
                python,
                "-m",
                "ml_tracking.experiments.colliderml.pilot.score.wandb_summary",
                "--run",
                run_id,
                "--summary",
                str(summary_path),
                "--set",
                set_name,
                "--project",
                project,
            ],
            check=True,
        )
        return
    from .wandb_summary import write_run_summary

    write_run_summary(run_id, summary_path, set_name, project)


# Section: batch mode


def job_arguments(line):
    """mltr-evaluate options of one jobs-file line (option form, or the five-column acts48 jobs.txt form)."""
    words = shlex.split(line, comments=True)
    if not words:
        return None
    if words[0].startswith("-"):
        return words
    if len(words) != 5 or words[1] not in ("combined", "per-event"):
        raise ValueError(f"Unreadable jobs line (want options or 'predictions mode raw min out'): {line!r}")
    predictions, mode, raw, minimum, out = words
    return (
        ["--predictions", predictions]
        + (["--combined"] if mode == "combined" else [])
        + ["--raw", raw, "--min-measurements", minimum, "--out", out]
    )


def batch(args, common):
    """Run every line of args.jobs (options merged over `common`), args.parallel at a time; skip finished outputs."""
    jobs = []
    for number, line in enumerate(args.jobs.read_text().splitlines(), 1):
        words = job_arguments(line)
        if words is None:
            continue
        options = parser().parse_args(common + words)
        problem = missing_inputs(options)
        if problem:
            raise ValueError(f"{args.jobs}:{number}: {problem}")
        jobs.append((options.out, common + words))
    if len({out for out, _ in jobs}) != len(jobs):
        raise ValueError("Two jobs write the same --out.")

    def run(job):
        out, words = job
        if (out / "summary.json").exists():
            return "skipped", out
        out.parent.mkdir(parents=True, exist_ok=True)
        with Path(f"{out}.log").open("w") as log:
            code = subprocess.run(
                [sys.executable, "-m", MODULE, *words], stdout=log, stderr=subprocess.STDOUT
            ).returncode
        return ("done" if code == 0 else "FAILED"), out

    if args.parallel < 1:
        raise ValueError("-P must be at least 1.")
    status = {"done": 0, "skipped": 0, "FAILED": 0}
    with ThreadPoolExecutor(max_workers=args.parallel) as pool:
        for outcome, out in pool.map(run, jobs):
            status[outcome] += 1
            print(f"{outcome} {out}", flush=True)
    print(json.dumps(status), flush=True)
    return status


def strip_batch_options(argv):
    """argv without --jobs/-P (and their values): the options every job inherits."""
    out, skip = [], False
    for word in argv:
        if skip:
            skip = False
            continue
        if word in ("--jobs", "-P", "--parallel"):
            skip = True
            continue
        if word.startswith(("--jobs=", "--parallel=")) or (word.startswith("-P") and word != "-P"):
            continue
        out.append(word)
    return out


def main(argv=None):
    """`mltr-evaluate`: one evaluation, or with --jobs one per line of the jobs file."""
    argv = sys.argv[1:] if argv is None else list(argv)
    args = parser().parse_args(argv)
    if args.jobs:
        status = batch(args, strip_batch_options(argv))
        sys.exit(1 if status["FAILED"] else 0)
    problem = missing_inputs(args)
    if problem:
        parser().error(problem)
    evaluate(args)


if __name__ == "__main__":
    main()
