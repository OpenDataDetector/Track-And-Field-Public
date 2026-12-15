"""Write one ACTS summary.json to an existing W&B run's summary (eval/<set>/<level>/...; tracking_core.summary).

Called by mltr-evaluate --wandb-run; runs in any environment with wandb (the eval environment has none):

  python -m ml_tracking.experiments.colliderml.pilot.score.wandb_summary --run <id> --summary <summary.json> --set test
"""

import argparse
import os

from .wandb_metrics import wandb_metrics

WANDB_PROJECT = "/".join(
    p for p in (os.environ.get("WANDB_ENTITY"), os.environ.get("WANDB_PROJECT", "track-and-field")) if p
)


def write_run_summary(run_id, summary_path, set_name, project=WANDB_PROJECT):
    import wandb

    metrics = wandb_metrics(summary_path, set_name)
    metrics[f"eval/{set_name}/summary"] = str(summary_path)
    run = wandb.Api().run(f"{project}/{run_id}")
    run.summary.update(metrics)  # HTTPSummary.update commits
    print(f"wrote {len(metrics)} keys to {project}/{run_id}", flush=True)
    return metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", required=True)
    parser.add_argument("--summary", required=True)
    parser.add_argument("--set", required=True)
    parser.add_argument("--project", default=WANDB_PROJECT)
    args = parser.parse_args()
    write_run_summary(args.run, args.summary, args.set, args.project)


if __name__ == "__main__":
    main()
