"""Shared test helpers for tracking_core's pyacts-backed integration tests."""

from __future__ import annotations

import math
from datetime import UTC, datetime
from pathlib import Path

import polars as pl

PROJECT_ROOT = Path(__file__).parents[3]
ODD_JSON = PROJECT_ROOT / "config/odd.json.zst"


def _selected_particle_ids(
    particles_df: pl.DataFrame,
    pt_min: float = 1.0,
    eta_max: float = 3.0,
) -> dict[int, set[int]]:
    """Return {event_id: set(particle_id)} for particles passing pT > pt_min GeV, |eta| < eta_max."""
    selected: dict[int, set[int]] = {}
    for row in particles_df.iter_rows(named=True):
        event_id = int(row["event_id"])
        passing: set[int] = set()
        for pid, px, py, pz in zip(row["particle_id"], row["px"], row["py"], row["pz"], strict=True):
            pt = math.sqrt(px**2 + py**2)
            if pt < pt_min:
                continue
            p = math.sqrt(px**2 + py**2 + pz**2)
            if p <= abs(pz):
                continue  # pathological — avoid log(0)
            cos_theta = pz / p
            if abs(cos_theta) >= 1.0:
                continue
            eta = -0.5 * math.log((1 + cos_theta) / (1 - cos_theta))
            if abs(eta) < eta_max:
                passing.add(int(pid))
        selected[event_id] = passing
    return selected


def build_truth_predictions(
    hits_df: pl.DataFrame,
    particles_df: pl.DataFrame,
    outdir: Path,
    run_id: str,
    implementation: str = "test:truth_tracks",
    pt_min: float = 1.0,
    eta_max: float = 3.0,
) -> Path:
    """Write a synthetic predictions.parquet from ColliderML truth.

    Groups hits by particle_id for particles passing the pT/eta selection
    (pT > pt_min GeV, |eta| < eta_max); everything else is left unassigned
    (predicted_track_id = -1). Used to exercise the ACTS KF chain without
    needing a real baseline/pipeline run.
    """
    from tracking_core.schema import RunMeta, write_predictions

    selected = _selected_particle_ids(particles_df, pt_min=pt_min, eta_max=eta_max)

    rows: list[dict] = []
    for event_row in hits_df.iter_rows(named=True):
        event_id = int(event_row["event_id"])
        passing_pids = selected.get(event_id, set())
        particle_ids = event_row["particle_id"]
        track_id_map: dict[int, int] = {}
        next_track_id = 0
        for hit_idx, pid in enumerate(particle_ids):
            pid = int(pid)
            if pid not in passing_pids:
                rows.append(
                    {
                        "event_id": event_id,
                        "hit_id": hit_idx,
                        "predicted_track_id": -1,
                        "score": float("nan"),
                    }
                )
                continue
            if pid not in track_id_map:
                track_id_map[pid] = next_track_id
                next_track_id += 1
            rows.append(
                {
                    "event_id": event_id,
                    "hit_id": hit_idx,
                    "predicted_track_id": track_id_map[pid],
                    "score": float("nan"),
                }
            )

    df = pl.DataFrame(rows).with_columns(
        [
            pl.col("event_id").cast(pl.UInt64),
            pl.col("hit_id").cast(pl.UInt64),
            pl.col("predicted_track_id").cast(pl.Int64),
            pl.col("score").cast(pl.Float32),
        ]
    )

    return write_predictions(
        df,
        outdir,
        RunMeta(
            run_id=run_id,
            implementation=implementation,
            config={"source": "colliderml_truth", "pt_min": pt_min, "eta_max": eta_max},
            wrote_at=datetime.now(UTC).isoformat(),
        ),
    ).parent
