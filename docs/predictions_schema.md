# Predictions schema — the on-disk contract

Both `packages/ml_tracking/` (the lego framework) and every
`baselines/<name>/` Docker image emit predictions in the form below.
`tracking_core.eval.dump_eval_histograms(...)` reads exactly this form. Nothing else
crosses the boundary — no Python imports, no shared in-memory tensors.

## Per-run layout

```
<outdir>/
  predictions.parquet   # one row per (hit, track) pair; one -1 row per hit on no track
  meta.json             # run-level sidecar
```

## `predictions.parquet`

| column                | type      | meaning                                                |
|-----------------------|-----------|--------------------------------------------------------|
| `event_id`            | `uint64`  | groups hits into one event                             |
| `hit_id`              | `uint64`  | index of the hit within its event's per-hit list cols  |
| `predicted_track_id`  | `int64`   | `-1` ⇒ not assigned to any track                       |
| `score`               | `float32` | optional per-hit confidence; `NaN` if unused           |

### `hit_id` convention

ColliderML's tracker_hits / calo_hits tables don't ship an explicit
`hit_id` column; hits are identified by their position in their
event's per-hit list columns (`x[i]`, `y[i]`, …). The contract uses
that index directly: `hit_id = i` for the i-th element of any per-hit
list in event `event_id`. The `tracks` table's `hit_ids: list<list<u32>>`
column already follows this convention.

### `predicted_track_id`

A non-negative integer assigning the hit to a predicted track. Track
ids are unique within `event_id` but need not be unique across events.
`-1` means the model did not assign this hit to any track.

### Shared hits

Shared hits are allowed in the benchmark (decision of 2026-11-20). A hit
on several predicted tracks has one row per track: the same `event_id`
and `hit_id`, different `predicted_track_id`. Rules:

- no two rows may repeat the same (`event_id`, `hit_id`, `predicted_track_id`);
  `write_predictions` raises on it;
- a hit on no track has a single row with `predicted_track_id = -1`;
- every hit of the event appears at least once (the coverage check in
  `mltr-evaluate` compares the set of distinct `hit_id` with the raw event).

The ColliderML MaskFormer writer (`CanonicalPredictionWriter`) uses the
upstream hepattn rule by default (`assignment_policy="shared"`): every
query with object probability >= the object threshold is a track, and
every hit with mask probability >= the mask threshold is on it. The
exclusive `legacy` policy (each hit to its highest-mask valid query) is
kept for reproducing predictions made before 2026-11-20.

### `score`

Per-row confidence on a `[0, 1]`-ish scale (the exact interpretation is
up to the implementation; the MaskFormer writer stores the mask
probability of the (hit, track) pair). `NaN` if the implementation
doesn't produce hit-level scores.

## `meta.json`

```json
{
  "run_id": "20260508T143012Z",
  "implementation": "baselines:trackformers",
  "config": { "config_id": "ttbar_pu0", "object_level": "tracker_hits", "...": "..." },
  "wrote_at": "2026-05-08T14:30:12+00:00"
}
```

| field            | meaning                                                       |
|------------------|---------------------------------------------------------------|
| `run_id`         | unique per run; W&B run id, ablation-cell tag, or timestamp.  |
| `implementation` | `"ml_tracking:<pipeline>"` or `"baselines:<name>"`. Used by   |
|                  | eval / aggregation to attribute metrics back to a method.     |
| `config`         | resolved config used for this run; opaque to the contract     |
|                  | but written verbatim into reports.                            |
| `wrote_at`       | ISO-8601 UTC timestamp.                                       |

## Helpers

`tracking_core.schema` exposes the exact pair:

```python
from tracking_core.schema import RunMeta, write_predictions, read_predictions

write_predictions(df, outdir, RunMeta(...))   # writes both files
df, meta = read_predictions(outdir)           # round-trips
```

`write_predictions` validates that `df` has the four required columns
and no repeated (`event_id`, `hit_id`, `predicted_track_id`) row, and
selects exactly those columns (extras are dropped).

## Scoring

```python
from tracking_core.eval import dump_eval_histograms
from tracking_core.summary import efficiency, summarize

bundle = dump_eval_histograms(
    outdir,
    hits_dir="<data_dir>/ttbar_pu0_tracker_hits/data/ttbar_pu0_tracker_hits",
    particles_dir="<data_dir>/ttbar_pu0_particles/data/ttbar_pu0_particles",
    geoid_map="config/geoid_map.csv.zst",
    odd_json="config/odd.json.zst",
    output_pickle="outputs/histograms.pkl",
    num_events=8,
)
metrics = summarize(bundle)
print(efficiency(metrics, "proto", selection="physics"))
```

`predictions.parquet`'s `hit_id` is used directly as a pyacts measurement
index (see `tracking_core.colliderml_readers`), then handed through a full
ODD Kalman-filter chain to compute ATLAS-pedigree tracking metrics. See
`baselines/acorn/README.md`'s "Score (host-side)" section for the full
argument list, including the optional `tracks_dir` that adds a
`reference` sample scored from ColliderML's own published tracks.
