# Tracking validation during training

`ColliderMLModel` (`packages/ml_tracking/src/ml_tracking/experiments/colliderml/model.py`) writes the final-layer
predictions of every validation batch as canonical predictions (`docs/predictions_schema.md`) in `validation_step`,
before the loss matches them to truth, and runs the common ACTS evaluator (`tracking_core.eval`, the evaluator of
`mltr-evaluate`) on them once per configured validation round. The vanilla and the graph-based trackers go through
the same Lightning wrapper, and the evaluation reuses the validation forward pass. Writing the predictions does not
change predictions or targets.

## Metrics

The tracking metrics are those of ACTS (`val/acts/*`, below). The validation loss and the metrics that the pinned
hepattn tasks define (`val/final_<task>_*`, `ModelWrapper.log_task_metrics`) are logged as well.

`mltr-evaluate --working-points` adds `proto@<name>` and `kf@<name>` levels at the matching working points below,
from the same Kalman fit, and its `histograms.pkl` holds the ACTS `purity_vs_*` and `completeness_vs_*` histograms.

| Working point | Matching fraction | Matching |
|---|---|---|
| very_loose | 0.5 | double |
| loose | 0.75 | purity only |
| tight | 0.9 | double |
| perfect | 1.0 | double |

## Configuration

The `tracking_validation` constructor option of `ColliderMLModel` enables the evaluation. It uses the defaults of
the common evaluator: all three selections (`physics`, `physics_hs`, `technical`), seven measurements, all matching
working points and four ACTS threads. The object and mask probability thresholds of the in-loop validation default
to 0.3 and 0.5. The configuration can override `min_measurements`, `working_points`, `threads`, `object_threshold`,
`mask_threshold` and `assignment_policy` (default `shared`: a hit may be on several tracks, as in upstream hepattn;
`legacy` is an exclusive assignment; see `docs/predictions_schema.md`). PDF reports (`report`) and keeping the
predictions and histograms (`keep_artifacts`) are opt-in.

The raw validation events and the original event and hit IDs must agree with the validation loader; `max_events`
selects a prefix of the events. Hits removed by the hit filter stay in the raw events and are written with track
-1. The evaluator checks that the predictions cover every raw hit before fitting.

## How a validation round runs

ACTS runs at the configured validation cadence on predictions that Lightning has already computed. The hit masks
are restored to the input hit order for models that sort their inputs. Distributed ranks write their predictions to
a shared output directory; rank zero merges them (an event seen by several ranks must carry the same (hit, track)
rows on each), runs the CPU evaluation in the configured interpreter and broadcasts the result or the error to all
ranks. No second forward pass is needed. The sanity validation of Lightning skips ACTS, and the cadence counter
survives a resume.

Logged metrics are `val/acts/<level>/{efficiency,fake_rate,duplicate_rate}`, their `*_accepted` and `*_total` counts,
`val/acts/seconds`, `val/acts/evaluated` and `val/acts/evaluated_step`. Fitted metrics use the level `kf`, pre-fit
metrics `proto`. Bare levels are the technical selection; physics selections use bracketed names (`proto[physics]`,
`kf[physics_hs]`), and further working points append `@loose`, `@tight` or `@perfect`. Some pre-fit fake and
duplicate histograms have no denominator; those ratios are logged as undefined. A round that skips ACTS logs
undefined ratios with `evaluated=0` instead of repeating an earlier value. The pre-fit classification counts are
also written to `tracking_metrics.json` and `summary.json` in the output directory of the round.

Truth selections: technical and physics share the charged, primary, prompt particles inside these cuts:

| Quantity | Cut |
|---|---|
| pT | > 1 GeV |
| abs(eta) | < 3 |
| production radius | < 2 mm |
| abs(z) of production | < 200 mm |

Technical also requires at least seven truth measurements (configurable); physics has no measurement-count
requirement; physics_hs restricts physics to the hard-scatter vertex 1.

## Training

`mltr-train` trains a tracker through a `ColliderMLModel` subclass, so every validation round logs `val/acts/*`
next to the validation loss, and rank zero appends each round to `<out>/validation.jsonl`. The plan's
`raw_validation` gives the raw events; the plan keys `validate_every`, `validation_events`, `acts_min_measurements`,
`acts_every_n_validations`, `acts_working_points`, `acts_threads`, `acts_report` and `acts_keep_artifacts` set the
cadence and forward overrides to the evaluator; `validate_large_every` and `validation_events_large` add a larger
round (logged under `val128/`) at that interval and at the last update. Lightning validates once more when a
wall-clock limit stops the fit, so a paused run has one extra row at its last update. The in-loop rounds use object
threshold 0.3 and few events; the paper's numbers come from offline inference (`mltr-infer`, object threshold 0.2)
and `mltr-evaluate` on the test events, so in-loop metrics are not comparable with them. The training recipe, the
plan keys and the checkpoints are described in [packages/ml_tracking/README.md](../packages/ml_tracking/README.md).

## Prototrack selection

Before truth matching or fitting, a prototrack must have at least `min_measurements` measurements (seven by default).
The pre-fit metrics use every prototrack that passes this cut, including those that give no seed, so the pre-fit
efficiency includes the losses of the measurement selection only. The Kalman fit starts from an InnermostTriplet seed
with a minimum transverse spacing of 10 mm, so the fitted efficiency also includes the losses of the seeding
(`tracking_core/eval.py`: the `proto` level reads the measurement-selected prototracks, the fit the seeded ones). The
particle denominators are the same at both levels. Fitted tracks also need a reconstructed pT of at least 0.9 GeV
(`RECO_PT_CUT` in `tracking_core/definitions.py`). `min_measurements` sets both the technical particle requirement
and the measurement cut on reconstructed tracks.

The evaluation output records the losses at each selection step, the per-event collection sizes, the measurement
multiplicities per detector region and profiles against seed eta. Pre-fit completeness and purity use the seed
directions. Fitted quality profiles use logarithmic pT bins. The collection counts include unmatched tracks and
events without tracks. Pileup is counted from the primary-vertex labels other than the hard-scatter vertex 1; the
counter requires complete, contiguous labels and fails otherwise.

## Tests

`packages/ml_tracking/tests/experiments/colliderml/test_lightning_tracking_validation.py` covers the writing of the
predictions in one forward pass without changing them, the inversion of the input sorting, the merge across ranks
with duplicated and conflicting events, the sanity round and the cadence, and the logging of the ACTS metrics.
