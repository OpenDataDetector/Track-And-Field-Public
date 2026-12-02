# Tracking validation during training

`ColliderMLModel` spools the final-layer predicted probabilities of every
validation batch as canonical predictions in `validation_step`, before the loss
performs Hungarian matching against truth, and runs the common ACTS evaluator on
them once per configured validation round. This supports the vanilla and graph
hybrid through the same Lightning wrapper and reuses the validation forward
pass. Spooling does not mutate predictions or targets.

## Metrics

The only tracking metrics are ACTS (`val/acts/*`, below). The home-made
in-loop counts (`val/tracking_diagnostic/*`: exclusive assignment with
dominant-truth double-majority matching and a three-hit minimum) and the
query-mask overlap diagnostics (`<stage>/diagnostic/p{0.5,0.75,1.0}_*_eff/pur`,
radius-binned efficiency) were removed on 2026-10-01. ACTS matching working
points replace them: `mltr-evaluate --working-points` adds `proto@<name>` /
`kf@<name>` levels at very_loose (0.5, double), loose (0.75, purity only),
tight (0.9, double) and perfect (1.0, double) from the same KF pass, and its
`histograms.pkl` holds the ACTS `purity_vs_*` and `completeness_vs_*`
histograms. The validation loss and any metrics the pinned hepattn tasks
define (`val/final_<task>_*`, `ModelWrapper.log_task_metrics`) are still logged.

Enable common ACTS fitting with the `tracking_validation` constructor option.
Lightning uses the common evaluator defaults: all three selections (`physics`,
`physics_hs`, `technical`), seven measurements, all matching working points and
four ACTS threads. The object/mask probability thresholds default to 0.3/0.5.
Configuration can override `min_measurements`, `working_points`, `threads`,
`object_threshold`, `mask_threshold` and `assignment_policy` (default `shared`:
a hit may be on several tracks, as upstream hepattn; `legacy` is the exclusive
assignment used before 2026-11-20; see `docs/predictions_schema.md`). PDF rendering (`report`) and retaining
prediction/histogram artifacts (`keep_artifacts`) are opt-in.
An example overlay for this pilot is
`campaign/pilot_2026-09/lightning_acts_validation.yaml`; merge it with an existing
`ColliderMLModel` configuration, not the unrelated proxy-model example.
The raw fixture and original event/hit IDs must agree with the validation
loader. The configured fixture contains 128 events; `max_events` can select a
positive prefix. Filtered/unassigned raw hits must remain represented as -1.
Raw-hit coverage is checked before fitting.

ACTS runs at the configured validation cadence using predictions already
computed by Lightning. The silicon masks are restored to input hit order for
models using the author's dedicated sorter. Distributed ranks spool predictions
to the shared output directory; rank zero merges them (an event seen by several
ranks must carry the same (hit, track) rows on each) and runs CPU ACTS in the
configured evaluation interpreter. Results/errors are broadcast to all ranks.
No second model forward pass or separate GPU inference allocation is needed.
Sanity validation skips ACTS. The cadence counter survives checkpoint resumption.

Logged common metrics are `val/acts/<level>/{efficiency,fake_rate,
duplicate_rate}`, their `*_accepted`/`*_total` counts, `val/acts/seconds`,
`val/acts/evaluated` and `val/acts/evaluated_step`. Fitted metrics use `kf`.
Bare levels (`proto`, `kf`) are technical; physics selections use bracketed
names (`proto[physics]`, `kf[physics_hs]`) and additional working points append
`@loose`, `@tight` or `@perfect`. Some proto fake/duplicate histograms have no
denominator; those logged ratios remain undefined. Pre-fit classification
counts are retained separately in `tracking_metrics.json` and `summary.json`.
Technical and physics now share the charged-primary, prompt truth selection
(`pT > 1 GeV`, `|eta| < 3`, production `rho < 2 mm`, `|z| < 200 mm`).
Technical additionally requires at least seven truth measurements (configurable);
physics has no truth measurement-count requirement. Physics-HS further restricts
physics to hard-scatter vertex 1. Results produced before the 2026-10-07 alignment
used a technical selection without charge, primary or prompt cuts; inspect the
stored `selections` before comparing results. Old bundles are not relabeled.
The output directory retains those JSON files and logs for the exact epoch and
global step. `keep_artifacts: true` also keeps canonical predictions and
histograms; `report: true` produces a PDF.
Skipped ACTS rounds log undefined ratios with `evaluated=0`, rather than carrying
forward a stale score as a current measurement. Align ACTS cadence and any
checkpoint monitor based on ACTS; loss-based checkpointing remains available.

## Pilot training

`mltr-train` (`pilot.train.lightning_fresh`) trains a plan through
`PilotTracker`, a `ColliderMLModel` subclass, so every validation round logs
`val/acts/*` alongside the validation loss. The plan's `raw_validation` fixture
supplies the raw truth; `validate_every` (default 1000 updates),
`validation_events` (default 16, the first events of the raw mapping),
`acts_min_measurements` (default 7) and `acts_every_n_validations` (default 1)
set the cadence. Rank zero also appends each round to `<out>/validation.jsonl`.
`acts_working_points`, `acts_threads`, `acts_report` and `acts_keep_artifacts`
forward explicit overrides to the common validator.
Lightning validates once more when a wall-clock pause stops the fit, so a
paused allocation leaves one extra row at its pause step.

The optimisation is the `pilot.train.fresh` recipe unchanged: Lion (weight
decay 1e-5), the paper OneCycle or WSD schedule stepped per update, bf16
autocast, gradient-norm clipping at 0.1, and the resume-independent event
order `event_index(step * world + rank)`. On the PU10 edgegeo plan (30k
updates, seed 42) the two trainers gave the same curves within the spread of
two `train.fresh` repeats (`runs/lightning-parity-v1`). Checkpoints are
Lightning files (`checkpoints/last.ckpt`, `checkpoints/step-NNNNNN.ckpt`)
carrying the plan and `training_code_sha256` under `pilot`;
`pilot.infer.checkpoint.load_model` and `pilot.score.mask_ladder` read both formats.
`mltr-chain-train` chains allocations (one GPU on `shared_interactive`, or
torchrun over the plan's `world_size` on `interactive`).

`mltr-train-fresh` (`pilot.train.fresh`) remains for runs that started under it
and must resume with the same training hash; new runs use `mltr-train`.
Its saved checkpoints were once evaluated alongside training by
`mltr-live-acts` (removed on 2026-10-01 with the other legacy chains); run
`mltr-infer` or `pilot.score.mask_ladder` on a saved checkpoint and then
`mltr-evaluate` instead.

Status and iterative counts from the PU0 expansion are in
`$RUN_ROOT/reports/hs10000-iterative-acts`.
The first common checkpoint was 11,000 additional updates (41,000 total), with
all 128 validation events. CPU ACTS took 48/59 seconds. Training advanced
275/250 updates during the overlapping prediction processes. This shows
training continued, not that the overhead was exactly zero. The final 20k
checkpoint reuses the existing final-evaluation workflow.

## Shared prototrack selection and diagnostics

Before truth matching or fitting, prototracks must contain at least
`min_measurements` entries (seven by default) and successfully produce an
InnermostTriplet seed with minimum transverse spacing 10 mm. The same retained
collection feeds prototrack metrics and Kalman fitting. Consequently, prototrack
efficiency includes measurement-selection and seeding losses; particle
denominators are unchanged. Fitted tracks additionally require reconstructed
pT above 0.5 GeV. The existing `min_measurements` option controls both the
technical particle requirement and the reconstructed-track measurement cuts.

Bundles record losses at each selection step, per-event collection sizes,
measurement multiplicities by detector region, and profiles versus seed eta.
Prototrack completeness/purity use seed directions; seed-momentum quality plots
are not exported. Fitted quality profiles use logarithmic pT bins. The reported
collection counts include unmatched tracks and zero-track events. Pile-up is
counted from unselected primary-vertex labels, excluding hard-scatter vertex 1;
the current counter requires complete contiguous labels and fails otherwise.

The new diagnostics require reevaluation of old bundles. These changes also
alter prototrack efficiencies relative to evaluations without shared seeding.

## Verification

Focused tests cover single-forward nonmutating spooling, sorter inversion,
distributed merge with sampler duplication and conflicting assignments,
sanity/cadence handling and ACTS logging
(`packages/ml_tracking/tests/experiments/colliderml/test_lightning_tracking_validation.py`). A Lightning smoke additionally exercised
actual `Trainer.validate`, both trained model families, canonical export and
real ACTS fitting on two real validation events per model. Both passed with
the common 201-track raw truth denominator. Its artifacts are in
`reports/lightning-tracking-validation-smoke` under the pilot run root; the
one-off smoke script that produced them was not carried into the package.
