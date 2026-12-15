# tracking_core

Shared ColliderML input, prediction, evaluation and reporting tools of the
Track-And-Field repository. The base package provides the
[prediction schema](../../docs/predictions_schema.md), event I/O and result readers.
ACTS evaluation dependencies are in the `eval` extra; benchmark dependencies
are in `benchmark`. Run workspace commands from the repository root with `uv.lock`.

## Evaluate predictions

```bash
uv run --locked --package tracking_core --extra eval \
  python packages/tracking_core/scripts/run_eval.py \
  --predictions-dir outputs/acorn --hits-dir <hits> --particles-dir <particles> \
  --geoid-map config/geoid_map.csv.zst --odd-json config/odd.json.zst \
  --material-map config/material_map.json.zst --num-events 128 \
  --output outputs/acorn/histograms.pkl
```

The CLI writes `histograms.pkl` and a neighbouring `summary.json`.
`--summary-output` changes the JSON destination; `--report-output` also renders a PDF.
The Python entry point is `tracking_core.eval.dump_eval_histograms`; `num_events`
is required. `mltr-evaluate` in `ml_tracking` uses the same evaluator and defaults.

| Setting | Default | CLI option |
|---|---|---|
| Truth pT / absolute eta | ≥ 1 GeV / < 3 | `--pt-min-gev`, `--eta-max` |
| Fitted pT | ≥ 0.9 GeV | `--reco-pt-min-gev` |
| Minimum measurements | 7 | `--min-measurements` |
| Maximum holes / outliers | 2 / 2 | `--max-holes`, `--max-outliers` |
| KF measurement chi2 cut | 100 | `--chi2-cut` |
| Magnetic field | 3 T | `--bfield-tesla` |
| Threads | 4 | `--num-threads` |

All three particle selections and all matching working points are evaluated by
default. `--no-working-points` selects very-loose matching only: purity and
completeness ≥ 0.5. Shared defaults live in `definitions.py`; `cli.py` forwards
options to the Python API.

One sequencer reconstructs the requested samples. By default these are truth and
input, plus reference when `--tracks-dir` is supplied. `--samples` selects a subset;
reference-only evaluation takes published hit lists from `--tracks-dir` and refits
them. Use `--event-map` when event positions differ from prediction event IDs.
The material map enables the fitter's scattering and energy-loss corrections.

## Selections and interpretation

All truth selections require charged primary prompt particles with production
radius < 2 mm and absolute z < 200 mm, plus the configured pT/eta cuts:

- `physics`: hard scatter and pileup, without a measurement-count cut.
- `physics_hs`: physics restricted to ColliderML primary vertex 1.
- `technical`: physics with at least the configured minimum measurements.

The input converter requires tracker hits. Technical is always retained for fit
diagnostics and defines the built-in truth tracks. Prototracks require the minimum
hit count. Candidates without a valid seed still enter pre-fit matching. The
Kalman fit uses the successfully seeded subset and applies the configured
pT, hole and outlier cuts. Changing the truth selection changes matching and
efficiency denominators, not the fitted-track collection.

Efficiency counts matched truth particles / selected truth particles.
`summary.rates` uses all-particle matching and all reconstructed tracks for fake
rates, and target-associated tracks for duplicate rates. Classification's `fake_rate` / `duplicate_rate` use all tracks;
its `*_associated` fields use associated tracks. ACTS matched-track counts include
duplicates; classification's `matched` count excludes them. Undefined summary
rates are `null`.

Purity/completeness profiles use matched-particle truth coordinates and include
duplicate tracks. The default KF report plots mean measurements, holes and outliers
versus fitted eta and pT before the hole/outlier cuts, for the full detector,
pixels, innermost pixel barrel layer, short strips and long strips. The report
and paper diagnostics use `kf_profile`, which retains the fitted-pT and minimum
measurement requirements. When either cap is enabled, only `kf_profile` records
the fitted subdetector breakdown. With both caps disabled, the report uses `kf` directly.
Prototrack hit-content
distributions count all measurement-selected candidates. Truth and fitted-pT quality axes each have 40
logarithmic bins from their configured minimum to 100 GeV.

## Residuals and saved results

Differential resolutions and pooled fits use accumulated ACTS residual histograms.
Fits start over the finite range, followed by two fits within the previous mean
± 3 sigma. The final core is mean ± 3 sigma. Core-fraction bounds count bins wholly
inside or intersecting that interval, divided by the native matched-track count.
This requires one residual per matched track and a core within the histogram range.
`outside_range` records matched tracks minus the regular-bin sum; the exported
counts do not distinguish underflow from overflow. Sparse/failed fits carry `status`.
The d0 residual bins are 5 µm; pT selections do not alter residual axes.

Repeat `--resolution-window MIN MAX` to collect pooled results for truth-pT
intervals [MIN, MAX). Windows reuse inclusive technical/very-loose matching,
preserving duplicate classification.

| Bundle field | Contents |
|---|---|
| `hists[sample][level]` | Performance and residual histograms |
| `native_statistics[sample][level]` | Integrated ACTS counts and quality statistics |
| `track_stats[sample]` | Multiplicities, per-event counts and hit-content statistics |
| `pooled[sample][fit_level]` | Gaussian fit parameters and core-fraction bounds |
| `resolution_windows[sample][name]` | Window histograms, counts and pooled fits |
| `selections`, `provenance` | Applied cuts, fitting settings, event IDs and source identities |

`summary.summarize` / `write_summary` produce scalar JSON; `efficiency`, `rates`,
`classification` and `binned` read results, defaulting to the physics selection.
Bare levels such as `kf@tight` denote technical selections;
`kf[physics_hs]@tight` names another selection explicitly.

## Render reports

```bash
uv run --locked --package tracking_core --extra eval \
  python packages/tracking_core/scripts/make_report.py \
  --input outputs/acorn/histograms.pkl Acorn --input outputs/model/histograms.pkl Model \
  --selection physics --working-point tight --reference-label Acorn \
  --omit-baselines --output-pdf report.pdf
```

Rendering reads saved bundles without running ACTS. Reports default to technical
selection and very-loose matching; requested results must exist in the inputs.

For the next evaluation, use `--prefit-pt-table --resolution-window 1 2 --resolution-window 5 15`.
Each matching working point records truth-pT edges of 1, 2, 5, 10, 15, 20 and
50 GeV. The report combines counts into four rows with edges of 1, 2, 5, 15
and 50 GeV for the requested working point (very loose by default).
Efficiency counts unique matched particles per target particle. The duplicate
rate counts extra tracks per matched track, including duplicates in the
denominator. The inclusive fake rate uses all selected candidates.
With these windows the technical, very-loose report draws all six fitted
resolution widths versus truth eta separately for each interval. The pooled
residuals for each interval and the integrated performance counters remain in the bundle.
Repeated `--input PATH [LABEL]` overlays runs with matching provenance and shared
baselines. `--reference-label` chooses the ratio reference; `--omit-baselines`
hides truth and stored ColliderML reference curves. The Python equivalent is
`report.render_report(path_or_named_mapping, output_pdf)`.

For selected manuscript assets and their reproduction conditions, see the
[paper fitting guide](../../paper/results/track-fitting/README.md).

Inclusive matching is shared across target selections. New bundles retain its
statistics in `inclusive_native_statistics` and record `fake_rate_matching: all_particles`.
Only fake-ratio histograms are replaced; efficiency, duplication and matching-quality
outputs retain target matching. Export checks that all inclusive tracks are associated.
Historical bundles without inclusive statistics retain their original fake-rate semantics.
The workspace locks ACTS 48.5.0, which includes the all-track fake histogram
denominator and the faster isolation calculation needed for all-particle writers.
For one combined paper collection, enable all selections and working points and
add `--resolution-window 1 2 --resolution-window 5 15`. The window writers reuse
technical matching without narrowing subsequent working points. Pre-fit tracks
are collected before the fitter and final reconstructed-track cuts.
