# Coverage audit: paper items to code, condensed results and models

Manuscript revision: commit `0d3a8dfafda079f0206a80daf0ae25c329dfd36a` of the manuscript (15 December 2026), copied
to `paper/expected/`. The generators in `paper/` were developed in a private repository; this is its state at
commit `b5496da6`.

Model names: the paper prints VanillaMF, GraphMF, RopeMF and GraphMF-kNN. Run names, manifest IDs and macro names
keep the historical spellings (`va`, EdgeGeo `eg`, FlexGeo `fg`, EdgeGeo + dynamic kNN `dynknn`).

| Status | Meaning |
|---|---|
| identical | `tests/test_paper_assets.py` regenerates the item from `paper/results/` and it equals the manuscript copy (PDF pixels at 144 dpi, tables and macros byte for byte, the front-page JPEG by pixels within a tolerance) |
| identical (normalized) | equal after removing comments and `\newtext{}`/`\textbf{}` mark-up. The comment lines name source paths of the development repository. At this revision every normalized item also equals its manuscript copy after removing the comment lines alone: the bold values are written by the generators |
| needs checkpoint, needs tectonic | reproduced identically here with the released GNN checkpoint or a TeX engine; the test skips without them |
| partial | most of the item is regenerated; the gap list says which cell or column is not |
| typed settings | a table of configuration settings typed in the manuscript, with no measured result (gap 12) |
| gap | something needed is not in this repository; the gap list says what |

## Summary

| | items | identical from committed results | identical with checkpoint or TeX | partial | typed settings | gap |
|---|---|---|---|---|---|---|
| Figures and tables (43 floats and the front-page display) | 44 | 33 | 5 | 2 | 3 | 1 |
| Macro files input by `main.tex` | 17 | 15 | 2 | 0 | 0 | 0 |

The manuscript inputs or includes 57 generated files at this revision:

| Generated files that the manuscript uses | files |
|---|---|
| Mapped in `paper/paper-assets.json`: generator, condensed results and expected copy | 49 |
| Expected copy only, regenerated with the GNN checkpoint or a TeX engine: `macros/gnn.tex`, `macros/module_map_cuts.tex`, `tables/module_map_cuts.tex` and the four pipeline figures | 7 |
| Gap: `fig/neighbourhoods.pdf` | 1 |

`paper/paper-assets.json` maps 66 files in total. The other 17 are in the manuscript repository and outside the
compiled paper (see "Generated files outside the compiled paper"). About 60 result-like numbers are typed in the prose of `sections/*.tex`;
we did not trace them one by one (gap 11).

Checks of 14 December 2026, on one CPU core: `python paper/assets.py` followed by
`paper/figscripts/utils/paper_asset_identity.py` gives PASS for all 66 mapped files. The four pipeline figures built
with tectonic equal their manuscript copies. We did not regenerate `macros/gnn.tex` and `macros/module_map_cuts.tex`
for this revision: the two files and their generator are unchanged since the revision of 8 December.

## Figures and tables

| Label | Manuscript file | Generator (`paper/plot.py NAME`) | Condensed results (`paper/results/`) | Models (`used_by` in `models/manifest.json`) | Status |
|---|---|---|---|---|---|
| front page | fig/frontpage_event6709.jpg | frontpage_event | frontpage (event6709.npz) | none | identical |
| fig:dataset-comparison | fig/dataset_comparison.pdf | dataset_comparison | dataset-comparison | none | identical |
| tab:evaluation_particles | tables/evaluation_particles.tex | selection_tables | code defaults of `tracking_core.eval` | none | identical |
| fig:pipelines_baselines | fig/pipelines_baselines.pdf | `paper/figscripts/architecture/build.sh` | TikZ sources | none | needs tectonic |
| fig:pipelines_losses | fig/pipelines_losses.pdf | build.sh | TikZ sources | none | needs tectonic |
| fig:neighbourhoods | fig/neighbourhoods.pdf | neighbourhoods | neighbourhoods (record and plans) | none | gap 1 |
| fig:ablation_pareto | fig/pu0_money.pdf | pu0_money | pu0-ablation | pu0-ablation (48 bundles) | identical |
| fig:ablation_forest | fig/ablation_forest.pdf | pu0_ablation_forest | pu0-ablation | pu0-ablation | identical |
| fig:pipelines_variants | fig/pipelines_variants.pdf | build.sh | TikZ sources | none | needs tectonic |
| fig:pu200_calibration | fig/pu200_calibration.pdf | calibration_panels | calibration, calibration-rescore | calibration (6) | identical |
| tab:selection_metrics | tables/selection_metrics_technical.tex | paper_review_assets | pattern-recognition | pattern-recognition (12 checkpoints) | identical |
| fig:pu200_comparison | fig/pu200_comparison.pdf | paper_review_assets | pattern-recognition | pattern-recognition | identical |
| tab:highpt_technical | tables/highpt_technical.tex | paper_review_assets | pattern-recognition (logpt-pu200.json) | pattern-recognition | identical |
| tab:kf_fitting_effects | tables/kf_fitting_effects.tex | kf_paper_assets | track-fitting | pattern-recognition | identical (normalized) |
| fig:kf_performance, fig:kf_quality_profiles | fig/kf-paper-draft.pdf, fig/kf-quality-profiles.pdf | kf_paper_assets | track-fitting | pattern-recognition | identical |
| fig:kf_resolution_profiles | fig/kf-resolutions.pdf | kf_paper_assets | track-fitting | pattern-recognition | identical |
| fig:compute_headline | fig/compute_headline_h100.pdf | compute_headline | compute-performance, calibration | calibration | identical |
| fig:highpt_eff_pt | fig/highpt_eff_vs_pt.pdf | highpt_9881 | highpt-9881 | highpt (11) | identical |
| tab:filter_swap | tables/filter_swap.tex | pu200_swap_macros | filter-swap | filter-swap (13 trackers) | identical (normalized) |
| tab:selection_metrics_appendix | tables/selection_metrics_appendix.tex | paper_review_assets | pattern-recognition | pattern-recognition | identical |
| tab:highpt_hardscatter | tables/highpt_hardscatter.tex | paper_review_assets | pattern-recognition | pattern-recognition | identical |
| tab:matching_tolerance | tables/matching_tolerance.tex | matching_tolerance | matching-tolerance | pattern-recognition, dynknn | identical (normalized) |
| fig:pu200_quality | fig/pu200_quality.pdf | paper_review_assets | pattern-recognition | pattern-recognition | identical |
| fig:eff_d0_z0 | fig/eff_vs_d0_z0_pu200.pdf | d0_z0_efficiency | appendix/d0_z0_efficiency.csv | pattern-recognition, dynknn | identical |
| fig:pid_prefit_efficiency | fig/pid_prefit_efficiency.pdf | pid_efficiency | appendix/pid_efficiency.csv | pattern-recognition, dynknn | identical |
| tab:kf_resolutions | tables/kf_resolutions.tex | kf_paper_assets | track-fitting | pattern-recognition | identical |
| tab:module_map_cuts | tables/module_map_cuts.tex (+ macros/module_map_cuts.tex) | gnn_macros | module-maps/provenance recipe | checkpoint.acorn.9n4w1opj.step2424000 | needs checkpoint |
| fig:module_maps | fig/module_map_pareto.pdf, fig/module_map_pt.pdf | module_map_plots | module-maps (pt-test9998 for the pT plot) | module maps (4) | identical |
| tab:gnn-track-builders | tables/gnn_track_builders.tex | gnn_builders_table | gnn-builders-9881 | appendix (GNN) | identical (normalized) |
| tab:encoder_variants | inline in sections/appendix_blocks.tex | config_macros (window and box macros) | `configs/historical`, reference configs | none | typed settings |
| fig:rope_diagram | fig/rope_diagram.pdf | rope_diagram | code (`rotary_window.py`) | none | identical |
| tab:ablation_configs | inline in sections/appendix_ablation.tex | none | none | pu0-ablation | typed settings |
| tab:ablation_final | tables/ablation_table.tex | pu0_ablation_forest | pu0-ablation | pu0-ablation | identical |
| fig:pu0_histories | fig/pu0_histories.pdf | pu0_histories | pu0-histories | pu0-ablation | identical |
| fig:pipelines_emulations | fig/pipelines_emulations.pdf | build.sh | TikZ sources | none | needs tectonic |
| tab:emulation_scope | inline in sections/appendix_ablation.tex | study_gpuh_macros (four GPU-h cells), emulation_gpuh_macros (the four typed GPU-h cells) | study-gpuh, emulation-gpuh | pu0-ablation | partial: four GPU-h cells are macros of `macros/study_gpuh.tex`, the four typed ones are checked by test, the rest is descriptive text |
| tab:litemu_final | tables/litemu_final.tex | pu0_emulations | pu0-ablation | pu0-ablation | identical |
| tab:maskformer_recipe | inline in sections/appendix_vanilla.tex | config_macros (window and hit-input macros) | `configs/historical`, reference configs | none | typed settings |
| fig:training_histories | fig/training_histories_updates.pdf | training_history | compute-performance | none | identical |
| tab:vanilla_tunings | inline in sections/appendix_vanilla.tex | appendix_supporting_macros (five losses, scratch efficiency) | appendix/supporting-numbers.json | v4 vanilla and 84k trackers | partial: gap 3 |
| fig:vanilla_decay_length | fig/vanilla_decay_length.pdf | vanilla_decay_length | appendix/vanilla-decay-length.json | none | identical |
| fig:pu200_calibration_appendix | fig/pu200_calibration_appendix.pdf | calibration_panels | calibration | calibration | identical |
| tab:refresh_compute | tables/refresh_compute.tex | compute_headline | compute-performance | calibration | identical |

## Macro files

| File | Generator | Inputs | Status |
|---|---|---|---|
| macros/architecture.tex | config_macros | `configs/historical` (four PU50 plans, one filter calibration, one cache config), reference configs | identical |
| macros/gnn.tex | gnn_macros | released GNN checkpoint `checkpoint.acorn.9n4w1opj.step2424000` | needs checkpoint |
| macros/module_map_cuts.tex | gnn_macros | module-map recipe in `paper/results/module-maps/provenance` | needs checkpoint |
| macros/selections.tex | selection_tables | `tracking_core.eval` defaults | identical |
| macros/training.tex | training_macros | `models/manifest.json` training records, pattern-recognition counts | identical |
| macros/results.tex | paper_review_assets | pattern-recognition | identical |
| macros/detailed.tex | paper_review_assets | pattern-recognition | identical |
| macros/pu200_final.tex | pu200_swap_macros | filter-swap | identical (normalized) |
| macros/fitting.tex | kf_paper_assets | track-fitting | identical |
| macros/hit_fractions.tex | hit_fractions | dataset-comparison | identical |
| macros/software.tex | software_macros | run records | identical |
| macros/text_numbers.tex | text_macros | window-cost, training-cost, dynknn, gpu-profile, shared-hits, neighbourhoods | identical (normalized) |
| macros/pu0_ablation.tex | pu0_macros | pu0-ablation | identical (normalized) |
| macros/appendix_supporting.tex | appendix_supporting_macros | appendix/supporting-numbers.json, appendix/pid_efficiency.csv, compute-performance | identical (normalized) |
| macros/study_gpuh.tex | study_gpuh_macros | study-gpuh, training-cost, emulation-gpuh, `models/manifest.json` (GNN GPU-hours) | identical (normalized) |
| macros/pu0_histories.tex | pu0_histories | pu0-histories | identical |
| macros/highpt.tex | highpt_9881 | highpt-9881 | identical (normalized) |

## Generated files outside the compiled paper

The manuscript repository holds these files at this revision, but `main.tex` does not include them (most sit in a
section file that is not input). They are generated, mapped in `paper/paper-assets.json` and compared like the
others; all are identical.

| Manuscript file | Generator | Condensed results |
|---|---|---|
| fig/gnn_track_builders.pdf, fig/gnn_track_builders_prefit.pdf | track_builders | appendix |
| fig/training_histories_gpuh.pdf | training_history | compute-performance, training-compute.json |
| tables/baseline_metrics.tex, fig/variations_physics.pdf, fig/selection_comparison.pdf, fig/matching_tolerances.pdf, fig/fitted_physics_tight.pdf | paper_review_assets | pattern-recognition |
| fig/hit_filters.pdf | filter_comparison | hit-filter |
| fig/resolution-eta-1-2.pdf, fig/resolution-eta-5-15.pdf | kf_paper_assets | track-fitting |
| tables/highpt.tex | highpt_9881 | highpt-9881 |
| tables/gpu_norm.tex | gpu_norm | window-cost, training-cost |
| fig/pu0_litemu_forest.pdf | pu0_emulations | pu0-ablation |
| fig/pu0_cluster_shape_pt.pdf | pu0_cluster_shape | pu0-ablation |
| fig/pu0_differential.pdf (cut from the paper on 14 December 2026) | pu0_differential | pu0-ablation |
| tables/ablation_wave1.tex | pu0_macros | pu0-ablation |

## Gaps

What a reader cannot reproduce or check from this repository and the model release, and what follows from it. Gap
numbers stay the same across revisions of this file; closed gaps are removed, so the numbering has holes.

### Gap 1: fig:neighbourhoods

The generator and the plans are here, but the figure draws one real PU20 validation event from a prepared cache
(hits after the hit filter, module-map edges) that is not released. Its record
`results/neighbourhoods/neighbourhoods.json` is here.
Consequence: the figure cannot be regenerated here; the record gives what it draws.

### Gap 3: tab:vanilla_tunings

Five validation losses and the scratch efficiency come from `macros/appendix_supporting.tex`
(`results/appendix/supporting-numbers.json`). The other cells are typed:

| Typed cells | Values |
|---|---|
| update counts | all |
| tight efficiencies | 55.7, 66.2, 25.1, 87.2, 90.3 |
| loss | 0.283 |

Consequence: these typed cells cannot be checked against committed results.

### Gap 7: GNN (Acorn) baseline

Inference and training run in the Acorn version used for the paper, through `baselines/acorn/`. The GNN training
code and the module-map generation are not in this repository; the exact versions are tagged on public mirrors:
OpenDataDetector/acorn `colliderml-paper-gnn` (`7e10a43`) and `colliderml-paper-track-building` (`48b703b`),
OpenDataDetector/pymodulemapgraph `colliderml-paper` (`9ae3a7a`), OpenDataDetector/ModuleMapGraph `colliderml-paper`
(`20ef7e1`). The condensed GNN results and the checkpoint record are here.
Graph construction is here: `mltr-build-graphs` ports Acorn's reader and the PyMMG graph builder,
`scripts/build_pymmg.sh` builds the pinned PyMMG, and on 8 PU200 test events built from the public download the
candidate edges and truth labels equal the paper's graphs (`docs/graph_building.md`). What still differs:

- The strip end points `hit_{top,bottom}_*` of the paper's graphs need the ODD gen1 detector CSV, which is not
  public. No released model reads them.
- `hit_phi` differs from the paper's graphs by one float32 ulp on about 40% of the hits. This moves the GNN edge
  scores by up to 0.0066. Per event, at most 2 of about 2,600 connected-component tracks change.
- Only 8 of the 100,000 graphs were compared.

Consequence: graphs built here can give GNN tracks that differ slightly from the paper's, and the module maps and the
GNN cannot be retrained from this repository alone.

### Gap 8: Training code of the released trackers

The final PU200 trackers were trained from private trees of the development repository (commits `5061ca0`,
`c4f6e07` and `19fec8a`), and the PU0 arms with patches against `5061ca0`. The patches are in the model release
(`code.*` records), but they apply to commit `5061ca0`, which is not public. This repository has the model
definitions, the inference path and ports of both training recipes:

- PU200: `mltr-train` trains the 23 PU200 plans as they are (`optimizer`, `schedule_wsd` in updates, `spike_guard`,
  `switches` with `pt_sidecars`, `hit_features`, `restart_from`). Tests pin values computed with the private code,
  and a short GPU run of both trainers is compared in `packages/ml_tracking/README.md`.
- PU0: the port in `pu0/` (loss variants, building blocks, widened hit inputs, the decoder-free, Refiner, AlphaHits
  and LSH blocks) trains 287 of the 295 PU0 plans, and the released PU0 checkpoints load strictly. The checks
  against the private code are in the same README. Not ported: the 8 dynamic-query plans, trained with hepattn
  `1df05cc`.

The five LSH runs (`lsh_a`) were trained on the tree of `code.maskformer.pu0.wave3` with the LSH block added to its
`encoder_blocks.py`. That tree has no code record in the model release; the block is ported as `pu0/lsh_blocks.py`
("No-RoPE and LSH rows" under Checkpoints).

The eight checkpoints that 19 PU200 plans restart from are released (`restart_parent` records of the manifest,
`asset` in `configs/restart_parents.json`), with the plan of the parent run `hsc_fg_pu200_bg2_s42` ("Restart parents"
under Checkpoints). Four runs switched to contiguous decoder masks at a later update of their own; their plans before
the switch are in `configs/maskformer/stage1`. `mltr-train` trains all four in two stages: the stage-1 plan up to the
switch update, then the released plan from that checkpoint (`packages/ml_tracking/README.md`). For the three
trackers the released plan alone still starts from the earlier parent, with contiguous masks from the start.
Consequence: a plan is retrained here with the port of its recipe, which the tests compare with the private code
on fixed inputs; the 8 dynamic-query PU0 runs cannot be retrained here.

### Gap 9: Cluster-feature trackers

`pl_fg_pu200_ft_clusterfeat` and `pl_eg_pu200_dynknn_cf_ft63k84k` need cluster sidecars made from a re-run of the
ColliderML digitisation; the sidecars are not released. `mltr-train` and `ml_tracking.models` build the hit-feature
adapter, and both checkpoints load strictly with `ml_tracking.models.load_tracker`; `mltr-infer` does not build the
adapter.
Consequence: neither tracker can be trained or run on events here, because their inputs are not released.

### Gap 10: Predictions and evaluation reports

Condensed results are committed; the per-event predictions and ACTS report bundles behind them are not released.
`paper/collect_*.py` re-condense from those reports, training logs and the GPU ledger, and read them under
`$RUN_ROOT`/`$SCRATCH`.
Consequence: the condensed results can be checked against the paper, but not re-derived from the predictions without
re-running inference and evaluation.

### Gap 11: Prose numbers

About 60 numbers are typed outside floats in the 16 section files that `main.tex` inputs; every decimal number and
every percentage counts once. Part of them are settings, such as the thresholds 0.2 and 0.5.

| Section files | Typed numbers |
|---|---|
| pu200 | 16 |
| appendix_gnn, appendix_ablation | 7 each |
| appendix | 6 |
| lego | 5 |
| baselines, appendix_highpt | 4 each |
| abstract, conclusion | 3 each |
| appendix_vanilla, compute | 2 each |
| dataset | 1 |

Consequence: these numbers are not checked one by one against committed results.

### Gap 12: Inline settings tables

`tab:encoder_variants`, `tab:ablation_configs` and `tab:maskformer_recipe` are typed in the manuscript. They list
configuration settings; the window, box and hit-input macros in them come from `macros/architecture.tex`.
Consequence: the other cells are not checked against the run plans in `configs/` one by one.

The checkpoints of the two Refiner rows of tab:litemu_final are released (see "Refiner rows" under Checkpoints).
Their training code is a patch against the private commit `5061ca0`, as for the other PU0 rows (gap 8).

### Gap 14: Hard-scatter overlay training events

The RopeMF run on hard-scatter overlay events (app:highpt_overlay) has the plans `hsc_fg_pu200_bg2_s42.json` and
`hsc_fg_pu200_ext84k.json` in `configs/maskformer` and a stage-1 plan in `configs/maskformer/stage1`. They train on
the overlay events of `$DATA_ROOT/prepared/pu200-hsoverlay-c-train280k-v1`. The builder `hs_overlay_multi` made
these events from the PU200 training events and from donor hard scatters of ttbar events simulated without pileup;
app:highpt_overlay gives the selection of the donors. Neither the overlay events nor the builder is released; the
`run_data` field of the run record in `models/manifest.json` describes the build. The checkpoint of
`hsc_fg_pu200_ext84k` is released, and the high-pT results of the run are in `results/highpt` and
`results/highpt-9881`.
Consequence: `mltr-train` cannot train the overlay plans here, because their training events are not released.

### Gap 15: CKF seeding at 3 T

The section on the CKF tracks reports a test of seeding the published CKF tracks with the detector field of 3 T
instead of the ACTS default. On 64 events, the efficiency above 1 GeV increases by about one percentage point. No
result, script or record of this test is in the repository.
Consequence: this number is typed in the manuscript (gap 11) and cannot be checked here.

### Gap 16: Event cohorts of the PU200 results

The main PU200 tables and figures (pattern recognition, track fitting, module maps) use the test split without events
31298 and 89521, which contain measurements without truth associations
(`results/pattern-recognition/detailed-pu200.json.zst`, `excluded_events`). The hit filters were calibrated, and
checkpoints and thresholds compared, on the development events (`results/hit-filter/graph-calibration.json.zst`,
`per_event[].event_id`); all of them are in this cohort. A second cohort leaves out the development events that are
not among the diagnostic events of the paper:

| Cohort | Test events | Development events in it |
|---|---|---|
| main PU200 results | 9,998 | all 128 |
| results in the next table | 9,881 | 11: 642, 2046, 2605, 2875, 2955, 3507, 3887, 5242, 5554, 8173, 8220 |

| Item on the 9,881 events | Condensed results |
|---|---|
| tab:filter_swap, `macros/pu200_final.tex` | filter-swap |
| tab:matching_tolerance | matching-tolerance |
| tab:gnn-track-builders | gnn-builders-9881 |
| fig:highpt_eff_pt, tab:highpt, `macros/highpt.tex` | highpt-9881 |
| fig:compute_headline, row RopeMF without a hit filter | filter-swap |

Some of these items take values of the main cohort:

- tab:filter_swap: the rows of VanillaMF, RopeMF and GraphMF behind their own hit filters print the values of the
  main table (`pu200_swap_macros.py`, `MAIN`); the other rows are on the smaller cohort.
- tab:matching_tolerance: the 0.50 and 0.90 columns and the fake rate of the main models come from the main table
  (`matching_tolerance.py`).
- `macros/highpt.tex`: the overall technical tight efficiency of the main models comes from the main table
  (`highpt_9881.py`).

Consequence: the main PU200 results include the development events, and the smaller cohort still contains some of
them. Rows of one table can come from different cohorts.

### Gap 17: Hit assignment of the PU0 results

The PU0 ablation used the exclusive `legacy` hit assignment with object threshold 0.3 and mask threshold 0.5
(`results/pu0-ablation/README.md`); the emulation rows use the writer settings recorded per row in
`results/pu0-ablation/emulations/FREEZE.json` and `ADDED.json`. The PU200 results use shared assignment at object
threshold 0.2, which is the default of `mltr-infer`. `mltr-infer` selects the PU0 settings with
`--assignment-policy legacy --object-threshold 0.3 --mask-threshold 0.5`, and `load_model` loads the released PU0
checkpoints except the dynamic-query ones. The PU0 predictions of the paper come from an inference script of the run
root (`results-final/scripts/infer_t1k.py`); `mltr-infer` did not make them.
Consequence: PU0 numbers need these flags; we did not check that `mltr-infer` with them reproduces the PU0 counts.

## Checkpoints

`models/manifest.json` lists 152 files, 29.4 GB in total:

| Group | Files | Size |
|---|---|---|
| PU200 MaskFormer trackers (GraphMF, RopeMF, windowed VanillaMF, GraphMF-kNN, filter-swap, high-pT) | 23 | 3.97 GB |
| Restart parents of 19 PU200 run plans | 8 | 1.38 GB |
| PU0 ablation and emulation bundles (288 runs) | 48 | 23.11 GB |
| GNN checkpoints | 3 | 0.05 GB |
| Hit filters | 5 | 0.18 GB |
| Module maps | 4 | 0.72 GB |
| Run plans, calibrations, code patches, manifests | 61 | 0.01 GB |

Sizes and SHA-256 of 132 files come from the private registry. We recomputed them for all 132 on 14 December 2026,
before the upload to Zenodo: all equal the manifest of that date. An earlier check with `scripts/models.py verify`
on 2 December covered the 68 files then found on Perlmutter. The other 20 files are of 14 and 15 December and
described below: five of the Refiner release, the eight restart parents with five run plans, and the two bundles of
the no-RoPE and LSH rows.

The files are in the Zenodo record doi:10.5281/zenodo.25206338, which takes at most 100 files. The 91 checkpoints,
checkpoint bundles and module maps are files of their own. The 61 small files are members of four tar archives
(`run_plans.tar`, `code_records.tar`, `hitfilter_calibrations.tar`, `provenance_manifests.tar`); `scripts/models.py
fetch` extracts a member and checks its SHA-256.

In 43 of the 61 small files we replaced site paths, account names and the W&B entity by the variables that this
repository uses (`$RUN_ROOT`, `$DATA_ROOT`, `$SCRATCH`, `$CERN_PROJECT`, `<account>`, `<wandb entity>`). For these
files `sha256` and `size_bytes` in the manifest are those of the released file, and `original_sha256` and
`original_size_bytes` those of the file as it was used. The originals are not released. Three consequences:

- Hashes of these files in the condensed results refer to the originals and equal `original_sha256`: the
  `config_sha256` receipts of `results/filter-swap` and `results/highpt`, and
  `results/pattern-recognition/artifacts.json`.
- No checkpoint, bundle or module map names the hash of one of these files (byte search of the 78 files of
  8 December and of the eight restart parents: none found). A checkpoint stores its configuration itself, with the
  original paths. The fields `plan_sha256` and `release_config_sha256` in a run plan and in its checkpoint name the
  launch plan and an earlier release file of the private run directory, which are not part of this release; they
  are the same in both.
- The 28 MaskFormer run plans, the four calibrations and the hit-feature normalisation in the archives are the
  files in `configs/maskformer`, `configs/hit_filters` and `configs/hit_features`, byte for byte
  (`tests/test_released_models.py`). They differ from the originals only in the replaced paths.
  `training_code_sha256` in a run plan records the code that trained the checkpoint: the plans and the checkpoints
  have the same values. Until 14 December the plans in `configs/maskformer` had the hash of this repository's
  `loop.py` in that field, which differs from the training file in one error message. No test or script required
  that value. `mltr-train` trains with a port of that code: it keeps the plan's values as
  `released_training_code_sha256` in the run's `config.json` and records the hashes of its own files
  (`packages/ml_tracking/README.md`).

Eight code patches are among the 43: the replaced path is on nine added lines, and both versions of each patch apply
to the base revision and give trees that differ only in those lines. The 78 checkpoints, bundles and module maps of
8 December are unchanged. The configuration stored inside a checkpoint still names the directories of the machine
it was trained on.

### Refiner rows

The two trackers with a Refiner stage (rows `ref_lion60` and `ahr_rlion60` of `tab:litemu_final`) were trained on
13 December, after the manifest of 8 December was written. Their release of 14 December has five files:

| Record | Content |
|---|---|
| `checkpoint.maskformer.pu0.emu_ref_lion60` | TrackFormers-inspired tracker with Refiner: `ref_c_lion08_60k_s1001` to `s1003` |
| `checkpoint.maskformer.pu0.emu_ahr_rlion60` | AlphaHits-inspired tracker with Refiner: `ahr_d_lion05_60k_s1001` to `s1003` |
| `checkpoint.maskformer.pu0.emu_aht` | the frozen AlphaHits-inspired tracker that the `ahr` runs start from: `aht_e_lion1_60k_s1001` to `s1003` |
| `code.maskformer.pu0.refiner` | patch of `packages/` against `5061ca0` for the `ref` runs (28 files, with `refiner_blocks.py` and `litemu_blocks.py`) |
| `code.maskformer.pu0.alphahits` | the same for the `ahr` and `aht` runs (29 files) |

The frozen tracker of the `ref` runs is `le2_tok_b_lr1`, which is in the bundle `emu_tok`. The run plans of the nine
runs are in `configs/pu0_ablation`. What we checked:

- Each of the six Refiner checkpoints has the SHA-256 that `results/pu0-ablation/emulations/ADDED.json` records. The
  three `aht` checkpoints have the SHA-256 of the run root's `alphahits/rows_rlion60.json`.
- The bundles have the format of the other 43: weights-only exports of `step-060000.ckpt`, with every tensor equal
  to the source. The tar headers, the member names and the keys of the weights files equal those of `emu_tok`.
- The tracker hash in each Refiner run config equals the source hash of the tracker's member.
- Each patched tree equals its code tree file by file, and every file of `training_code_sha256` of each run has
  the recorded hash.
- Each run plan is the launch plan with paths replaced, and the hash of the original equals `plan_sha256` of the
  run.

Three differences from the other bundles. The two JSON files in each new bundle have site paths replaced by
variables, and `MANIFEST.json` gives the hash of the original run config as `original_config_sha256`. The records
have no `original_release`, because the files were never in a release of the private repository. The run manifest
`manifest.maskformer.pu0.v1` is the one of 8 December and does not list the nine runs. The checkpoints load strictly
with `load_model` (`packages/ml_tracking/README.md`, "PU0 plans"); we did not run inference and evaluation from them.

### No-RoPE and LSH rows

The two PU0 configurations that were added after the registered ones are released since 15 December:

| Record | Content | Hashes recorded in |
|---|---|---|
| `checkpoint.maskformer.pu0.norope_fg` | RopeMF default without the rotary (phi, eta) encodings: `ab_norope_fg_s1001` to `s1006` | `results/pu0-ablation/configurations.json` ("added") |
| `checkpoint.maskformer.pu0.emu_lsh` | HEPTv2-inspired model with LSH attention (row `lsh`): `lsh_a_s1001` to `s1005` | `results/pu0-ablation/emulations/ADDED.json` |

The launch plans of the 11 runs are in `configs/pu0_ablation`. The no-RoPE runs were trained on commit `5061ca0`
(`code.maskformer.pu0.wave1`) with `repair.geometric_flex.rotary` false. The LSH runs were trained on the tree of
`code.maskformer.pu0.wave3` with the LSH block in its `encoder_blocks.py`; this tree has no code record in the
release. The block is ported as `pu0/lsh_blocks.py`, a new module; none of the seven model files changed. What we
checked:

- Each of the 11 checkpoints `step-060000.ckpt` has the SHA-256 that the results file records.
- Each launch plan hashes to the `plan_sha256` of its run. The released plan is the launch plan with paths replaced.
- Every file of `training_code_sha256` of each run hashes identically in the tree the run was launched on. The
  private LSH tree equals `code.maskformer.pu0.wave3` applied to `5061ca0` plus the LSH change, file by file.
- The bundles have the format of the other PU0 bundles: weights-only exports of `step-060000.ckpt`, with every
  tensor equal to the source. The tar headers, the member names and the keys of the weights files equal those of
  `default_flex_fg` and `emu_hv2`. The LSH weights files hold two more tensors, the hash buffers
  `encoder.lsh_alpha` and `encoder.lsh_regions`.
- The s1001 member of each bundle loads strictly with `load_model`. On validation event 0 of the PU0 cache, on CPU in
  fp32, its outputs equal bit for bit those of the private training tree with the same weights.
- Built from the plan of that run, the port and the private tree give the initial parameter sha256 of the released
  run config, and the same loss terms and gradient norms on one training event, bit for bit.

As for the Refiner bundles, the two JSON files in each bundle have site paths replaced by variables, and
`MANIFEST.json` gives the hash of the original run config as `original_config_sha256`. The records have no
`original_release`, and the run manifest `manifest.maskformer.pu0.v1` does not list the 11 runs.

### Restart parents

19 of the 23 PU200 run plans start from a checkpoint of an earlier run (`configs/restart_parents.json`). The eight
checkpoints they start from are released since 14 December, as records `checkpoint.maskformer.<run>.step<update>`
with a `restart_parent` field that names the run, the update and the plans:

| Parent run | Update | Plans that start from it |
|---|---|---|
| `pl_eg_pu200_bg2_s42` | 15,000 | 1 |
| `pl_eg_pu200_bg2_s42` | 63,000 | 2 |
| `pl_eg_pu200_dynknn_s42` | 15,000 | 1 |
| `pl_eg_pu200_dynknn_s42` | 63,000 | 2 |
| `pl_fg_pu200_bg2_s42` | 63,000 | 4 |
| `pl_va_pu200_bg2_s42` | 49,000 | 1 |
| `pl_va_pu200_bg2_s42_w2048` | 63,000 | 7 |
| `hsc_fg_pu200_bg2_s42` | 63,000 | 1 |

These are full training checkpoints (model, Lion state, scheduler, RNG and spike-guard state), unchanged. What we
checked:

- Each file has the SHA-256 that `configs/restart_parents.json` gives, and the 16 plans whose `restart_from`
  names the parent directly record the same value.
- The plan stored in each file names the parent run and the update, and equals the `config.json` of that run
  except for `job_id`.
- The parent check of `mltr-train` accepts each of the 19 plans with its released parent and reports the released
  SHA-256. We ran that check on CPU and did not train from a parent.

Seven parents come from runs whose plan was already in `configs/maskformer`. The eighth run,
`hsc_fg_pu200_bg2_s42`, is released only as a parent, and its plan is new there. Four runs were continued from
their own checkpoint with contiguous decoder masks: this parent run at update 62,000, and three released trackers
(gap 8). For each of the four, `configs/maskformer/stage1` has the run's plan before that update; the two plans of a
run differ only in the keys of the switch. The five new plans are in `run_plans.tar`, with paths replaced as in the
other plans. `packages/ml_tracking/README.md` gives the two commands that train each of the four runs again.
