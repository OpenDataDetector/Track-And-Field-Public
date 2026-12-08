# Coverage audit: paper items to code, condensed results and models

Manuscript revision: commit `be110f0276d6094fa77df925dfa38deea2e6aa08` of the manuscript (8 December 2026), copied
to `paper/expected/`. Private source of `paper/`: branch `paper/sprint-1203` at `126a7617`.

Model names: the paper prints VanillaMF, GraphMF, RopeMF and GraphMF-kNN. Run names, manifest IDs and macro names
keep the historical spellings (`va`, EdgeGeo `eg`, FlexGeo `fg`, EdgeGeo + dynamic kNN `dynknn`).

| Status | Meaning |
|---|---|
| identical | `tests/test_paper_assets.py` regenerates the item from `paper/results/` and it equals the manuscript copy (PDF pixels at 144 dpi, tables and macros byte for byte) |
| identical (normalized) | equal after removing comments and `\newtext{}`/`\textbf{}` mark-up; the comment lines name the private path `docs/paper-tools`, and `kf_fitting_effects` has bold values added by hand |
| needs checkpoint, needs tectonic | reproduced identically here with the released GNN checkpoint or a TeX engine; the test skips without them |
| partial | most of the item is regenerated; the gap list says which cell or column is not |
| gap | something needed is not in this repository; the gap list says what |

## Summary

| | items | identical from committed results | identical with checkpoint or TeX | partial | gap |
|---|---|---|---|---|---|
| Figures and tables (53 floats and the front-page display) | 54 | 46 | 5 | 2 | 1 |
| Macro files input by `main.tex` | 15 | 13 | 2 | 0 | 0 |

Code in this repository regenerates 51 of the 54 floats identically, 5 of them with the released GNN checkpoint or
a TeX engine. It also regenerates all 15 macro files, 2 of them with the GNN checkpoint. Counting partial items, 53 of
the 54 floats are covered. About 125 result-like numbers are typed in the prose of
`sections/*.tex` (decimals and percentages outside floats and macros); they are not traced one by one, and the
largest groups are listed under gaps.

## Figures and tables

| Label | Manuscript file | Generator (`paper/plot.py NAME`) | Condensed results (`paper/results/`) | Models (`used_by` in `models/manifest.json`) | Status |
|---|---|---|---|---|---|
| front page | fig/frontpage_event6709.jpg | frontpage_event | frontpage (event6709.npz) | none | identical |
| fig:dataset-comparison | fig/dataset_comparison.pdf | dataset_comparison | dataset-comparison | none | identical |
| tab:evaluation_particles | tables/evaluation_particles.tex | selection_tables | code defaults of `tracking_core.eval` | none | identical |
| fig:pipelines_baselines | fig/pipelines_baselines.pdf | `paper/figscripts/architecture/build.sh` | TikZ sources | none | needs tectonic |
| tab:module_map_cuts | tables/module_map_cuts.tex (+ macros/module_map_cuts.tex) | gnn_macros | module-maps/provenance recipe | checkpoint.acorn.9n4w1opj.step2424000 | needs checkpoint |
| fig:module_maps | fig/module_map_pareto.pdf, fig/module_map_pt.pdf | module_map_plots | module-maps (pt-test9998 for the pT plot) | module maps (4) | identical |
| fig:pipelines_losses | fig/pipelines_losses.pdf | build.sh | TikZ sources | none | needs tectonic |
| tab:baseline_metrics | tables/baseline_metrics.tex | paper_review_assets | pattern-recognition | pattern-recognition (12 checkpoints) | identical |
| fig:neighbourhoods | fig/neighbourhoods.pdf | neighbourhoods | neighbourhoods (record and plans) | none | gap 1 |
| fig:ablation_forest | fig/ablation_forest.pdf | pu0_ablation_forest | pu0-ablation | pu0-ablation (43 bundles) | identical |
| fig:ablation_pareto | fig/pu0_money.pdf | pu0_money | pu0-ablation | pu0-ablation | identical |
| fig:pipelines_emulations | fig/pipelines_emulations.pdf | build.sh | TikZ sources | none | needs tectonic |
| fig:hit_filters | fig/hit_filters.pdf | filter_comparison | hit-filter | hit-filter (2 filters) | identical |
| tab:filter_swap | tables/filter_swap.tex | pu200_swap_macros | filter-swap | filter-swap (13 trackers) | identical (normalized) |
| fig:pipelines_variants | fig/pipelines_variants.pdf | build.sh | TikZ sources | none | needs tectonic |
| fig:training_histories | fig/training_histories_updates.pdf | training_history | compute-performance | none | identical |
| fig:pu200_calibration | fig/pu200_calibration.pdf | calibration_panels | calibration, calibration-rescore | calibration (6) | identical |
| tab:selection_metrics | tables/selection_metrics_technical.tex | paper_review_assets | pattern-recognition | pattern-recognition | identical |
| fig:pu200_comparison | fig/pu200_comparison.pdf | paper_review_assets | pattern-recognition | pattern-recognition | identical |
| tab:highpt_technical | tables/highpt_technical.tex | paper_review_assets | pattern-recognition | pattern-recognition | identical |
| tab:kf_fitting_effects | tables/kf_fitting_effects.tex | kf_paper_assets | track-fitting | pattern-recognition | identical (normalized) |
| tab:kf_resolutions | tables/kf_resolutions.tex | kf_paper_assets | track-fitting | pattern-recognition | identical |
| fig:kf_performance, fig:kf_quality_profiles | fig/kf-paper-draft.pdf, fig/kf-quality-profiles.pdf | kf_paper_assets | track-fitting | pattern-recognition | identical |
| fig:kf_resolution_profiles | fig/kf-resolutions.pdf | kf_paper_assets | track-fitting | pattern-recognition | identical |
| fig:compute_headline | fig/compute_headline_h100.pdf | compute_headline | compute-performance, calibration | calibration | identical |
| tab:refresh_compute | tables/refresh_compute.tex | compute_headline | compute-performance | calibration | identical |
| tab:vanilla_tunings | inline in sections/appendix_vanilla.tex | appendix_supporting_macros (losses, scratch efficiency) | appendix/supporting-numbers.json | v4 vanilla and 84k trackers | partial: gap 3 |
| fig:vanilla_decay_length | fig/vanilla_decay_length.pdf | vanilla_decay_length | appendix/vanilla-decay-length.json | none | identical |
| fig:training_histories_gpuh | fig/training_histories_gpuh.pdf | training_history | compute-performance, training-compute.json | none | identical |
| fig:rope | fig/rope_diagram.pdf | rope_diagram | code (`rotary_window.py`) | none | identical |
| tab:ablation_final | tables/ablation_table.tex | pu0_ablation_forest | pu0-ablation | pu0-ablation | identical |
| tab:emulation_scope | inline in sections/appendix_ablation.tex | emulation_gpuh_macros (GPU-h column) | emulation-gpuh | pu0-ablation | partial: GPU-h column checked by test, the rest is descriptive text |
| tab:litemu_final | tables/litemu_final.tex | pu0_emulations | pu0-ablation | pu0-ablation | identical |
| fig:litemu_forest | fig/pu0_litemu_forest.pdf | pu0_emulations | pu0-ablation | pu0-ablation | identical |
| tab:selection_metrics_appendix | tables/selection_metrics_appendix.tex | paper_review_assets | pattern-recognition | pattern-recognition | identical |
| tab:highpt_hardscatter | tables/highpt_hardscatter.tex | paper_review_assets | pattern-recognition | pattern-recognition | identical |
| tab:matching_tolerance | tables/matching_tolerance.tex | matching_tolerance | matching-tolerance | pattern-recognition, dynknn | identical (normalized) |
| fig:variations_physics | fig/variations_physics.pdf | paper_review_assets | pattern-recognition | pattern-recognition | identical |
| fig:selection_comparison | fig/selection_comparison.pdf | paper_review_assets | pattern-recognition | pattern-recognition | identical |
| fig:matching_tolerances | fig/matching_tolerances.pdf | paper_review_assets | pattern-recognition | pattern-recognition | identical |
| fig:pu200_quality | fig/pu200_quality.pdf | paper_review_assets | pattern-recognition | pattern-recognition | identical |
| fig:fitted_physics_tight | fig/fitted_physics_tight.pdf | paper_review_assets | pattern-recognition | pattern-recognition | identical |
| fig:resolution-eta-1-2 | fig/resolution-eta-1-2.pdf | kf_paper_assets | track-fitting | pattern-recognition | identical |
| fig:resolution-eta-5-15 | fig/resolution-eta-5-15.pdf | kf_paper_assets | track-fitting | pattern-recognition | identical |
| tab:gnn-track-builders | tables/gnn_track_builders.tex | gnn_builders_table | gnn-builders-9881 | appendix (GNN) | identical (normalized) |
| fig:gnn-track-builders-prefit | fig/gnn_track_builders_prefit.pdf | track_builders | appendix | appendix | identical |
| fig:gnn-track-builders | fig/gnn_track_builders.pdf | track_builders | appendix | appendix | identical |
| fig:pu200_calibration_appendix | fig/pu200_calibration_appendix.pdf | calibration_panels | calibration | calibration | identical |
| tab:gpu_norm | tables/gpu_norm.tex | gpu_norm | window-cost, training-cost | none | identical (normalized) |
| fig:highpt_eff_pt | fig/highpt_eff_vs_pt.pdf | highpt_9881 | highpt-9881 | highpt (11) | identical |
| tab:highpt | tables/highpt.tex | highpt_9881 | highpt-9881 | highpt | identical (normalized) |
| fig:cluster_shape_pt | fig/pu0_cluster_shape_pt.pdf | pu0_cluster_shape | pu0-ablation | pu0-ablation | identical |
| fig:pu0_differential | fig/pu0_differential.pdf | pu0_differential | pu0-ablation | pu0-ablation | identical |
| fig:pid_prefit_efficiency | fig/pid_prefit_efficiency.pdf | pid_efficiency | appendix/pid_efficiency.csv | none | identical |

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
| macros/highpt.tex | highpt_9881 | highpt-9881 | identical (normalized) |
| macros/appendix_supporting.tex | appendix_supporting_macros | appendix/supporting-numbers.json, compute-performance | identical (normalized) |

## Gaps

| # | Item | What is missing | Who |
|---|---|---|---|
| 1 | fig:neighbourhoods | The generator and the plans are here, but it draws one real PU20 validation event from a prepared cache (hits after the hit filter, module-map edges) that is not released. Its record `results/neighbourhoods/neighbourhoods.json` is here. Fix: commit that one event (a few MB) as a condensed input. | Daniel |
| 2 | tab:refresh_compute | Closed: `latency-a100-sxm4-80gb.csv` now has the A100 row of GraphMF-kNN and the table is regenerated identically. | |
| 3 | tab:vanilla_tunings | The final losses and the scratch efficiency come from `macros/appendix_supporting.tex` (`results/appendix/supporting-numbers.json`); the other cells of the table and about 20 numbers of `appendix_vanilla.tex` are typed. | Daniel |
| 4 | tab:matching_tolerance | Closed: condensed into `results/matching-tolerance/` and generated by `matching_tolerance`. | |
| 5 | tab:gpu_norm | Closed: generated by `gpu_norm` from `results/window-cost` and `results/training-cost`. | |
| 6 | macros/dynknn.tex | Closed: the manuscript no longer inputs this file. | |
| 7 | GNN (Acorn) baseline | Inference and training run in Ben's Acorn fork through `baselines/acorn/`. The GNN training code, graph construction and the module-map builder are not in this repository; the exact versions are tagged on public mirrors: OpenDataDetector/acorn `colliderml-paper-gnn` (`7e10a43`) and `colliderml-paper-track-building` (`48b703b`), OpenDataDetector/pymodulemapgraph `colliderml-paper` (`9ae3a7a`), OpenDataDetector/ModuleMapGraph `colliderml-paper` (`20ef7e1`). The condensed GNN results and the checkpoint record are here. | Ben |
| 8 | Training code of the released trackers | The final PU200 trackers were trained on private branches (`training-code/pu200-5061ca0`, `c4f6e07`, `19fec8a`) and PU0 arms on patches against `5061ca0`. This repository has the model definitions and the inference path (every non-cluster-feature PU200 checkpoint loads strictly here); the patches are in the model release (`code.*` records), but they apply to commit `5061ca0`, which is not public. Fix: publish those trees (as tags or release archives). | Daniel |
| 9 | Cluster-feature trackers | `pl_fg_pu200_ft_clusterfeat` and `pl_eg_pu200_dynknn_cf_ft63k84k` need the hit-feature adapter (only in the v8 training trees) and cluster sidecars made from a re-run of the ColliderML digitisation; the sidecars are not released. | Daniel |
| 10 | Predictions and evaluation reports | Condensed results are committed; the per-event predictions and ACTS report bundles behind them are not. `paper/collect_*.py` re-condense from those reports and read them under `$RUN_ROOT`/`$SCRATCH`. | decision: release or not |
| 11 | Prose numbers | About 125 numbers typed in `sections/*.tex` (27 in appendix_highpt, 27 in appendix_vanilla, 17 in appendix, 14 in appendix_ablation, 12 each in lego and pu200), part of them settings (thresholds such as 0.2 and 0.5). Not traced individually. | Daniel |

## Checkpoints

`models/manifest.json` lists 132 files, 26.6 GB in total (sizes and SHA-256 from the private registry):

| Group | Files | Size |
|---|---|---|
| PU200 MaskFormer trackers (EdgeGeo, FlexGeo, windowed MaskFormers, dynKNN, filter-swap, high-pT) | 23 | 3.97 GB |
| PU0 ablation and emulation bundles (268 runs) | 43 | 21.71 GB |
| GNN checkpoints | 3 | 0.05 GB |
| Hit filters | 5 | 0.18 GB |
| Module maps | 4 | 0.72 GB |
| Run plans, calibrations, code patches, manifests | 54 | 0.01 GB |

We recomputed size and SHA-256 with `scripts/models.py verify` on 2 December 2026 for 68 of the 132 files, the
ones found on Perlmutter. They include all 23 PU200 trackers, the four calibrations, every run plan and PU200 code
patch, and the paper GNN checkpoint. The PU0 bundles with their run manifest and code records, two older GNN
checkpoints and their configs, the module maps with their recipe and two v1 hit filters were checked only when they
were first released; their hashes are copied from the private registry.
