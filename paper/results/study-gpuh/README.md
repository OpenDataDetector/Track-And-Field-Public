# Total GPU-hours of the PU0 study and of the PU200 trainings

Two totals for the text of `sections/lego.tex` and `sections/pu200.tex`: the A100 GPU-hours of the PU0 building-block
study, and the GPU-hours of the PU200 trainings. `figscripts/figures/study_gpuh_macros.py` writes them to
`macros/study_gpuh.tex`.

| File | Content |
|---|---|
| `pu0-runs.csv` | one line per run of the study directory `runs/ablation-appendix/runs` of the pilot run root: group, paper configuration (id of `results/pu0-ablation/configurations.json`, `default_graphmf`, `default_ropemf`, or empty), stage, whether it is a final run of the tables, train and inference GPU-h, their sum, the part attributed as marginal on shared slot jobs and its upper bound, number of ledger jobs |
| `pu200-filter-jobs.csv` | the ledger jobs that trained the three PU200 hit filters, with GPUs, `sacct` allocation seconds and charged GPU-h |
| `pu200-appendix-logged.csv` | logged update time x 4 A100 of the PU200 trackers of the appendices (filter swap, high pT), over the updates each run added |
| `SOURCES.json` | run root, cut-off time, ledger sha256, number of logs, and the charged study jobs without a run log |

## PU0 study

The source and the convention are those of [`emulation-gpuh`](../emulation-gpuh/README.md): the GPU-hours charged in
the GPU ledger (`gpu_budget.json`, GPUs x `sacct` allocation time), split over the runs of each job by log wall time and
by the number of lanes on a GPU. `collect_study_gpuh.py` calls the functions of `collect_emulation_gpuh.py` and keeps
every run of the study directory, where `emulation-gpuh` keeps the emulations and the defaults. Its cut-off is later:
2026-12-14 00:50 UTC.

Each run is classified by its name:

- stage `final`: seeds 10xx; `screen`: dev seeds 9xx, learning-rate and setting screens; `smoke`: smoke, timing,
  mixing and calibration runs (`smoke_`, `time<n>_`, `mixtest_`, `cal_`);
- `configuration`: the paper configuration the run belongs to. The variations and the composite are matched by
  condition and backbone (`ab_<condition>_<eg|fg>_s<seed>`), the emulations and the two published MaskFormers by the
  name patterns of `EMULATIONS` in the collector. The two defaults are the references of every variation and count as
  paper configurations here. Empty for arms that are not in the paper and for the three configurations that the paper
  does not show (`NOT_SHOWN` of `figscripts/utils/pu0_results.py`);
- `table`: 1 for the final runs behind the tables and figures of the paper: seeds 10xx of the 36 trained paper
  configurations (the 37 of the text less `own_decoding`, a readout of the default runs) and of the two defaults.
  For the two rows with the Refiner both training stages count: the trackers (`le2_tok_b_lr1_s10xx`,
  `aht_e_lion1_60k_s10xx`) and the Refiner stages on them (`ref_c_lion08_60k_s10xx`, `ahr_d_lion05_60k_s10xx`).

| Scope | Runs | A100 GPU-h | Macro |
|---|---:|---:|---|
| final runs of the tables | 264 | 1,397.5 | `PuZeroStudyFinalGPUHours` |
| paper configurations and defaults, with their screens and smoke runs | 492 | 1,760.0 | `PuZeroStudyPaperGPUHours` |
| every run of the study directory | 581 | 2,139.5 | `PuZeroStudyGPUHours` |

The study total by kind of configuration:

| Kind | Final runs of the tables | Screens, smoke runs, other final seeds | Total |
|---|---:|---:|---:|
| 29 variations and the composite | 1,165.3 (203 runs) | 3.3 | 1,168.6 |
| two defaults | 69.6 (14 runs) | 2.5 | 72.1 |
| five emulations | 119.2 (33 runs) | 346.1 | 465.3 |
| two published MaskFormers | 38.6 (11 runs) | 15.4 | 54.0 |
| not in the paper | | 379.4 | 379.4 |

"Not in the paper" is the three configurations not shown (92.2 GPU-h), the arms `box`, `twohop`, `deconly`,
`default_repeat` and `dyn_knn_volume`, and the faithful variants `hf_`, `ef_`, `of_` (58.2 GPU-h). The study total has
0.96 GPU-h of five charged jobs without a run log, added by hand as in `emulation-gpuh`. The other charged study jobs
without a run log (2.0 GPU-h in all, `SOURCES.json`) are left out.

Not in these totals: the PU0 tuning before the study that the caption of `tab:emulation_scope` quotes (the two default
models and the two MaskFormers outside the study, `emulation-gpuh/paper.json`, 432 GPU-h in all;
`PuZeroStudyWithTuningGPUHoursAbout` adds it to the study directory), the variance-planning runs s903 to s910, the
shared recipe lock, the PU0 block screen rounds 1 to 3 and earlier studies of the emulated models. The ACTS scoring
runs on CPUs and is not counted.

Cross-check: the seven rows that `emulation-gpuh` also has are recomputed here from the later cut-off, and each agrees
with its value there to 0.01 GPU-h. `study_gpuh_macros.py` prints both values and fails if one differs by more than
0.5 GPU-h.

The GPU-h cell of the TrackFormers- and AlphaHits-inspired row of `tab:emulation_scope` is generated from the groups
of `pu0-runs.csv`, to the nearest 10 (`study_gpuh_macros.SCOPE_CELLS`). `EmuScopeAlphaHitsGPUHours` (120) is the
AlphaHits-inspired group (123.3 GPU-h): the trackers (38.6), the Refiner runs with AdamW (26.5), and the 24 Refiner
runs with the shared recipe (58.2: six learning rates on seeds 901 and 1001 to 1003). `EmuScopeTrackFormersGPUHours`
(100) is the TrackFormers-inspired tracker (14.7) plus the group "TrackFormers-inspired with Refiner" (84.1 GPU-h:
16.4 with AdamW, 67.7 for the 21 runs with the shared recipe), 98.8 GPU-h in all.

The GPU-h cell of the dynamic-query MaskFormer row is `EmuScopeDynamicQueryGPUHours` (120): the row in the study
(40.6 GPU-h) plus its post-lock PU0 runs (77.7 GPU-h), from the same key of `emulation-gpuh/paper.json`.
The GPU-h cell of the VanillaMF row is `EmuScopeVanillaMFGPUHours` (160): the row in the study (13.4 GPU-h) plus the
earlier PU0 runs of the same model (148.6 GPU-h), read from `emulation_with_earlier_pu0_runs` of
`emulation-gpuh/paper.json` (`study_gpuh_macros.SCOPE_CELLS_EARLIER`; the groups are listed in the
[`emulation-gpuh`](../emulation-gpuh/README.md) README). The 90.6 GPU-h of its post-lock runs are also part of the
432 GPU-h above; the totals of this directory do not contain any of these runs.
Every GPU job of the Refiner runs with the shared recipe is settled in the ledger at the cut-off (125.9 GPU-h in
all, DEVIATIONS 44 and 45).

One limit for the Refiner runs with the shared recipe. The eight AlphaHits-inspired runs at learning-rate scales 0.5
and 1.0 wrote no log line after their start in their first job (Slurm 63117494), so the split by log wall time gives
them about 0.06 GPU-h each in that job and gives its other sixteen runs the rest. The group total is not affected,
while the three final runs `ahr_d_lion05_60k_s1001` to `s1003` (`table = 1`, 0.2 to 0.3 GPU-h each here) are low by
about 3 GPU-h each.

Uncertainty, as in `emulation-gpuh`: runs on GPUs of slot jobs that also carried PU200 runs get their wall time
divided by the lanes on their GPU (`marginal`, 1,463 GPU-h of the study total); idle time of those jobs is charged
to no run. With one lane per GPU, the study total would be 3,790 GPU-h (`marginal_upper`). The lanes file of wave 2
puts two runs on each GPU. One independent check, made once on 2026-12-13 and not regenerated here: the logged update
times of the 505 study runs with a `metrics.jsonl` sum to about 4,290 hours with no division by the lanes on a GPU,
which is 2,150 GPU-h at two runs per GPU.

## PU200 trainings

Two sources, because the trackers and the filters were logged differently:

- trackers: the logged update times of `results/training-cost/logged-step-seconds.csv`, summed along the update
  history of each 84,000-update checkpoint and multiplied by 4 A100 (`text_macros.chain_hours`). Data loading,
  validation and checkpointing are excluded. GraphMF, RopeMF and VanillaMF are the numbers of
  `macros/text_numbers.tex`; GraphMF-kNN is `pl_eg_pu200_dynknn_s42` to 63,000, then `pl_eg_pu200_dynknn_ft63k84k`;
- hit filters: the charged GPU-hours of their ledger jobs (GPUs x allocation time, so data loading and validation are
  included).

| Model | Source | A100 GPU-h |
|---|---|---:|
| GraphMF, 84,000 updates | logged update time x 4 | 277.4 |
| GraphMF-kNN, 84,000 updates | logged update time x 4 | 249.1 |
| RopeMF, 84,000 updates | logged update time x 4 | 722.0 |
| VanillaMF, window 2048, 84,000 updates | logged update time x 4 | 689.7 |
| four trackers (`PuTwoHundredTrackerGPUHours`) | | 1,938.2 |
| VanillaMF filter (published, 4 A100, 6 jobs) | ledger | 41.2 |
| GraphMF filter (1 A100, 4 jobs) | ledger | 11.4 |
| RopeMF filter (1 A100, 4 jobs) | ledger | 11.5 |
| three hit filters (`HitFilterTrainGPUHours`) | | 64.0 |
| total (`PuTwoHundredTrainGPUHours`) | | 2,002.2 |

The GNN is on a different GPU and is not added: 401.8 GPU-hours on one NVIDIA H100 NVL (`models/manifest.json`,
W&B run time to the selected checkpoint, in-run validation included, module-map construction excluded).

GraphMF-kNN has fewer logged GPU-hours than GraphMF although the kNN adds to the step time. The two runs differ in the
decoder mask layout: `contiguous_decoder_masks` is true in the plan of `pl_eg_pu200_dynknn_s42` and false in
`pl_eg_pu200_bg2_s42`.

Not in the total are the trackers of the appendices (`pu200-appendix-logged.csv`, logged update time on four A100):

| Appendix trackers | A100 GPU-h |
|---|---:|
| nine filter-swap fine-tunes, updates 63,000 to 84,000 | 1,386.6 |
| RopeMF and GraphMF-kNN with cluster features, the same updates | 187.2 |
| RopeMF on hard-scatter overlay events, from the first update | 692.1 |

Also not in the total: the learning-rate
screens of the published filter (`lr1x`, `lr10x`), the window-2048 published filter, earlier PU200 trainings (v1 to v3
checkpoints, data-size and pileup ladders), runs after a branch point that no paper checkpoint extends, and all
inference and evaluation. For VanillaMF, the ledger allocation of the same update history is 775.4 GPU-h
(`MaskFormerLedgerGPUHours`), 12% above its logged update time.

## Regenerate

```bash
PYTHONPATH=packages/tracking_core/src uv run --locked --only-group paper-test \
  python paper/plot.py study_gpuh_macros --out .artifacts/paper
```

writes `macros/study_gpuh.tex`. On NERSC, `collect_study_gpuh.py` rebuilds this directory from the run root in about
15 minutes on a login node (most of it walking the run tree):

```bash
uv run --locked --only-group paper-test python paper/collect_study_gpuh.py
```

Update all files and `SHA256SUMS` together.
