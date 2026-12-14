# GPU-hours of the PU0 emulations

A100 GPU-hours charged to the PU0 emulations of published track finders and to the default models, attributed from
the GPU ledger of the pilot run root (`gpu_budget.json`) to individual runs. They give the GPU-h column of
`tab:emulation_scope` and the numbers of its caption and of `sections/lego.tex` ("10 to 80 A100 GPU-hours").

| File | Content |
|---|---|
| `table.json` | per row (emulation, default model or stage of the default models): screen GPU-h (smokes, dev-seed screens, learning-rate tests), final-seed GPU-h, inference GPU-h, total, the part attributed as marginal on shared slot jobs and its upper bound, configurations, run counts, runs not complete or on HOLD, and the jobs added by hand; `meta` has the cut-off time, the ledger sha256 and the unresolved charged jobs |
| `runs.csv` | one line per run: row, stage, train and inference GPU-h, marginal part and upper bound, equal-split cross-check, number of ledger jobs |
| `paper.json` | the paper numbers, unrounded and to the nearest 10, with their definitions |

## Method

For each ledger job with charge C, G GPUs and Slurm id J:

1. The carriers of the job are the run logs whose file name carries J (`train-<time>-<J>.log`, `t1k-*`, `wg-*`), and
   end-of-lane `infer-*.log` files without an id that start within 10 minutes after a train log of J ends in the
   same run.
2. Each carrier gets the weight wall / share: wall from the time in the file name to the file's modification time,
   share the number of lanes on the same GPU in the lanes file that names the run (1 when unknown, and for 1-GPU
   jobs, whose wall already reflects the sharing). Inference logs without a time stamp get 10 minutes.
3. For 1-GPU jobs and lanes jobs that carried no PU200 run, C is split in proportion to the weights. Slot jobs that
   also carried PU200 runs (`pl-I1-`, `pl-W-`, `pl-P2-`, `pl-SI-`, `pl-T-`, `ngr-`, `hsc-`, `spikefix-slot`) are
   not split: a run gets its weight times one GPU (the marginal cost of a spare GPU lane).
4. Five charged appendix jobs have no run log. They are added by hand from their commands (inference column):

   | Job | GPU-h | Row |
   |---|---:|---|
   | `le2-grid-ocaux` | 0.55 | object condensation |
   | `le2-grid-si` | 0.15 | split over the token, edge-classification and condensation rows |
   | `le3-overfit` | 0.14 | TrackFormers-inspired token |
   | `lsh-smoke`, first try | 0.02 | HEPTv2 LSH |
   | `ref-grid` | 0.10 | Refiner |

   The other unresolved appendix jobs in `table.json` are race copies cancelled within seconds of their start
   (`race-le3-v6s3-*`, `race-le1-s3_egt_*`, 0.11 GPU-h in all), and one smoke of the excluded faithful AlphaHits
   arm (`race-ah-smoke-ref`, 0.07 GPU-h).

Runs are grouped into rows by name. Screen is every non-final run (smokes, dev seeds 9xx, learning-rate and setting
screens); final is seeds 10xx (20xx for the post-lock runs). The faithful and `code-alphahits` work (`smoke_aht_*`,
`_hf_`, `_ef_`, `_of_`) is excluded. The ledger and the logs are read as of 2026-11-29 14:15 UTC (`--until`), the
time of the original accounting: later jobs and logs are left out, and later modification times are capped.

## Paper numbers

The GPU-h column of `tab:emulation_scope` is the total of each emulation row in this study, to the nearest 10:

| Paper row | Row in `table.json` | GPU-h | Paper |
|---|---|---:|---:|
| TrackFormers-inspired | TrackFormers-inspired token | 14.7 | see below |
| HEPTv2-inspired | HEPTv2-inspired box | 79.7 | 80 |
| EGT-inspired | EGT-inspired | 69.4 | 70 |
| Edge classification | edge classification | 25.2 | 30 |
| Object condensation | object condensation | 28.9 | 30 |
| Default MaskFormer | MaskFormer 2411 (appendix) | 13.4 | see below |
| Dynamic-query MaskFormer | MaskFormer 2606 (appendix) | 40.6 | see below |

The cell of the TrackFormers- and AlphaHits-inspired row has two numbers, which come from the later accounting
[`study-gpuh`](../study-gpuh/README.md) (macros `EmuScopeTrackFormersGPUHours` and `EmuScopeAlphaHitsGPUHours` of
`macros/study_gpuh.tex`): the TrackFormers-inspired tracker with its Refiner runs (14.7 + 84.1 GPU-h, "100") and the
AlphaHits-inspired tracker with its Refiner runs (123.3 GPU-h, "120"). The Refiner runs are not in this directory.

The cell of the default MaskFormer row (VanillaMF) adds every earlier run of the same model at PU0 to the 13.4 GPU-h
of the study (`emulation_with_earlier_pu0_runs` of `paper.json`, macro `EmuScopeVanillaMFGPUHours` of
`macros/study_gpuh.tex`): 13.4 + 90.6 + 56.1 + 1.9 = 162.0 GPU-h, "160".

| Group in `runs.csv` | Runs | GPU-h | Relation to the three seeds of the study (`le1_va2411_s1001` to `s1003`) |
|---|---:|---:|---|
| 2411 post-lock PU0 | 12 | 90.6 | The same plan up to seed, `lr_scale` and length: learning-rate qualification at 0.5, 1 and 2 times 5e-5 on seeds 901 and 902 (31.2), from which the study takes `lr_scale` 0.5; seeds s2001 to s2003 at 60k (26.3); their extensions to 120k (33.1) |
| vanilla pu0-baselines | 13 | 56.1 | Same architecture, window and PU0 cache on the recipe before the lock (`lr_scale` 1, no weight decay on the blocks, older spike guard): one trunk per seed with branches decayed at 30k, 60k and 100k, and one smoke run. The 60k schedule (constant to 48k, decay to 0 at 60k) is the one the study uses |
| vanilla round1b LR probe | 3 | 1.9 | Same architecture, window and PU0 cache: 10k-update probes at `lr_scale` 0.5, 1 and 2 |

The cell of the dynamic-query MaskFormer row has the same treatment (macro `EmuScopeDynamicQueryGPUHours`): the 40.6
GPU-h of the study plus the group "2606 post-lock PU0" (13 runs, 77.7 GPU-h), 118.3 GPU-h, "120". The plans of that
group equal the tuned row of the study up to seed, `lr_scale`, length and the first-hit threshold (0.3, the
published value): learning-rate qualification at 0.5, 1 and 2 times 5e-5 on seeds 901 and 902 (42.1), seeds s2001
to s2003 at 60k (16.2), their extensions to 120k (19.0) and one smoke run (0.4). The model has no `pu0-baselines`
or round-1b runs.

Both values were added to `paper.json` from the committed `table.json` and `runs.csv`, without a new walk of the
ledger. The earlier learning-rate sweeps and audits of the two models (`lrsweep-v1-*`, `dqma-published`,
`vanilla2606-audit`) are runs at a pileup of 200 and stay out. The post-lock groups are also the two caption
numbers below, and no printed total contains the runs added here.

The caption numbers, to the nearest 10:

| Caption number | Runs | GPU-h | Paper |
|---|---|---:|---:|
| default MaskFormer, outside the study | post-lock PU0 learning-rate qualification, paper seeds s2001 to s2003 and their 120k extensions | 90.6 | 90 |
| dynamic-query MaskFormer, outside the study | the same | 77.7 | 80 |
| EdgeGeo default, PU0 tuning before the study | round-1b learning-rate probe, `pu0-baselines` budget trunks and branches, post-lock learning-rate qualification, AdamW screen, 30k branches | 157.6 | 160 |
| FlexGeo default, PU0 tuning before the study | the same | 106.3 | 110 |

The tuning numbers leave out the variance-planning runs s903 to s910 (about 140 and 130 GPU-h), the post-lock paper
seeds and, for FlexGeo, the enriched-overlay arm.

Not counted for any row: the shared recipe lock (spike fix), the PU0 block screen rounds 1 to 3, and earlier studies
of the emulated models (`trackformers-pu0`, `heptv2-v1`, `heptv2-audit`, `vanilla2606-audit`, `lrsweep-v1-*`).

## Uncertainty

The largest uncertainty is the runs on spare GPUs of slot jobs that also carried PU200 runs (step 3). Their cost is
the run's wall divided by the lanes on its GPU. If those GPUs had not been shared, the cost would be the
`marginal_if_unshared` upper bound of `table.json`. For the emulation column, from the value to that bound:

| Paper row | GPU-h | Upper bound |
|---|---:|---:|
| TrackFormers-inspired | 14.7 | 19.7 |
| HEPTv2-inspired | 79.7 | 99.4 |
| EGT-inspired | 69.4 | 69.5 |
| Edge classification | 25.2 | 29.9 |
| Object condensation | 28.9 | 37.6 |
| Default MaskFormer | 13.4 | 26.6 |
| Dynamic-query MaskFormer | 40.6 | 59.6 |
| EdgeGeo default in the study (not in the paper) | 43.1 | 117.7 |
| FlexGeo default in the study (not in the paper) | 28.8 | 74.3 |

The runs of the caption numbers had one lane per GPU, so their bound equals their value. The rounded paper numbers
use the value. Edge classification (25.2 GPU-h) is close to the rounding boundary.

Two smaller effects: file modification times can be later than the end of training (end-of-lane inference, log
flushes), which overstates walls by minutes per log; and untimestamped inference logs get a nominal 10 minutes. The
`equal_split` column of `runs.csv` splits every job equally over its runs, as a cross-check of the weights.

## Regenerate

```bash
PYTHONPATH=packages/tracking_core/src uv run --locked --only-group paper-test \
  python paper/plot.py emulation_gpuh_macros --out .artifacts/paper
```

writes `macros/emulation_gpuh.tex` and fails when the numbers recomputed from `table.json` and `runs.csv` differ from
`paper.json`. On NERSC, `collect_emulation_gpuh.py` rebuilds this directory from the run root
(`$RUN_ROOT`) in about 15 minutes on a login node (most of it walking the run tree):

```bash
uv run --locked --only-group paper-test python paper/collect_emulation_gpuh.py
```

It ports the scripts of `$SCRATCH/scratch/gpuh` (see `WORKINGS.txt` there). Update all files and
`SHA256SUMS` together.
