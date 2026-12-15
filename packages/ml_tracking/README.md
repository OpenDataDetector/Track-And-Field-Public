# ml_tracking

MaskFormer track finders on ColliderML, built on [hepattn](https://github.com/samvanstroud/hepattn) (pinned commit
in `pyproject.toml`): VanillaMF (the windowed MaskFormer of the hepattn TrackML configs), RopeMF (geometric box
attention with rotary position encoding), GraphMF (module-map graph attention with an edge-aware relational encoder)
and GraphMF-kNN (GraphMF with the dynamic-kNN encoder block), their hit filters, training and inference.

Module names, plan keys and run names keep the historical spellings: FlexGeo (`fg`, `geometric_flex`) is RopeMF,
EdgeGeo (`eg`) is GraphMF, `va` is VanillaMF and `dynknn` is GraphMF-kNN.

## Layout

`src/ml_tracking/models.py` (`ml_tracking.models`) builds the paper's trackers from their released run plans:
`PAPER_PLANS` maps the paper names to plans, `build_tracker(plan)` builds a tracker and `load_tracker(checkpoint)`
loads a released checkpoint strictly; `examples/paper_models.py` at the repository root uses them.
`paper_model.py`, `repair_model.py`, `audited_losses.py`, `maskformer_options.py`, `relational_encoder.py`,
`geometric_flex.py` and `rotary_window.py` are byte-identical to the files that trained the released checkpoints
(`tests/test_released_models.py` checks them against the hashes in the run plans), so they are not reformatted or
edited.

`src/ml_tracking/experiments/colliderml/`:

| Module | What |
|---|---|
| `paper_model.py` | builds the tracker and the hit filter from the pinned hepattn configs (`reference_configs/`) |
| `repair_model.py`, `graph_attention.py`, `geometric_flex.py`, `relational_encoder.py`, `rotary_window.py`, `encoder_blocks.py`, `maskformer_options.py` | encoder masks, encoders, losses and options the paper's models add |
| `graph_data.py`, `vertex_subset.py` | graph and event inputs |
| `prediction_writer.py` | canonical predictions (`docs/predictions_schema.md`) |
| `pilot/data/` | preparing caches from ColliderML and module-map graphs (`mltr-prepare-*`, `mltr-stage-raw`) |
| `pilot/train/` | `mltr-train` (Lightning tracker training), `mltr-train-filter` (hit filter) |
| `pilot/infer/` | `mltr-infer` (canonical predictions from a checkpoint), `checkpoint.load_model` |
| `pilot/score/` | `mltr-evaluate` (ACTS evaluation, torch-free) |
| `pilot/execution.py` | `mltr-local`: runs a command with a local execution record (outside Slurm) |

## Commands

```bash
# Train a tracker from a run plan (one GPU; `world_size` > 1 plans run under torchrun). For the released PU200
# plans in configs/maskformer see "What mltr-train reproduces" below.
mltr-local --out work/jobs/eg --minutes 240 --phase train -- \
  mltr-train --config work/plans/eg.json --out work/runs/eg
# Resume after a wall-clock stop
mltr-local --out work/jobs/eg-2 --minutes 240 --phase train -- \
  mltr-train --config work/plans/eg.json --out work/runs/eg \
  --resume work/runs/eg/checkpoints/last.ckpt

# Predictions with a released checkpoint (object 0.2, mask 0.5 and shared hits: the defaults, as in the paper)
mltr-local --out work/jobs/infer --minutes 60 --phase inference -- \
  mltr-infer --checkpoint <checkpoint> --manifest <graph manifest.json> --split test --events 1000 \
  --calibration <filter dir> --object-threshold 0.2 --mask-threshold 0.5 --out work/predictions/eg

# ACTS evaluation (pre-fit and fitted levels, every working point)
mltr-evaluate --predictions work/predictions/eg --raw <raw validation dir> --events 1000 \
  --working-points --out work/eval/eg
```

`mltr-infer` writes one directory per event (`event<id>/`), which `mltr-evaluate` reads as it is; `--combined` is for
a single prediction directory that holds every event. `--manifest` is a prepared pileup level: `splits.<split>` lists
the per-event module-map graphs (`event<id>.pyg.gz`, from Acorn's graph construction) and `raw_validation` the raw
fixture that `--raw` takes. `mltr-build-graphs` builds these graphs, and with `--raw` the raw fixture, from
ColliderML and a released module map ([docs/graph_building.md](../../docs/graph_building.md)).
The evaluation keeps every working point and selection in memory: one evaluation of 8 PU200 events peaked at about
400 GB of host memory (a whole CPU node).

The defaults of `mltr-infer` (shared hits, object threshold 0.2) are those of the PU200 results. The PU0 ablation
assigned each hit to one track (`--assignment-policy legacy --object-threshold 0.3 --mask-threshold 0.5`), and the
emulation rows use the thresholds recorded per row in `paper/results/pu0-ablation/emulations/FREEZE.json` and
`ADDED.json`. The PU0 predictions of the paper come from an inference script of the run root; `mltr-infer` did not
make them ([AUDIT.md](../../AUDIT.md), gap 17).

VanillaMF trackers and the window hit filters (`"mode": "vanilla"`, `"backend": "flash"` in their plans) call
flash-attn. The extra `flash` of this package installs flash-attn 2.8.3 as a prebuilt wheel for the locked torch
(2.9.1, CUDA 12.8) on Linux x86_64; the full install of the top-level README (`--all-extras`) includes it. Without it
`mltr-infer` stops and says so. GraphMF, GraphMF-kNN, RopeMF and their filters do not use it.

A rerun reproduces the paper's rates, not its prototrack count of every event. GraphMF and GraphMF-kNN inference is
not deterministic on the GPU: runs on the same A100 differ by up to about 10 prototracks per event. VanillaMF
inference gives the same predictions on every run with one GPU type and software stack. The paper's per-event counts
come from a separate 9,998-event run (`paper/results/pattern-recognition/README.md`). On 100 events of the test
cohort with this lock file on an A100, the per-event counts differ from the paper's by -0.1 ± 7.1 (VanillaMF),
0.0 ± 3.1 (GraphMF) and 0.0 ± 3.4 (GraphMF-kNN) prototracks (mean ± standard deviation), and the totals by less than
0.02 %. An earlier run of the same checkpoints by the authors on 400 events of the cohort differs from the paper's
counts with the same spread (standard deviations 7.5, 3.1 and 3.0).

The run plans name their prepared data as `$DATA_ROOT/prepared/<level>/...`; set `DATA_ROOT` (see `.env.example`).
`--calibration` takes a directory with the filter's `calibration.json` and `source_checkpoint.pt`: the released
hit-filter checkpoint and calibration (`models/manifest.json`, kinds `checkpoint` and `calibration`) under those two
names. `python -m ml_tracking.experiments.colliderml.pilot.<group>.<module>` works for every command.
A tracker's record in `models/manifest.json` names its filter under `depends_on`; for the GraphMF-kNN checkpoint:

```bash
python scripts/models.py fetch checkpoint.maskformer.pl_eg_pu200_dynknn_ft63k84k --dependencies
F=work/filters/edgeaware; mkdir -p $F
ln -sf "$(python scripts/models.py path calibration.hitfilter.pu200_edgeaware_newgraphs.r97 | cut -f2)" $F/calibration.json
ln -sf "$(python scripts/models.py path checkpoint.hitfilter.pu200_edgeaware_newgraphs.step023000 | cut -f2)" $F/source_checkpoint.pt
```

## What mltr-train reproduces

This package builds the released models: every plan in `configs/maskformer` builds its tracker, and all 23 PU200
checkpoints load into it strictly with `ml_tracking.models.load_tracker` (`tests/test_released_models.py`, when the
checkpoint files are available). The inference path (`mltr-infer`) and the evaluation (`mltr-evaluate`) are here;
`mltr-infer` does not build the cluster-feature adapter, so it does not run the two cluster-feature checkpoints
(`AUDIT.md`, gap 9).

We trained the released checkpoints with private training trees (`AUDIT.md`, gap 8). `mltr-train` has a port of
their recipe, and it trains the 23 PU200 plans of the released trackers in `configs/maskformer` as they are. The
plan keys:

| Plan key | What `mltr-train` does |
|---|---|
| `optimizer` | Lion; with `decay: blocks`, weight decay `weight_decay` (1.0) on the 2-D weights of the encoder and decoder attention and dense blocks and 0 on the other parameters (`pilot/train/optimizer.py`). Without the key: weight decay 1e-5 on every parameter |
| `schedule_wsd` | warmup, constant and linear decay, in updates (`warmup_steps`, `decay_start`, `end_factor`) or as fractions, times `lr_scale`, one step per update |
| `restart_warmup` | after a restart at update `start`, the LR rises linearly over `steps` updates (one plan) |
| `spike_guard` | an update with a non-finite loss, matching cost or gradient norm, or a gradient norm above `factor` times the median of the last `window` applied updates, is skipped on every rank; a new scale is adopted after `max_consecutive` skips below `adopt_ceiling`; when the skips continue the run stops and names a ring checkpoint to resume from (`training_state.json`, state `rollback`), with the Lion momentum reset and a new event order (`pilot/train/spike_guard.py`) |
| `switches.target_weights`, `pt_sidecars` | the matched Dice and focal mask losses are weighted per target by min(cap, max(1, pT/scale)), normalised to mean 1 per event; validation uses weight 1. The sidecars hold the truth pT of every cached target: `mltr-prepare-pt-sidecars --cache <unfiltered cache.json> --out <dir>` |
| `hit_features` | a zero-initialised MLP adds 15 cluster columns to the hit embedding (two plans). The cluster sidecars come from a re-run of the ColliderML digitisation and are not released (`AUDIT.md`, gap 9) |
| `blocks` | `dynamic_knn` (the four GraphMF-kNN plans), as before (`encoder_blocks.py`) |
| `restart_from` and the notes `restart_window_change`, `restart_data_change`, `restart_memory_change`, `restart_input_change` | the run continues a parent checkpoint given with `--restart-from` (below) |
| `validate_large_every`, `validation_events_large` | a validation round on 128 events every 5,000 updates and at the last update, logged under `val128/` |
| `acts_repo` | accepted without effect on training: the evaluator checkout of the in-loop ACTS validation of the released runs. It changes validation metrics only; `mltr-train` runs the evaluator of this repository |
| `require_new_cut_graphs` | accepted without effect on training: a check, by path on the storage of the released runs, that the cache was built from the new-cut graphs. It is data provenance, recorded in the released configs as `new_cut_source_graphs_checked` |

Any other key, or a sub-key of the keys above that the trainer does not know, is refused before anything is built.
The PU0 plans in `configs/pu0_ablation` have their own keys; "PU0 plans" below lists them.

A released plan records the sha256 of the private code that trained it (`training_code_sha256`). The port does not
match those files byte for byte, so `mltr-train` keeps them as `released_training_code_sha256` in the run's
`config.json`, prints that it trains with the port, and records its own hashes. Resuming a run of `mltr-train`
still needs the same plan and the same code.

### Running a released plan

Every PU200 plan has `world_size` 4: one event per GPU per update on four GPUs, launched with torchrun. The released
runs used 80 GB A100s. In the GPU check below, with one event per GPU as at four GPUs, `nvidia-smi` showed up to
50 GB in use for `pl_eg_pu200_bg2_s42` and 73 GB for `pl_va_pu200_w2048_ft_published`, so the plans need 80 GB
A100s.

```bash
export DATA_ROOT=<prepared data root> RUN_ROOT=<run root>   # the plans name $DATA_ROOT/prepared/...
torchrun --standalone --nproc-per-node 4 -m ml_tracking.experiments.colliderml.pilot.train.lightning_fresh \
  --config configs/maskformer/pl_eg_pu200_bg2_s42.json --out work/runs/pl_eg_pu200_bg2_s42
# after a wall-clock stop, or a guard rollback (training_state.json names the checkpoint)
torchrun --standalone --nproc-per-node 4 -m ml_tracking.experiments.colliderml.pilot.train.lightning_fresh \
  --config configs/maskformer/pl_eg_pu200_bg2_s42.json --out work/runs/pl_eg_pu200_bg2_s42 \
  --resume work/runs/pl_eg_pu200_bg2_s42/checkpoints/last.ckpt
```

19 of the 23 plans continue the checkpoint of an earlier run. `configs/restart_parents.json` names the parent of
each: run, update, the sha256 of the checkpoint the released run started from, and its id in `models/manifest.json`
(`asset`). The eight parent checkpoints are in the model release:

```bash
python scripts/models.py fetch --used-by restart-parent    # 8 checkpoints, 1.4 GB, and 5 run plans
```

Without `--restart-from`, a plan starts from the local copy of its `asset`. `--restart-from` takes another
checkpoint, as a file or as a manifest id: for example `checkpoints/step-063000.ckpt` of your own run of
`pl_va_pu200_bg2_s42_w2048` for the VanillaMF fine-tunes (plans keep a checkpoint every 500 updates). `mltr-train`
checks the parent against the plan: the parent run and update, the recipe keys (all except those a restart note
frees), the LR up to the parent update, and, for a data change, the same training events in the same order. It
records the parent's sha256 and whether it equals the released one. With the eight released parents, this check
passes for all 19 plans and every sha256 equals the released one.

Four runs were continued from their own checkpoint at a later update and switched to contiguous decoder masks
there: `pl_fg_pu200_ext84k` at 71,000, the two window-4096 plans at 65,500, and `hsc_fg_pu200_bg2_s42` at 62,000.
The plan in `configs/maskformer` is the run's plan after the switch, and `configs/maskformer/stage1/` has its plan
before the switch. The two plans of a run have the same name and differ only in the keys of the switch.

`mltr-train` trains each of the four runs again in two stages: the stage-1 plan stops at the switch update
(`--stop-after-step`, the LR schedule stays that of the plan), and the plan of `configs/maskformer` continues from
the checkpoint of that update. For the three released trackers, stage 1 starts from the released parent of
`configs/restart_parents.json`, and the parent check of stage 2 accepts the run's own checkpoint of the switch update
when its saved plan equals the released plan in the recipe keys, its LR schedule agrees up to that update, and its
own record names that released parent as its start. `hsc_fg_pu200_bg2_s42` starts from random weights; it is the
parent of `hsc_fg_pu200_ext84k`, whose released checkpoint of update 63,000 is all that plan needs.

| Run | Switch update | Stage 1 starts from |
|---|---|---|
| `pl_fg_pu200_ext84k` | 71,000 | `pl_fg_pu200_bg2_s42`, update 63,000 |
| `pl_va_pu200_w4096_ft_published` | 65,500 | `pl_va_pu200_bg2_s42_w2048`, update 63,000 |
| `pl_va_pu200_w4096_ft_edgefilter_rw` | 65,500 | `pl_va_pu200_bg2_s42_w2048`, update 63,000 |
| `hsc_fg_pu200_bg2_s42` | 62,000 | random weights |

```bash
RUN=pl_fg_pu200_ext84k SWITCH=71000   # or the other three runs of the table
torchrun --standalone --nproc-per-node 4 -m ml_tracking.experiments.colliderml.pilot.train.lightning_fresh \
  --config configs/maskformer/stage1/$RUN.json --out work/runs/${RUN}_stage1 --stop-after-step $SWITCH
# later windows of stage 1 with --resume (and the same --stop-after-step) until the run stops at $SWITCH; then
torchrun --standalone --nproc-per-node 4 -m ml_tracking.experiments.colliderml.pilot.train.lightning_fresh \
  --config configs/maskformer/$RUN.json --out work/runs/$RUN \
  --restart-from work/runs/${RUN}_stage1/checkpoints/step-$(printf %06d $SWITCH).ckpt
```

Without `--restart-from`, the three released trackers still start stage 2 from the released parent, with contiguous
decoder masks from the start: the same parameters, loss and matching, computed with another attention kernel. We
ran the parent check of stage 2 on the released runs' own checkpoints of the four switch updates: it accepts all
four and reports the released SHA-256. It refuses a checkpoint of another update, one whose run started from another
parent, and the stage-1 plan with its own checkpoint. We did not train either stage with `mltr-train`.

### Checks against the released training code

The tests in `tests/experiments/colliderml/pilot/test_released_recipe.py` pin values computed with the private
training code on the same inputs: the parameter groups of the VanillaMF, RopeMF, GraphMF and GraphMF-kNN models,
the LR of 28 listed updates of three plans, the spike-guard decisions on a synthetic sequence of 1,062 gradient
norms, and the pT-weighted mask loss and its gradient. For these 23 plans the private code and the port give the same
LR, to the last bit, at 14 to 20 updates of each plan around the warmup, the decay and the re-warm-up.

A GPU check ran the private trainer and `mltr-train` from the same initial state, seed, data and GPU count: one A100
80 GB, `world_size` set to 1 in both plans, deterministic algorithms where PyTorch has them, no ACTS validation. The
restart used the released parent checkpoint with its RNG state cut to one rank. The GPU kernels are not
bit-deterministic (the flash-attention backward pass in bf16 is not), so two runs of the private trainer already
differ after the first update. We compare the port with the private trainer against that spread, from a second run of
the private trainer:

| Plan | Updates | Max loss difference, port vs private (private vs private) | LR difference | Total parameter norm at the end, relative difference (private vs private) | Largest relative difference of one tensor norm (private vs private) |
|---|---|---|---|---|---|
| `pl_eg_pu200_bg2_s42`, from random weights | 1 to 50 | 0.66 (7.2) | 0 | 3.0e-6 (2.5e-6) | 0.10 (0.10) |
| `pl_va_pu200_w2048_ft_published`, restart from `pl_va_pu200_bg2_s42_w2048` at 63,000 | 63,001 to 63,050 | 0.21 (0.21) | 0 | 5.4e-6 (4.2e-6) | 2.7e-3 (1.3e-2) |

In both plans the loss of the first update is equal to all printed digits, the event of every update is the same,
and the initial parameters have the same sha256. The guard skipped update 63,001 of the restart as a gradient spike in
every run, with the same restored median (7.574). We ran this update four times with the private trainer and three
times with `mltr-train`. Its gradient norm lay between 437.7 and 452.7 in these runs, without a split by trainer. The
gradient norm of the next update lay between 13.60 and 13.68.

The in-loop validation of `mltr-train` runs the ACTS evaluation of `mltr-evaluate` on the GPU node, which needs up
to about 400 GB of host memory (more than a one-GPU share of a node); a plan without `raw_validation` skips it and
keeps the loss validation every `validate_every` updates.

### PU0 plans

`mltr-train` trains 287 of the 295 PU0 plans in `configs/pu0_ablation` as they are, each on one GPU. It
refuses the 8 dynamic-query plans (`le1_v62606`, `le3_v6_t0.1_q256_lr05`, `"mode": "vanilla_dq"`): they were trained
with hepattn commit `1df05cc`, and that code is not ported.

The PU0 code is in `experiments/colliderml/pu0/`. We ported it from the PU0 code records of the model release
(`code.maskformer.pu0.*`, patches against `5061ca0`). The seven model files that trained the released PU200 trackers
are unchanged: where the PU0 code changed them, the change is in a new module. The plan keys:

| Plan key | What `mltr-train` does |
|---|---|
| `loss_variant` | the loss and matching variations `softmax_ce_lossonly`, `final_only`, `focal_only`, `dice_only`, `shared_cost`, `sinkhorn_full` (with `eps_scale`) and `softmax_full` (`pu0/loss_variants.py`, `pu0/appendix_matching.py`) |
| `blocks` | `denoising` and `infonce` (`pu0/building_blocks.py`); `hinge`, `oc_aux`, `influencer_aux` and `ignore_nontarget` (`pu0/blocks_r3.py`); `dynamic_knn`, `flex_headwin`, `flex_knn` and `graph_free` (`pu0/encoder_blocks.py`); the LSH attention of HEPTv2 in place of the FlexGeo box (`lsh`, `pu0/lsh_blocks.py`); the decoder-free edge, condensation and token heads (`decoder_free`, `pu0/litemu_blocks.py`); the Refiner (`refiner`, `pu0/refiner_blocks.py`) |
| `maskformer.edge_features`, `maskformer.mask_attention` | `false`: the EdgeGeo encoder gets zero relative geometry, the decoder no mask attention (`pu0/model_options.py`) |
| `mapped_init` | the 4-layer decoder starts from the tensors of the 12/8-layer default model of the same seed (`pu0/mapped_init.py`) |
| `hit_features` without `mode` | the first layer of the hit input net gets the cluster columns (`D1nocharge`, `D2`); its existing weights are kept |
| `param_sidecars` | the truth track parameters of every cached target, for the token head: `python -m ml_tracking.experiments.colliderml.pilot.data.param_sidecars --cache <unfiltered cache.json> --out <dir> --consolidate <file.pt>` |
| `optimizer.kind`, `optimizer.decay: matrices` | Lion, with weight decay on every trainable 2-D parameter (the Refiner plans) |
| `instrumentation` | accepted without effect on training: activation and mask statistics of the PU0 runs, for logging |

A Refiner plan names its frozen tracker by the checkpoint of the tracker's training run, with its sha256. That file
is not released. The model release has its weights export, and `models/manifest.json` links the two (`source_sha256`
of the bundle member). Pass the export, or the bundle that holds it, with `--tracker-checkpoint`:

```bash
export DATA_ROOT=<prepared data root> RUN_ROOT=<run root>
mltr-train --config configs/pu0_ablation/ref_c_lion08_60k_s1001.json --out work/runs/ref_c_lion08_60k_s1001 \
  --tracker-checkpoint <maskformer_pu0_emu_tok_step060000.tar>
```

`load_model` (`pilot/infer/checkpoint.py`) builds the PU0 models from the run config in a checkpoint. Every checkpoint
of the PU0 bundles except the dynamic-query ones loads into it strictly.

Checks against the private trees. For one run of each of the 46 families with a bundle, we built the model with the
port and with the private tree of its code record, on CPU in fp32, with the SciPy solver in place of `lap1015`:

- The initial parameters have the sha256 that the released run config records.
- On one training event of the PU0 cache, every loss term and every output of the forward pass is equal to the last
  bit. The gradient norms of single tensors differ by at most 6e-8 of the largest one.
- The released checkpoint of that run gives the same outputs on one validation event, bit for bit.

`tests/experiments/colliderml/test_pu0_recipe.py` pins, for 40 families on a tiny model, the initial sha256 and the
loss terms that the private trees give. The unit tests of the private trees are ported as `test_pu0_*.py`.

A GPU check ran both trainers for 50 updates from random weights (the Refiner from the released tracker export), as
for the PU200 plans above: one A100 80 GB, deterministic algorithms where PyTorch has them, no ACTS validation. The
spread is that of two runs of the private trainer; for `ab_denoise_eg_s1001`, of four:

| Plan | Max loss difference, port vs private (private vs private) | LR difference | Total parameter norm at the end, relative difference (private vs private) | Largest relative difference of one tensor norm (private vs private) |
|---|---|---|---|---|
| `le2_tok_b_lr1_s1001`, TrackFormers-inspired token tracker | 2.9e-4 (2.3e-4) | 0 | 3.6e-9 (9.4e-9) | 1.5e-3 (3.3e-3) |
| `ref_c_lion08_60k_s1001`, Refiner on that tracker | 5.0e-3 (4.2e-3) | 0 | 1.5e-8 (2.6e-8) | 6.1e-3 (6.1e-3) |
| `ab_denoise_eg_s1001`, GraphMF with denoising queries | 2.3 to 7.0 (1.0 to 3.9) | 0 | 2.2e-8 to 3.7e-7 (9.5e-8 to 5.7e-7) | 0.044 to 0.11 (0.038 to 0.11) |

In every run the event of every update and the initial parameters are the same. In `ab_denoise_eg_s1001` the
gradient norm of single updates differs by up to a factor 10 between two runs of the same trainer. We ran it three
times with `mltr-train`: two of those runs differ by up to 6.1 in the loss, so the larger loss differences are not
specific to the port.
