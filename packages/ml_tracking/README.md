# ml_tracking

MaskFormer track finders on ColliderML, built on [hepattn](https://github.com/samvanstroud/hepattn) (pinned commit
in `pyproject.toml`): VanillaMF (the windowed MaskFormer of the hepattn TrackML configs), RopeMF (geometric box
attention with rotary position encoding), GraphMF (module-map graph attention with an edge-aware relational encoder)
and GraphMF-kNN (GraphMF with the dynamic-kNN encoder block), their hit filters, training and inference.

Module names, plan keys and run names keep the historical spellings: FlexGeo (`fg`, `geometric_flex`) is RopeMF,
EdgeGeo (`eg`) is GraphMF, `va` is VanillaMF and `dynknn` is GraphMF-kNN.

## Layout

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
# Train a tracker from a run plan (one GPU; `world_size` > 1 plans run under torchrun). The released plans in
# configs/ are refused as they are: see "What mltr-train reproduces" below.
mltr-local --out work/jobs/eg --minutes 240 --phase train -- \
  mltr-train --config work/plans/eg.json --out work/runs/eg
# Resume after a wall-clock stop
mltr-local --out work/jobs/eg-2 --minutes 240 --phase train -- \
  mltr-train --config work/plans/eg.json --out work/runs/eg \
  --resume work/runs/eg/checkpoints/last.ckpt

# Predictions with a released checkpoint (object 0.2, mask 0.5 as in the paper; shared hits by default)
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
fixture that `--raw` takes. This repository does not build these graphs from ColliderML (`AUDIT.md`, gap 7).
The evaluation keeps every working point and selection in memory: one evaluation of 8 PU200 events peaked at about
400 GB of host memory (a whole CPU node). The in-loop validation of `mltr-train` runs the same evaluation on the
GPU node: on a one-GPU share it ran out of host memory, so a short test run needs `validate_every` above `steps`.

VanillaMF trackers and the window hit filters (`"mode": "vanilla"`, `"backend": "flash"` in their plans) call
flash-attn, which `uv.lock` does not install; without it `mltr-infer` stops and says so. Install a flash-attn
2.8 build for the locked torch and CUDA into the environment first. GraphMF, GraphMF-kNN, RopeMF and their filters do
not use it.

The run plans name their prepared data as `$DATA_ROOT/prepared/<level>/...`; set `DATA_ROOT` (see `.env.example`).
`--calibration` takes a directory with the filter's `calibration.json` and `source_checkpoint.pt`: the released
hit-filter checkpoint and calibration (`models/manifest.json`, kinds `checkpoint` and `calibration`) under those two
names. `python -m ml_tracking.experiments.colliderml.pilot.<group>.<module>` works for every command.

## What mltr-train reproduces

This package builds the released models: every plan in `configs/maskformer` builds its tracker, and the PU200
checkpoints without cluster features load into it strictly (`tests/test_released_models.py`, when the checkpoint
files are available). The inference path (`mltr-infer`) and the evaluation (`mltr-evaluate`) are here.

`mltr-train` does not reproduce the training of the released checkpoints. We trained them with private training
trees (`AUDIT.md`, gap 8). Their run plans in `configs/maskformer` and `configs/pu0_ablation` name settings that the
trainer of this repository does not have:

| Plan key | Training of the released checkpoints | `mltr-train` here |
|---|---|---|
| `optimizer` | Lion with weight decay 1.0 on the weight matrices of the encoder and decoder attention and dense blocks, and 0 on the other parameters | Lion with weight decay 1e-5 on every parameter |
| `schedule_wsd` with `warmup_steps`, `decay_start`, `end_factor` | warmup, constant and linear decay given in updates: for GraphMF, 1,500 warmup updates and decay from update 78,000 to 84,000 | the same shape given by `warmup_fraction` and `decay_fraction` (defaults 0.015 and 0.2), or OneCycle without `schedule_wsd` |
| `switches.target_weights`, `pt_sidecars` | the matched Dice and focal mask losses are weighted per target by its pT | no target weights |
| `spike_guard` | an update whose gradient norm is above 20 times the median of the last 500 updates is skipped, and the run can go back to an earlier checkpoint | no guard: a non-finite loss stops the run |
| `restart_from`, `restart_warmup` | 19 of the 23 PU200 trackers continue the checkpoint of an earlier run, most of them from update 63,000 | training starts from random weights; only `wsd_branch` continues a run of this trainer |
| `hit_features` | cluster features as extra hit inputs (two trackers) | not available |
| `validate_large_every`, `validation_events_large`, `acts_repo`, `require_new_cut_graphs` | validation rounds on 128 events, the checkout used for the in-loop evaluation, a check of the graph inputs | not available |

`mltr-train` reads the plan first. If the plan has a key that the trainer does not apply, it stops and lists the keys,
so a released plan is not trained with another recipe under the same name. All 23 PU200 plans and all 284 PU0 plans
are refused for this reason. To train with the recipe of this trainer, copy a plan, remove the listed keys and give
`schedule_wsd` as fractions. That is another training than the one of the released checkpoint with the same name,
and the numbers of the paper do not apply to it.
