# ml_tracking

MaskFormer track finders on ColliderML, built on [hepattn](https://github.com/samvanstroud/hepattn) (pinned commit
in `pyproject.toml`): the windowed MaskFormer of the hepattn TrackML configs, FlexGeo (geometric box attention with
rotary position encoding), EdgeGeo (module-map graph attention with an edge-aware relational encoder) and the
dynamic-kNN encoder block, their hit filters, training and inference.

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
# Train a tracker from a released run plan (one GPU; `world_size` > 1 plans run under torchrun)
mltr-local --out work/jobs/eg --minutes 240 --phase train -- \
  mltr-train --config configs/maskformer/pl_eg_pu200_ext84k.json --out work/runs/eg
# Resume after a wall-clock stop
mltr-local --out work/jobs/eg-2 --minutes 240 --phase train -- \
  mltr-train --config configs/maskformer/pl_eg_pu200_ext84k.json --out work/runs/eg \
  --resume work/runs/eg/checkpoints/last.ckpt

# Predictions with a released checkpoint (object 0.2, mask 0.5 as in the paper; shared hits by default)
mltr-local --out work/jobs/infer --minutes 60 --phase inference -- \
  mltr-infer --checkpoint <checkpoint> --manifest <graph manifest.json> --split test --events 1000 \
  --calibration <filter dir> --object-threshold 0.2 --mask-threshold 0.5 --out work/predictions/eg

# ACTS evaluation (pre-fit and fitted levels, every working point)
mltr-evaluate --predictions work/predictions/eg --combined --raw <raw validation dir> --events 1000 \
  --working-points --out work/eval/eg
```

The run plans name their prepared data as `$DATA_ROOT/prepared/<level>/...`; set `DATA_ROOT` (see `.env.example`).
`--calibration` takes a directory with the filter's `calibration.json` and `source_checkpoint.pt`: the released
hit-filter checkpoint and calibration (`models/manifest.json`, kinds `checkpoint` and `calibration`) under those two
names. `python -m ml_tracking.experiments.colliderml.pilot.<group>.<module>` works for every command.
