# `acorn/` — GNN4ITk acorn baseline

Runs [acorn](https://gitlab.cern.ch/gnn4itkteam/acorn)'s module-map + GNN
track-finding chain against ColliderML and emits the canonical predictions
contract (`docs/predictions_schema.md`).

**Status:** validated end-to-end on a Tesla T4 GPU (2026-07-24, docker) and
again on an H100 NVL (2026-08-28, singularity, see "Example run" below) —
predict, host-side scoring, and report, all on real ColliderML data. **A GPU
is required**; there is no CPU fallback (see "Pipeline gotchas" below).

## Released GNN of the paper

The paper's GNN is `checkpoint.acorn.9n4w1opj.step2424000` (`models/manifest.json`), run on the saved graphs of the
new-cut module map with the Acorn revision of the tag `colliderml-paper-gnn` of
[OpenDataDetector/acorn](https://github.com/OpenDataDetector/acorn); the container's Acorn lacks the `hit_cosphi`
and `hit_sinphi` features it reads. The tracks are FastWalkthrough on the saved edge scores, with the Acorn revision
of the tag `colliderml-paper-track-building`:

```bash
ACORN_SRC=<acorn checkout at colliderml-paper-gnn> bash scripts/run_acorn_graphs.sh \
  --manifest <graph manifest.json> --split validation --events 8 --out work/predictions/gnn-cc
# then, in the same image, with PYTHONPATH=<checkout at colliderml-paper-track-building>:baselines/acorn:packages/tracking_core/src
python baselines/acorn/adapter/rebuild_tracks.py --manifest <graph manifest.json> --graph-root <graphs> \
  --scores-from work/predictions/gnn-cc --out work/predictions/gnn --builder fastwalk --events 8 \
  --score-cut-cc 0.075 --walk-min 0.2 --walk-add 0.6
```

`scripts/run_acorn_graphs.sh` starts the container with Shifter, the container runtime of NERSC. The README at the
repository root ("Train, infer, evaluate") gives the same command with Apptainer and Docker.

The rest of this README describes the earlier end-to-end example (module map and GNN from raw ColliderML, other
checkpoints); the paths in it are examples.

## Training time on one GPU

Run the hidden-128 benchmark from the Acorn environment (Acorn revision `7e10a43fb3ad2bfa5a39c1f233e8cd6ec183e51d`) on an idle GPU:

```bash
CUDA_VISIBLE_DEVICES=0 uv run --no-sync python /path/to/baselines/acorn/scripts/time_training.py \
  --checkpoint /path/to/acorn_newcuts_hidden128_80k_step1616000.ckpt \
  --graphs /path/to/full_odd_new_cuts/graph_construction --output training-result.json
```

Use the same training files and Acorn environment at both sites. The script restores the model, optimizer and scheduler, uses the normal Acorn loader on the first 320 sorted training graphs, and disables validation. After 20 warmup updates it measures 300 consecutive updates on one wall clock, including time waiting on storage, preprocessing and device transfers. The final JSON includes elapsed time, mean step and forward times, and peak GPU memory allocated by PyTorch. Divide A100 elapsed seconds by H100 elapsed seconds for the training-time factor. Record the storage location and whether inputs were already cached when reporting the result.

The [H100 NVL reference result](results/training-h100-nvl.json) records 157.39 seconds for the 300 measured updates. On Perlmutter, the median of three runs is 238.05 seconds (793.5 ms per update) on an [A100-SXM4-80GB](results/training-a100-sxm4-80gb.json) and 264.75 seconds (882.5 ms per update) on an [A100-SXM4-40GB](results/training-a100-sxm4-40gb.json), giving A100/H100 factors of 1.51 and 1.68. New runs record UTC timestamps around `Trainer.fit` (including warmup), the script hash, and the imported Acorn checkout's commit when available.

## Pipeline

acorn has no pipeline orchestrator of its own — `acorn infer <config.yaml>`
runs exactly one stage, chained to the next by directory (a stage's
`stage_dir` becomes the next stage's `input_dir`; see acorn's own
`examples/Example_1/README.md`). `adapter/run.py` drives the same four-stage
chain by calling acorn's per-stage entrypoint
(`acorn.core.infer_stage.infer`) once per stage, in order:

1. **data_reading** (`ColliderMLReader`) — ColliderML parquet -> per-event `.pyg` graphs.
2. **graph_construction** (`PyModuleMap`, or `PyMMGGraphBuilder` with `--graph-builder pymmg`) — candidate edges from the mounted module map.
3. **edge_classifier** (`InteractionGNN2`) — per-edge scores from the mounted checkpoint.
4. **track_building** (`ConnectedComponents`, or `FastWalkthrough` with `--track-builder fastwalkthrough`) — per-hit track labels from the scored edges.

The final stage's `graph.hit_id` / `graph.hit_track_labels` map directly onto
`event_id` / `hit_id` / `predicted_track_id` in the predictions contract — no
value transformation, just a rename (`adapter/convert.py`). acorn's `hit_id`
is the positional index of the hit in ColliderML's `tracker_hits` per-event
list columns (ColliderML ships no `hit_id` column, so acorn always assigns
`arange(n_hits)` — see `colliderml_reader.py`), which is exactly the
convention `tracking_core`'s eval joins truth on.

### Truth-GNN validation

Pass `--gnn-mode truth` to replace GNN inference with binary `edge_y` truth
scores on the **existing module-map graph**. The normal connected-components
stage then assembles candidates using the same score cut; host-side evaluation
fits them through the same ACTS chain. A checkpoint is optional in truth mode;
the module map is still required. The default `--gnn-mode full` retains learned
GNN inference and requires a checkpoint.

This comparison isolates classification losses conditional on the module-map
graph. Missing graph edges stay missing: this is not a reconstruction from all
particle-truth edges. `--score-cut` must be strictly between 0 and 1 in truth
mode. Prediction metadata records the mode, resolved stage settings, and a null
checkpoint for truth mode.

Run both modes and produce an overlaid PDF with an available checkpoint from
the `gofyj4c0` training run (or set `CHECKPOINT` to your chosen model):

```bash
CHECKPOINT='gnn/artifacts/best-gofyj4c0-val_loss=0.004190-epoch=22.ckpt' \
COMPARE_GNN=1 CONFIG_ID=ttbar_pu0 MAX_EVENTS=5 \
  bash baselines/acorn/scripts/run_acorn_example.sh
```

The output directory contains `full/` and `truth/` predictions and histogram
bundles, plus `report.pdf`. Existing path overrides still apply. For truth mode
alone, set `GNN_MODE=truth` instead of `COMPARE_GNN=1`. Use separate work directories
when running the adapter manually so intermediate graphs from different runs do
not mix.

The report supports any number of named pipelines, independently of Acorn:

```bash
uv run --no-sync python packages/tracking_core/scripts/make_report.py \
  --input outputs/acorn/full/histograms.pkl "Acorn full GNN" \
  --input outputs/acorn/truth/histograms.pkl "Acorn truth GNN" \
  --output-pdf outputs/acorn/comparison.pdf
```

Every pipeline is overlaid on the existing performance pages. Shared particle
truth and ColliderML reference curves appear once; ratio panels always divide
by ColliderML reference and are hidden when it is absent. Acorn truth GNN is a
separate pipeline curve from the evaluator's particle-truth tracks.

Each `--input PATH [LABEL]` accepts an optional label, defaulting to the bundle's
implementation metadata. Labels must be unique across inputs; both Acorn modes
use `baselines:acorn`, so provide distinct labels when comparing them.

Comparisons require matching evaluation provenance (data paths, event selection,
geometry, field, material and cuts), histogram axes and shared baselines. Older
histogram bundles still support single-run reports with `--input`; regenerate
them with `run_eval.py` before comparing multiple inputs.

Adapter unit tests run without Acorn installed:

```bash
uv run pytest baselines/acorn/tests/test_truth_gnn.py
```

### Module map file

`graph_construction` (`PyModuleMap`) reads a module map's `.triplets.root`
file only (`module_map.path` in `configs/module_map.yaml`) —
`PyModuleMap.load_module_map_uproot` opens a single ROOT file (tree
`TreeModuleTriplet`) whose columns already combine doublet-12, doublet-23,
and triplet-level statistics. A module map's companion `.doublets.root`
artifact is a separate file and is not needed.

### pymmg graph builder (`--graph-builder pymmg`)

`--graph-builder pymmg` swaps `PyModuleMap` for acorn's `PyMMGGraphBuilder`
(`configs/module_map_pymmg.yaml`). That's the CUDA
[ModuleMapGraph](https://gitlab.cern.ch/gnn4itkteam/ModuleMapGraph) builder the
`full_odd_meanrms4` GNN checkpoints were trained on, and it is much faster at
pu200. It reads both `<map>.triplets.root` and `<map>.doublets.root`: pass the
triplets file as `--module-map-name` and keep the doublets file next to it.

The acorn image doesn't ship pymmg, and pymmg needs ROOT, Boost and TBB, which
come from the LCG_107_cuda view on `/cvmfs`. Under singularity, on a host with
`/cvmfs`:

```bash
bash baselines/acorn/scripts/build_pymmg.sh     # once: builds in the image -> local_models/pymmg
GRAPH_BUILDER=pymmg bash baselines/acorn/scripts/run_acorn_example.sh
```

`build_pymmg.sh` compiles with LCG's nvcc 12.5 (the image's 12.1 can't compile
pymmg's `std::source_location`). By default it builds MMG `master@d8a9b465`,
whose GPU scan fixes came after the `1.4.2` tag that pymmg pins.
`run_acorn_example.sh` binds `/cvmfs` and `PYMMG_DIR` and sets ROOT's
environment. Only TBB goes on `LD_LIBRARY_PATH`, since the view's `lib64` also
holds a `libcudart` that would shadow torch's. The adapter checks that pymmg
imports before any stage runs.

The Dockerfile doesn't include pymmg (no ROOT/Boost in the image), so the
docker path supports only the default `--graph-builder pymodulemap`.

### FastWalkthrough track building (`--track-builder fastwalkthrough`)

Runs acorn's `FastWalkthrough` instead of `ConnectedComponents`: connected
components on edges above `score_cut_cc`, then walks through the remaining
junctions. The cuts live in `configs/track_building_fastwalkthrough.yaml`
(upstream's example values), so `--score-cut` has no effect here.
`reuse_hits` stays off: every hit gets at most one track label.
Launcher: `TRACK_BUILDER=fastwalkthrough`.

### acorn diagnostic plots (`--acorn-eval-events N`)

Runs `acorn eval` after each stage on its first N events, with
`configs/eval/<stage>_eval.yaml` merged over the stage's infer config:

- module map: edge-wise efficiency vs pT and eta;
- GNN: edge-wise efficiency at score 0.5; ROC curve, AUC and score distribution
  (`gnn_roc_eval.yaml`, capped separately by `--acorn-roc-events`, default 200);
- track building: acorn's ATLAS-style matching summary, efficiency vs pT and
  eta, and the per-track matching table `matching_df.csv`.

Target particles match the tracking_core report: pT > 1 GeV, |eta| < 3,
at least 5 hits. Plots, arrays and summaries are copied to
`<out>/acorn_eval/<stage>/`, and the merged configs are stored in `meta.json`.
Launcher: `ACORN_EVAL_EVENTS=N`.

The GNN ROC keeps every edge score plus a string label per edge in memory
(about 10 GB per 100 pu200 events), hence its own cap. The efficiency plots
only keep per-particle arrays and run on all N events.

### Model artifacts — not checked in

No model artifacts are checked into this repo (`models/` and `local_models/`
are both gitignored) — the "Example run" below pulls them straight from EOS:

- GNN checkpoint:
  `$CERN_PROJECT/gnn_colliderml/full_odd_meanrms4/gnn/artifacts/best-gofyj4c0-val_loss=0.004190-epoch=22.ckpt`
- Module map ("meanrms4", full ODD):
  `$CERN_PROJECT/gnn_colliderml/full_odd_meanrms4/module_maps/colliderml_full_meanrms4_80000evts.triplets.root`

Any other acorn checkpoint + module map pair works too — point
`scripts/run_acorn_example.sh`'s `MODELS_ROOT`/`CHECKPOINT`/`MODULE_MAP` at
it (or `--checkpoint-name`/`--module-map-name` directly, both required —
this baseline has no default artifacts).

## Build (from the repository root)

```bash
docker build -t mltracking-acorn -f baselines/acorn/Dockerfile .
```

The image is a thin layer on the official
`gitlab-registry.cern.ch/gnn4itkteam/acorn` image (acorn + torch +
torch-geometric + cudf/cugraph already installed there) plus `tracking_core`
(schema + I/O only — not the `[eval]`/pyacts extra) and this baseline's
`adapter/` + `configs/`.

**Pin note:** the Dockerfile is pinned to the digest resolved for `:latest` on
2026-07-22 (acorn commit `b65fbcd`, merge of `fix-graph-dataset-pygz`),
confirmed to contain `acorn/stages/data_reading/models/colliderml_reader.py`.
Re-verify both when bumping the digest.

It's a CUDA base image and this baseline requires a GPU — run with `--gpus
all` (see "Run" below).

### docker vs. singularity

No image build is needed to run under singularity — see "Example run"
below. `singularity` has no Dockerfile parser, so on a host without
docker/podman/buildah, `scripts/run_acorn_example.sh` instead pulls the
pinned image straight from its registry (`docker://...`, the same digest as
the Dockerfile's `FROM` line) and bind-mounts `adapter/` + `configs/` plus
`packages/tracking_core/src` into it, rather than installing anything. This
works because the pinned image already ships polars/pyarrow/pandas
(`colliderml_reader.py` needs them itself), and `tracking_core`'s package
`__init__` is lazy — `from tracking_core.schema import write_predictions`
(all `adapter/run.py` needs) doesn't pull in `.io`'s `colliderml`
dependency. Docker's build step still works for anyone who has docker; the
two are independent equivalent paths to the same running adapter.

## Data

acorn's `ColliderMLReader` wants ColliderML raw parquet in Hugging Face
layout, not the in-memory frames `tracking_core.io.load_split` returns:

```
<data_dir>/
├── <config_id>_tracker_hits/
│   └── data/*.parquet
└── <config_id>_particles/
    └── data/*.parquet
```

Provision it once on the host (e.g.
`huggingface-cli download CERN/ColliderML-Release-1`) and mount it
read-only — this also guarantees the host-side eval scores against the exact
same shards the container predicted on.

`ColliderMLReader`'s own glob is recursive (`<dir>/**/*.parquet`), so an
un-nested export works too — either layout is fine for `--data-dir`. The
host-side scoring/report tools are pickier (they want the leaf directory
containing the shards directly); `scripts/run_acorn_example.sh` auto-detects
which layout it was given.

## Run

```bash
docker run --rm --gpus all \
  -v <models_dir>:/models:ro \
  -v <colliderml_data_dir>:/data:ro \
  -v $PWD/outputs:/outputs \
  mltracking-acorn \
  --config-id ttbar_pu0 --object-level tracker_hits --split test \
  --max-events 4 \
  --models-dir /models \
  --checkpoint-name <checkpoint filename, relative to --models-dir> \
  --module-map-name <module map filename, relative to --models-dir> \
  --data-dir /data \
  --out /outputs/acorn
```

`--max-events`, `--checkpoint-name`, and `--module-map-name` are all
**required** (this baseline has no default model artifacts at all — see
"Model artifacts" above). `--max-events` must not exceed the number of
events actually present under `--data-dir`: acorn's `ColliderMLReader`
assigns exactly this many events into its internal test set via a seeded
`random_split`, and raises if fewer are available. `--score-cut` (default
`0.5`) is acorn's edge-score threshold for `ConnectedComponents`.

Outputs land at `outputs/acorn/{predictions.parquet,meta.json}`.

## Example run

`scripts/run_acorn_example.sh` is the checked-in, runnable record of how to
invoke this baseline — the replacement for the old CI workflow (removed:
the image is too large to build on GitHub-hosted runners). It drives
singularity end to end: pull the pinned image (no build), run the
four-stage chain against a concrete checkpoint + module map on EOS (see
"Model artifacts" above), then render the host-side report PDF.

```bash
bash baselines/acorn/scripts/run_acorn_example.sh
```

Every path is an env var with a default, overridable without editing the
file — `SIF`, `MODELS_ROOT`, `CHECKPOINT`, `MODULE_MAP`, `DATA_DIR`,
`CONFIG_ID`, `MAX_EVENTS`, `OUT_DIR`; see the script's header comment.

**SELinux note (podman + Fedora, or similar):** if the container gets a
`PermissionError` reading the mounted files even though the host permissions
look fine, that's SELinux, not a real DAC issue. Add `--security-opt
label=disable` to the `run` command rather than relabeling the mounts
(`:z`/`:Z`) — relabeling mutates the host directory's SELinux context in
place, which is especially unwelcome on a large, possibly shared ColliderML
data directory.

## Score (host-side)

Scoring needs `tracking_core[eval]` (pyacts/ACTS) and is **not** installed in
this image — it runs on the host against the same mounted directories.
`tracking_core[eval]` installs pyacts 48.5 or later from PyPI;
`uv sync --package tracking_core --extra eval` picks it up.

`hits_dir`/`particles_dir` are ColliderML object *directories* (not single
shard files), and `geoid_map` is the gen1→gen3 geometry-id CSV consumed as
`geoIdMapPath` (built by `scripts/build_colliderml_geoid_map.py`, checked in
zstd-compressed at `config/geoid_map.csv.zst` — see its docstring for why
this must come from exact gen1 detector-element geometry, not a hit-based
spatial guess).

`material_map` is optional: a gen3 JSON material map decorating the
geometry's *portal* surfaces before fitting — gen3's sensitive module
surfaces don't carry material themselves, so the ODD's material (beam pipe,
support structures, services) lives on portals instead (see
`colliderml_readers._apply_material_map`, which overrides
`visitPortal`, not `visitSurface`). Without it, the KF fit's
`multipleScattering`/`energyLoss` corrections have no material to act on.
Checked in zstd-compressed at `config/material_map.json.zst` (~260MB raw,
~11MB zstd -19). Like `geoid_map`, `.gz`/`.zst` paths are decompressed to a
temp file automatically before ACTS reads them.

A small scoring script:

```python
# score_acorn.py
from tracking_core.eval import dump_eval_histograms
from tracking_core.summary import efficiency, summarize

bundle = dump_eval_histograms(
    "outputs/acorn",
    hits_dir="<data_dir>/<config_id>_tracker_hits/data/<config_id>_tracker_hits",
    particles_dir="<data_dir>/<config_id>_particles/data/<config_id>_particles",
    geoid_map="config/geoid_map.csv.zst",
    odd_json="<path-to-odd-geometry.json>",
    material_map="config/material_map.json.zst",  # optional
    tracks_dir="<data_dir>/<config_id>_tracks/data/<config_id>_tracks",  # optional -- adds a "reference" sample
    output_pickle="outputs/acorn/histograms.pkl",
    num_events=8,
    min_measurements=5, selections=("technical",), working_points=None,
)
print(efficiency(summarize(bundle), "proto", selection="technical"))
```

Summary readers accept `sample` in `("truth", "input", "reference"[if tracks_dir given])`
and level `"proto"` or `"kf"`. The samples are scored through
the identical downstream chain, so any difference between them comes only
from the hit assignment (particle-truth, predictions.parquet, or
ColliderML's own published tracks).

```bash
uv run python score_acorn.py
```

## Report (host-side)

Same directories/environment as scoring above, plus matplotlib/mplhep (also
pulled in by `tracking_core[eval]`). Two steps -- run the (expensive) ODD KF
chain once and pickle its histograms, then render as many PDFs from that
pickle as you like without rerunning ACTS (see
`tracking_core.eval.dump_eval_histograms` / `tracking_core.report.render_report`):

```bash
uv run python packages/tracking_core/scripts/run_eval.py \
  --predictions-dir outputs/acorn \
  --hits-dir <data_dir>/<config_id>_tracker_hits/data/<config_id>_tracker_hits \
  --particles-dir <data_dir>/<config_id>_particles/data/<config_id>_particles \
  --tracks-dir <data_dir>/<config_id>_tracks/data/<config_id>_tracks \
  --geoid-map config/geoid_map.csv.zst \
  --odd-json <path-to-odd-geometry.json> \
  --material-map config/material_map.json.zst \
  --output outputs/acorn/histograms.pkl

uv run python packages/tracking_core/scripts/make_report.py \
  --input outputs/acorn/histograms.pkl \
  --output-pdf outputs/acorn/report.pdf
```

`make_report.py` imports no ACTS/pyacts -- rerun it freely while iterating
on plot styling. The rendered PDF overlays the available samples on each
page:

1. Prototrack pattern-recognition performance (efficiency/fake-rate/
   duplication-rate vs eta and pT), reference vs input.
2. Fitted-track (KF) pattern-recognition performance, same metrics,
   reference vs input.
3. Track-fitting performance (resolution mean/width vs eta for
   d0/z0/phi/theta/qop, plus nMeasurements/nHoles/nOutliers vs eta), truth
   vs reference vs input.

into a single PDF. The reference sample only appears if `--tracks-dir` was
given to `run_eval.py` (not every ColliderML sample ships published tracks).

## Pipeline gotchas

Things that surfaced only by actually running the pipeline. None required
touching the pinned/vendored acorn source.

### acorn is installed editable at `/workspace/acorn` in the base image

Matters only under singularity: the base image `pip install -e`s acorn into
`/workspace/acorn` via an import-hook-based editable install (invisible on
`sys.path`, so it survives an overridden `PYTHONPATH` — but not a bind mount
*onto* `/workspace` itself, which would shadow the source tree it points at
and break `import acorn`). `scripts/run_acorn_example.sh` binds the adapter
+ configs at `/mnt/baseline` instead, for exactly this reason.

### `variable_with_prefix: true` must be set in every stage config

Not just the reader's — a bug in this baseline's own configs, not acorn.
`PyModuleMap` and `ConnectedComponents` load no checkpoint, so they only see
whatever's in their own YAML; `InteractionGNN2` *does* load a checkpoint and
inherits the key from its hparams. Without it in `module_map.yaml`,
`build_graphs()` stripped the `hit_`/`edge_`/`track_` prefixes before saving
(`edge_y` → `y`), and the GNN stage — correctly assuming the checkpoint's
prefixed convention — never re-added it, causing `AttributeError:
'GlobalStorage' object has no attribute 'edge_y'`.

### `ACORN_SAVE_PYG_UNCOMPRESSED=1`

acorn's `save_pyg`/`load_datafiles_in_dir` pairing *had* a compression/glob
mismatch (`save_pyg` defaults to gzip-compressing output, older
`load_datafiles_in_dir` built its glob for the uncompressed name only) —
already fixed upstream by `fix-graph-dataset-pygz`, merged 2026-07-22 and
included in the pinned image. `adapter/run.py` still sets this regardless:
simple, deterministic, doesn't lean on the newer dual-glob code path.

### Per-stage event counts are threaded forward, not guessed

Stages 2-4 load their input via `GraphDataset`, which *asserts* the
discovered file count equals the requested count exactly. A stage can
legitimately drop events (empty hits, unmatched particles, null graphs), so
the adapter counts actual `.pyg` files after each stage and feeds that count
into the next stage's config rather than assuming `--max-events` survives
unchanged.
