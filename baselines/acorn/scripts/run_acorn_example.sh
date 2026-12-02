#!/usr/bin/env bash
# Example run of the acorn baseline: the checked-in replacement for CI now
# that the acorn image is too large to build on hosted runners (removed
# along with the old workflow -- see git history / PROGRESS.md).
#
# Drives singularity, not docker: this host has no docker/podman/buildah.
# No image is built. baselines/acorn/Dockerfile's only job is `pip install
# tracking_core` + COPY adapter/configs -- both replaced here by bind
# mounts, because the pinned acorn image already ships polars/pyarrow
# (colliderml_reader.py needs them to read ColliderML parquet itself) and
# tracking_core/schema.py's actual dependency is stdlib-only (the
# lazily-imported package __init__ keeps `import tracking_core.schema`
# from also pulling in `colliderml`, which the image has no reason to
# have -- see tracking_core/__init__.py).
#
# GPU required -- this baseline has no CPU fallback.
#
# Model artifacts: the GNN checkpoint (gofyj4c0) and the "meanrms4" module
# map were trained for the full OpenDataDetector (not pixel + short-strip
# only). Their training graphs came from acorn's PyMMGGraphBuilder (pymmg).
# The default GRAPH_BUILDER=pymodulemap approximates that edge set with
# PyModuleMap (configs/module_map.yaml) and needs nothing extra.
# GRAPH_BUILDER=pymmg reproduces it exactly, but needs a pymmg install from
# scripts/build_pymmg.sh in PYMMG_DIR and /cvmfs (LCG_107_cuda) on the host;
# this script binds both and sets pymmg's runtime env.
#
# TRACK_BUILDER=fastwalkthrough swaps ConnectedComponents for acorn's
# FastWalkthrough (configs/track_building_fastwalkthrough.yaml).
# ACORN_EVAL_EVENTS=N adds acorn's own diagnostic plots on the first N events
# (configs/eval/), written to $OUT_DIR/acorn_eval/; the GNN ROC curve is
# capped at ACORN_ROC_EVENTS (memory-heavy).
#
# Every path below is overridable: `VAR=... bash run_acorn_example.sh`.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"

: "${SIF:=$REPO_ROOT/local_models/acorn.sif}"
: "${MODELS_ROOT:=$CERN_PROJECT/gnn_colliderml/full_odd_meanrms4}"
: "${CHECKPOINT:=gnn/artifacts/best-gofyj4c0-val_loss=0.004190-epoch=22.ckpt}"
: "${MODULE_MAP:=module_maps/colliderml_full_meanrms4_80000evts.triplets.root}"
: "${DATA_DIR:=$CERN_PROJECT/data/ColliderML-Release-1/data}"
: "${CONFIG_ID:=ttbar_pu200}"
: "${MAX_EVENTS:=10}"
: "${OUT_DIR:=$REPO_ROOT/outputs/acorn-gofyj4c0}"
: "${GNN_MODE:=full}"
: "${COMPARE_GNN:=0}"
: "${GRAPH_BUILDER:=pymodulemap}"
: "${TRACK_BUILDER:=cc}"
: "${ACORN_EVAL_EVENTS:=0}"
: "${ACORN_ROC_EVENTS:=200}"
: "${PYMMG_DIR:=$REPO_ROOT/local_models/pymmg}"
: "${LCG_VIEW:=/cvmfs/sft.cern.ch/lcg/views/LCG_107_cuda/x86_64-el9-gcc11-opt}"
: "${LCG_TBB_LIB:=/cvmfs/sft.cern.ch/lcg/releases/tbb/2021.10.0-2a247/x86_64-el9-gcc11-opt/lib64}"

PYMMG_ARGS=()
if [[ "$GRAPH_BUILDER" == "pymmg" ]]; then
  for path in "$PYMMG_DIR/pymmg" "$LCG_VIEW/bin/root" "$LCG_TBB_LIB/libtbb.so.12"; do
    if [[ ! -e "$path" ]]; then
      echo "error: GRAPH_BUILDER=pymmg needs $path (build pymmg with scripts/build_pymmg.sh; /cvmfs must be mounted)" >&2
      exit 1
    fi
  done
  # ROOT (reading the module map's TTrees) needs its env; only TBB goes on
  # LD_LIBRARY_PATH, since the view's lib64 also holds a libcudart that
  # would shadow torch's.
  PYMMG_ARGS=(
    -B /cvmfs:/cvmfs:ro
    -B "$PYMMG_DIR:/opt/pymmg:ro"
    --env "LD_LIBRARY_PATH=$LCG_TBB_LIB:/.singularity.d/libs"
    --env "ROOTSYS=$(dirname "$(dirname "$(readlink "$LCG_VIEW/bin/root")")")"
    --env "ROOT_INCLUDE_PATH=$LCG_VIEW/include"
    --env CLING_STANDARD_PCH=none
  )
fi

# The image is pinned once, in the Dockerfile -- read it from there rather
# than duplicating the digest here.
DOCKERFILE="$REPO_ROOT/baselines/acorn/Dockerfile"
ACORN_IMAGE="$(grep -m1 '^FROM ' "$DOCKERFILE" | awk '{print $2}')"
if [[ -z "$ACORN_IMAGE" ]]; then
  echo "error: could not read the pinned image from $DOCKERFILE's FROM line" >&2
  exit 1
fi

mkdir -p "$(dirname "$SIF")" "$OUT_DIR"

if [[ ! -f "$SIF" || "${REPULL:-0}" == "1" ]]; then
  echo "==> pulling $ACORN_IMAGE -> $SIF"
  singularity pull --force "$SIF" "docker://$ACORN_IMAGE"
else
  echo "==> reusing $SIF (set REPULL=1 to re-pull)"
fi

run_acorn() {
  local mode="$1" output="$2"
  mkdir -p "$output"
  echo "==> running acorn (mode=$mode, graph builder=$GRAPH_BUILDER, track builder=$TRACK_BUILDER, config=$CONFIG_ID, max-events=$MAX_EVENTS)"
  # Preserve the image's editable Acorn installation under /workspace.
  singularity exec --nv --cleanenv --pwd /tmp \
    -B "$REPO_ROOT/baselines/acorn:/mnt/baseline" \
    -B "$REPO_ROOT/packages/tracking_core/src:/mnt/tracking_core" \
    -B "$MODELS_ROOT:/models:ro" \
    -B "$DATA_DIR:/data:ro" \
    -B "$output:/outputs" \
    "${PYMMG_ARGS[@]}" \
    --env PYTHONPATH=/mnt/baseline:/mnt/tracking_core:/opt/pymmg \
    --env PYTHONUNBUFFERED=1 \
    --env PYTHONUTF8=1 \
    --env CUPY_CACHE_DIR=/tmp/cupy_cache \
    "$SIF" \
    python -m adapter.run \
      --config-id "$CONFIG_ID" \
      --object-level tracker_hits \
      --split test \
      --max-events "$MAX_EVENTS" \
      --models-dir /models \
      --checkpoint-name "$CHECKPOINT" \
      --gnn-mode "$mode" \
      --graph-builder "$GRAPH_BUILDER" \
      --track-builder "$TRACK_BUILDER" \
      --acorn-eval-events "$ACORN_EVAL_EVENTS" \
      --acorn-roc-events "$ACORN_ROC_EVENTS" \
      --module-map-name "$MODULE_MAP" \
      --data-dir /data \
      --out /outputs
}

if [[ "$COMPARE_GNN" == "1" ]]; then
  run_acorn full "$OUT_DIR/full"
  run_acorn truth "$OUT_DIR/truth"
else
  run_acorn "$GNN_MODE" "$OUT_DIR"
fi

echo "==> host-side scoring + report"
( cd "$REPO_ROOT" && uv sync --package tracking_core --extra eval )

# addColliderML's ParquetReader wants the leaf directory that directly
# contains the *.parquet shards -- not just the object directory. Where
# that leaf sits depends on how the data was provisioned: a plain export
# (e.g. $CERN_PROJECT/data/ColliderML-Release-1/data, this
# script's default -- also what the model was trained on) has the shards
# directly under "<config>_<kind>/"; a `huggingface-cli download` cache
# nests them one level deeper, under "<config>_<kind>/data/<config>_<kind>/".
_leaf_parquet_dir() {
  local base="$1"
  if compgen -G "$base"/*.parquet >/dev/null; then
    echo "$base"
  else
    echo "$base/data/$(basename "$base")"
  fi
}

HITS_DIR="$(_leaf_parquet_dir "$DATA_DIR/${CONFIG_ID}_tracker_hits")"
PARTICLES_DIR="$(_leaf_parquet_dir "$DATA_DIR/${CONFIG_ID}_particles")"
TRACKS_DIR="$(_leaf_parquet_dir "$DATA_DIR/${CONFIG_ID}_tracks")"

evaluate() {
  local output="$1"
  ( cd "$REPO_ROOT" && uv run --no-sync python packages/tracking_core/scripts/run_eval.py \
    --predictions-dir "$output" \
    --hits-dir "$HITS_DIR" \
    --particles-dir "$PARTICLES_DIR" \
    --tracks-dir "$TRACKS_DIR" \
    --geoid-map config/geoid_map.csv.zst \
    --odd-json config/odd.json.zst \
    --material-map config/material_map.json.zst \
    --num-events "$MAX_EVENTS" \
    --output "$output/histograms.pkl" )
}

if [[ "$COMPARE_GNN" == "1" ]]; then
  evaluate "$OUT_DIR/full"
  evaluate "$OUT_DIR/truth"
  ( cd "$REPO_ROOT" && uv run --no-sync python packages/tracking_core/scripts/make_report.py \
    --input "$OUT_DIR/full/histograms.pkl" "Acorn full GNN" \
    --input "$OUT_DIR/truth/histograms.pkl" "Acorn truth GNN" \
    --output-pdf "$OUT_DIR/report.pdf" )
else
  evaluate "$OUT_DIR"
  ( cd "$REPO_ROOT" && uv run --no-sync python packages/tracking_core/scripts/make_report.py \
    --input "$OUT_DIR/histograms.pkl" \
    --output-pdf "$OUT_DIR/report.pdf" )
fi

echo "==> done: $OUT_DIR (report.pdf plus predictions and histograms for each run)"
