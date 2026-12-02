#!/usr/bin/env bash
# Run the pinned Acorn (GNN4ITk module map + InteractionGNN2 + connected components) on the saved per-event
# module-map graphs of a prepared pileup level, inside Acorn's own container, and write canonical predictions.
# Usage: run_acorn_graphs.sh --manifest <prepared level manifest.json> --out <predictions dir> [--split validation] [--events 128] [--score-cut 0.5]
set -euo pipefail
PILOT_REPO="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
RUN_ROOT=$RUN_ROOT
DATA_ROOT=$DATA_ROOT/full_odd_meanrms4
IMAGE=gitlab-registry.cern.ch/gnn4itkteam/acorn@sha256:981c211254226b5ce6ff9bc7f49d08484a54ac86a975597671a688c6187962ee
# NERSC exposes CFS at the same absolute paths inside Shifter; do not add /mnt mount points.
exec shifter --image="docker:$IMAGE" \
    /usr/bin/env PYTHONPATH="$PILOT_REPO/baselines/acorn:$PILOT_REPO/packages/tracking_core/src" \
    PYTHONUTF8=1 PYTHONUNBUFFERED=1 CUPY_CACHE_DIR="$RUN_ROOT/cache/cupy" \
    /opt/conda/bin/python "$PILOT_REPO/baselines/acorn/adapter/infer_graphs.py" \
    --graph-root "$DATA_ROOT/graph_construction" \
    --checkpoint "$DATA_ROOT/gnn/artifacts/best-gofyj4c0-val_loss=0.004190-epoch=22.ckpt" "$@"
