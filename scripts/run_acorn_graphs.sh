#!/usr/bin/env bash
# Run the GNN baseline (InteractionGNN2 + connected components) on saved per-event module-map graphs inside Acorn's
# container with Shifter (NERSC), and write canonical predictions and the edge scores (event<id>/edge_scores.pt). The
# README at the repository root gives the same command with Apptainer and Docker.
# Usage: run_acorn_graphs.sh --manifest <graph manifest.json> --out <predictions dir> [--split validation]
#        [--events 128] [--score-cut 0.5] [--checkpoint <GNN checkpoint>]
# The manifest lists the graphs of Acorn's graph construction under splits.<split> (`path`, `event_id`).
# The released GNN (checkpoint.acorn.9n4w1opj.step2424000, the default) needs the Acorn revision of the tag
# `colliderml-paper-gnn` of github.com/OpenDataDetector/acorn (it derives hit_cosphi and hit_sinphi from phi; the
# container's Acorn does not): clone it and set ACORN_SRC to the checkout. The paper's tracks then come from
# baselines/acorn/adapter/rebuild_tracks.py (FastWalkthrough) on the saved edge scores.
set -euo pipefail
PILOT_REPO="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
: "${ACORN_SRC:?clone github.com/OpenDataDetector/acorn at tag colliderml-paper-gnn and set ACORN_SRC to it}"
: "${CHECKPOINT:=$(python "$PILOT_REPO/scripts/models.py" path checkpoint.acorn.9n4w1opj.step2424000 | cut -f2)}"
: "${GRAPH_ROOT:=${DATA_ROOT:-.}/graph_construction}"
CACHE=${RUN_ROOT:-work}/cache/cupy
IMAGE=gitlab-registry.cern.ch/gnn4itkteam/acorn@sha256:981c211254226b5ce6ff9bc7f49d08484a54ac86a975597671a688c6187962ee
# NERSC exposes CFS and scratch at the same absolute paths inside Shifter; do not add /mnt mount points.
exec shifter --image="docker:$IMAGE" \
    /usr/bin/env PYTHONPATH="$ACORN_SRC:$PILOT_REPO/baselines/acorn:$PILOT_REPO/packages/tracking_core/src" \
    PYTHONUTF8=1 PYTHONUNBUFFERED=1 CUPY_CACHE_DIR="$CACHE" \
    /opt/conda/bin/python "$PILOT_REPO/baselines/acorn/adapter/infer_graphs.py" \
    --graph-root "$GRAPH_ROOT" --checkpoint "$CHECKPOINT" "$@"
