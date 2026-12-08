#!/usr/bin/env bash
# One node: P worker processes of gnn_build.py in the Acorn image. Usage: gnn_node.sh <tasks> <procs> <stop seconds>
set -uo pipefail
umask 007
TASKS=$1; P=$2; STOP=$3
D=$SCRATCH/scratch/sprint_1204/calib_rescore
REPO=$RUN_ROOT/worktrees/sprint-1203-pr
A7=$SCRATCH/training-benchmark-a100/acorn
IMAGE=gitlab-registry.cern.ch/gnn4itkteam/acorn@sha256:981c211254226b5ce6ff9bc7f49d08484a54ac86a975597671a688c6187962ee
DEADLINE=$(( $(date +%s) + STOP ))
cd /tmp
for i in $(seq 1 "$P"); do
  # each worker starts at a different offset of the list so that workers spread over points
  shifter --image="docker:$IMAGE" /usr/bin/env -u PYTHONPATH PYTHONNOUSERSITE=1 \
    PYTHONPATH="$A7:$REPO/baselines/acorn:$REPO/packages/tracking_core/src" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
    NUMBA_CACHE_DIR=$SCRATCH/gnn-pu200-paper/cache/numba \
    /opt/conda/bin/python $D/scripts/gnn_build.py "$TASKS" "$DEADLINE" >> $D/logs/gnn_$(hostname)_$i.log 2>&1 &
done
wait
echo "node $(hostname) done $(date)"
