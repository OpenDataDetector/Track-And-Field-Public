#!/usr/bin/env bash
#SBATCH -A <account>
#SBATCH -q debug
#SBATCH -C cpu
#SBATCH -t 00:30:00
#SBATCH -J calib-rescore
#SBATCH -o $SCRATCH/scratch/sprint_1204/calib_rescore/logs/job_%j.log
# Calibration re-score with the current evaluator: one worker per node, 8 tasks x 32 threads, no new task after
# 21 minutes (a task takes about 4 to 8 minutes).
set -uo pipefail
umask 007
cd /tmp
D=$SCRATCH/scratch/sprint_1204/calib_rescore
PY=$RUN_ROOT/envs/eval485/bin/python
echo "job $SLURM_JOB_ID nodes $SLURM_JOB_NODELIST $(date)"
srun -N $SLURM_JOB_NUM_NODES --ntasks-per-node=1 -c 256 --cpu-bind=none \
  bash -c "$PY $D/scripts/worker.py ${TASKS:-$D/tasks.txt} 8 ${STOP:-1260} > $D/logs/node_${SLURM_JOB_ID}_\$(hostname).log 2>&1"
echo "end $(date)"
