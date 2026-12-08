#!/usr/bin/env bash
#SBATCH -A <account>
#SBATCH -q debug
#SBATCH -C cpu
#SBATCH -t 00:30:00
#SBATCH -J calib-gnn
#SBATCH -o $SCRATCH/scratch/sprint_1204/calib_rescore/logs/gnn_job_%j.out
# GNN scan track building: one gnn_node.sh per node. Env: TASKS, PROCS (per node), STOP (seconds before stop).
D=$SCRATCH/scratch/sprint_1204/calib_rescore
srun --ntasks-per-node=1 -c 256 bash $D/scripts/gnn_node.sh "${TASKS:-$D/gnn_tasks.txt}" "${PROCS:-96}" "${STOP:-1500}"
