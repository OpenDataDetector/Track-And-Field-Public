#!/usr/bin/env bash
# 1 A100 (2026-12-04): EdgeGeo + dynamic kNN 84k shared inference for the calibration scan, with the run's own code copy
# (code-5061ca0-w2048-ft-dynknn-cf, contiguous decoder masks as trained). Done file: W/infer/DK_ft84k/inference.json.
set -uo pipefail
[ "${SLURM_LOCALID:-0}" -eq 0 ] || exit 0
umask 007
cd /tmp
R=$RUN_ROOT
H=$R/reports/paper-sprint-2026-11-24/shared-calib
W=$SCRATCH/calib84k_shared
echo "gpu_work_dk on $(hostname) $(date)"
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True bash $R/reports/pu200-final-1000/scripts/env_code.sh \
  $R/runs/post-lock/code-5061ca0-w2048-ft-dynknn-cf python $H/scan_infer_shared.py DK_ft84k $R/runs/post-lock/runs/pl_eg_pu200_dynknn_ft63k84k 84000 edge \
  < /dev/null >> $W/logs/infer_DK_ft84k.log 2>&1
echo "exit $? $(date)"
exit 0
