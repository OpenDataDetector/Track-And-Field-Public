#!/usr/bin/env bash
# Run a shuffled graph-cohort benchmark in an existing Acorn image.
set -euo pipefail
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
: "${ACORN_BENCH_IMAGE:?Set ACORN_BENCH_IMAGE to an existing SIF or extracted image}"
: "${ACORN_BENCH_WORK:?Set ACORN_BENCH_WORK to a writable local runtime/cache directory}"
UV_BIN="$(command -v uv)"
mkdir -p "$ACORN_BENCH_WORK"
ACORN_BENCH_WORK="$(cd "$ACORN_BENCH_WORK" && pwd)"
mkdir -p "$ACORN_BENCH_WORK"/{tmp,xdg,inductor,triton,uv,container-cache,container-tmp}
export SINGULARITY_TMPDIR="$ACORN_BENCH_WORK/container-tmp"
export SINGULARITY_CACHEDIR="$ACORN_BENCH_WORK/container-cache"
mounts=(-B "$REPO_ROOT:/repo:ro" -B "$ACORN_BENCH_WORK:/bench" -B "$UV_BIN:/opt/benchmark-uv:ro")
if [[ -d /eos ]]; then mounts+=(-B /eos:/eos:ro); fi
if [[ -n "${ACORN_BENCH_DEPS:-}" ]]; then mounts+=(-B "$ACORN_BENCH_DEPS:/opt/benchmark-deps:ro"); fi
exec singularity exec --nv --cleanenv --pwd /bench "${mounts[@]}" \
  --env PYTHONPATH=/opt/benchmark-deps:/repo/baselines/acorn:/repo/packages/tracking_core/src \
  --env PYTHONUNBUFFERED=1 --env PYTHONUTF8=1 --env OMP_NUM_THREADS=4 \
  --env "CUDA_VISIBLE_DEVICES=${ACORN_BENCH_DEVICE:-0}" \
  --env "ACORN_BENCH_IMAGE=$ACORN_BENCH_IMAGE" \
  --env XDG_CACHE_HOME=/bench/xdg --env TORCHINDUCTOR_CACHE_DIR=/bench/inductor \
  --env TORCHINDUCTOR_COMPILE_THREADS=2 \
  --env TRITON_CACHE_DIR=/bench/triton --env UV_CACHE_DIR=/bench/uv --env TMPDIR=/bench/tmp \
  "$ACORN_BENCH_IMAGE" /opt/benchmark-uv run --no-project --python /opt/conda/bin/python \
  python -m adapter.benchmark_gnn "$@"
