#!/usr/bin/env bash
# Build pymmg (acorn's PyMMGGraphBuilder backend, CUDA ModuleMapGraph) inside
# the acorn image and install it into $PYMMG_DIR, for
# `GRAPH_BUILDER=pymmg PYMMG_DIR=... bash run_acorn_example.sh`.
#
# The image has no ROOT/Boost, so they come from the LCG_107_cuda view on
# /cvmfs, as in pymmg's own CI; running pymmg needs /cvmfs too. nvcc is LCG's
# 12.5: the image's 12.1 can't compile pymmg's std::source_location.
#
# MMG defaults to master@d8a9b465 (GPU scan fixes, merged after the 1.4.2 tag
# pymmg pins); the full_odd_meanrms4 training graphs were built from the same
# code.
#
# Every setting below is overridable: `VAR=... bash build_pymmg.sh`.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"

: "${SIF:=$REPO_ROOT/local_models/acorn.sif}"
: "${PYMMG_DIR:=$REPO_ROOT/local_models/pymmg}"
: "${PYMMG_REF:=e99baad6f9d7ec4789a1715cbd1397206697a35d}"
: "${MMG_VERSION:=d8a9b4658b5867155e9c7de03de85bf2788164bf}"
: "${MMG_SHA256:=3755054c9b61f24f7cae77af3aaee126f8e6965517a175652ab77b7b6951e552}"
: "${CUDA_ARCH:=90}"
: "${LCG_VIEW:=/cvmfs/sft.cern.ch/lcg/views/LCG_107_cuda/x86_64-el9-gcc11-opt}"
: "${LCG_NVCC:=/cvmfs/projects.cern.ch/lcg/releases/cuda/12.5/x86_64-linux/bin/nvcc}"
: "${LCG_GCC_LIB:=/cvmfs/sft.cern.ch/lcg/releases/gcc/11.3.0-de683/x86_64-el9/lib64}"

for path in "$SIF" "$LCG_VIEW" "$LCG_NVCC" "$LCG_GCC_LIB"; do
  if [[ ! -e "$path" ]]; then
    echo "error: $path not found (the acorn sif, or /cvmfs with LCG_107_cuda)" >&2
    exit 1
  fi
done

WORK_DIR="$(mktemp -d "${TMPDIR:-/tmp}/pymmg-build-XXXXXX")"
trap 'rm -rf "$WORK_DIR"' EXIT
git clone -q https://gitlab.cern.ch/gnn4itkteam/pymodulemapgraph.git "$WORK_DIR/src"
git -C "$WORK_DIR/src" checkout -q "$PYMMG_REF"
rm -rf "$PYMMG_DIR"
mkdir -p "$PYMMG_DIR"

echo "==> building pymmg $PYMMG_REF (MMG $MMG_VERSION) in $SIF"
singularity exec --nv --cleanenv -B /cvmfs:/cvmfs:ro -B "$WORK_DIR:/work" -B "$PYMMG_DIR:/pymmg" \
  --pwd /work/src "$SIF" bash -s <<EOF
set -euo pipefail
PY=/opt/conda/bin/python
\$PY -m pip install -q --target /work/deps "scikit-build-core>=1,<1.1" "setuptools-scm>=8" pathspec packaging "cmake>=3.25,<4" ninja
export PYTHONPATH=/work/deps PATH=/work/deps/bin:\$PATH
export CMAKE_PREFIX_PATH=$LCG_VIEW LIBRARY_PATH=$LCG_VIEW/lib64 CUDACXX=$LCG_NVCC CPM_SOURCE_CACHE=/work/cpm
# setuptools-scm runs git on a checkout owned by the host uid; don't touch ~/.gitconfig.
export GIT_CONFIG_COUNT=1 GIT_CONFIG_KEY_0=safe.directory GIT_CONFIG_VALUE_0=/work/src
\$PY -m pip wheel . --no-build-isolation --no-deps -w /work/dist \
  -Ccmake.define.MMG_VERSION=$MMG_VERSION \
  -Ccmake.define.MMG_TARGZ_SHA256SUM=$MMG_SHA256 \
  -Ccmake.define.CMAKE_CUDA_ARCHITECTURES=$CUDA_ARCH \
  -Ccmake.define.PYMMG_INSTALL_RPATH="\\\$ORIGIN:$LCG_GCC_LIB:$LCG_VIEW/lib64:$LCG_VIEW/lib" \
  -Ccmake.define.PYMMG_PUBLIC_LINKS=tbb
\$PY -m pip install -q --no-deps --target /pymmg /work/dist/*.whl
EOF
echo "==> installed into $PYMMG_DIR"
