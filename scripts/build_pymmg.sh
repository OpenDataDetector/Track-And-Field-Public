#!/usr/bin/env bash
# Build and install PyMMG, the module-map graph builder that mltr-build-graphs calls, at the versions of the paper:
# OpenDataDetector/pymodulemapgraph tag colliderml-paper (9ae3a7a) on OpenDataDetector/ModuleMapGraph tag
# colliderml-paper (20ef7e1, which applies the four native triplet cuts of the released new-cut module map).
#
# Needs CUDA 12 (nvcc), a C++20 host compiler that nvcc accepts, and ROOT 6, Boost, TBB, CMake and Ninja. By default
# ROOT, Boost, TBB, CMake and Ninja come from the LCG_107_cuda view on /cvmfs, as in PyMMG's own CI; nvcc and the host
# compiler come from the machine (LCG's gcc 11 is built for EL9 and its headers do not compile against every glibc).
# The wheel is installed into the Python of this repository's environment (.venv); run mltr-build-graphs with
# LD_LIBRARY_PATH="$LCG_VIEW/lib:$LCG_VIEW/lib64:$LD_LIBRARY_PATH" (ROOT and TBB; the libcudart.so.12 in lib64 does not
# shadow the libcudart.so.13 of the locked torch).
#
#   CUDACXX=/path/to/cuda-12/bin/nvcc CXX=g++-13 CC=gcc-13 bash scripts/build_pymmg.sh [work dir]
set -euo pipefail
REPO="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
WORK="$(mkdir -p "${1:-$REPO/.pymmg-build}" && cd "${1:-$REPO/.pymmg-build}" && pwd)"
PY="${PYTHON:-$REPO/.venv/bin/python}"
LCG_VIEW="${LCG_VIEW:-/cvmfs/sft.cern.ch/lcg/views/LCG_107_cuda/x86_64-el9-gcc11-opt}"
CUDACXX="${CUDACXX:-$(command -v nvcc)}"
HOST_CXX="$(command -v "${CXX:-g++}")"  # kept apart: the view's setup.sh sets CC and CXX to its gcc 11
HOST_CC="$(command -v "${CC:-gcc}")"
ARCHITECTURES="${CUDA_ARCHITECTURES:-80;90}"
PYMMG_REF=9ae3a7a3d2c8db6c22fcc02bd331b92433a4cc34
MMG_REF=20ef7e1d6af1d1a29cfe74452852b8b4dd2863e8

for path in "$PY" "$LCG_VIEW/setup.sh" "$CUDACXX"; do
  [[ -e "$path" ]] || { echo "error: $path not found (see the header of this script)" >&2; exit 1; }
done
fetch() {  # repository, commit, directory
  [[ -d "$3/.git" ]] || git clone -q "$1" "$3"
  git -C "$3" fetch -q origin "$2" 2>/dev/null || true
  git -C "$3" checkout -q "$2"
}
fetch https://github.com/OpenDataDetector/pymodulemapgraph.git "$PYMMG_REF" "$WORK/pymodulemapgraph"
fetch https://github.com/OpenDataDetector/ModuleMapGraph.git "$MMG_REF" "$WORK/ModuleMapGraph"
uv pip install --python "$PY" --target "$WORK/deps" "scikit-build-core>=0.10,<1" "setuptools-scm>=8" pathspec \
  packaging pip

set +eu
# shellcheck disable=SC1091
source "$LCG_VIEW/setup.sh"
set -eu
unset PYTHONHOME
LD_LIBRARY_PATH="$(echo "${LD_LIBRARY_PATH:-}" | tr ":" "\n" | grep -v "/lcg/releases/gcc/" | paste -sd: -)"
export LD_LIBRARY_PATH PYTHONPATH="$WORK/deps" PATH="$WORK/deps/bin:$PATH" CC="$HOST_CC" CXX="$HOST_CXX" CUDACXX
export CMAKE_PREFIX_PATH="$LCG_VIEW:${CMAKE_PREFIX_PATH:-}" LIBRARY_PATH="$LCG_VIEW/lib64:$LCG_VIEW/lib"
export CPM_SOURCE_CACHE="$WORK/cpm" SETUPTOOLS_SCM_PRETEND_VERSION=1.4.2
"$CUDACXX" --version | tail -1
"$CXX" --version | head -1
rm -rf "$WORK/dist"
(cd "$WORK/pymodulemapgraph" && "$PY" -m pip wheel . --no-build-isolation --no-deps -w "$WORK/dist" \
  -Ccmake.define.MMG_SOURCE_DIR="$WORK/ModuleMapGraph" \
  -Ccmake.define.CMAKE_CUDA_ARCHITECTURES="$ARCHITECTURES" \
  -Ccmake.define.CMAKE_CUDA_HOST_COMPILER="$CXX" \
  -Ccmake.define.Python3_EXECUTABLE="$PY" \
  -Ccmake.define.PYMMG_INSTALL_RPATH="\$ORIGIN:$LCG_VIEW/lib64:$LCG_VIEW/lib" \
  -Ccmake.define.PYMMG_PUBLIC_LINKS=tbb \
  -Ccmake.define.CMAKE_SHARED_LINKER_FLAGS=-Wl,--as-needed)  # drops Boost.Regex and its ICU: only std::regex is used
uv pip install --python "$PY" --no-deps --reinstall "$WORK"/dist/pymodulemapgraph-*.whl
echo "installed PyMMG into $PY; run with LD_LIBRARY_PATH=$LCG_VIEW/lib:$LCG_VIEW/lib64:\$LD_LIBRARY_PATH"
