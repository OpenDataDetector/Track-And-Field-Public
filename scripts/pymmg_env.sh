# Source this file (bash) before running mltr-build-graphs with a PyMMG built by scripts/build_pymmg.sh.
# PyMMG reads the module map with ROOT, whose interpreter needs the full environment of the LCG view it was built
# against; this keeps the repository's Python environment and torch's own CUDA runtime in front of the view's.
#
#   source scripts/pymmg_env.sh && mltr-build-graphs --events 10237 --out graphs
LCG_VIEW="${LCG_VIEW:-/cvmfs/sft.cern.ch/lcg/views/LCG_107_cuda/x86_64-el9-gcc11-opt}"
_pymmg_repo="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
_pymmg_flags="$-"
set +eu
# shellcheck disable=SC1091
source "$LCG_VIEW/setup.sh" > /dev/null 2>&1  # quiet: R and gnuplot of the view print library errors on some hosts
[[ "$_pymmg_flags" == *e* ]] && set -e
[[ "$_pymmg_flags" == *u* ]] && set -u
unset PYTHONHOME PYTHONPATH
# PyMMG is compiled with the host gcc (scripts/build_pymmg.sh), so the host libstdc++ comes before the view's gcc 11.
LD_LIBRARY_PATH="$(echo "$LD_LIBRARY_PATH" | tr ":" "\n" | grep -v "/lcg/releases/gcc/" | paste -sd: -)"
export LD_LIBRARY_PATH
# shellcheck disable=SC1091
source "${PYMMG_VENV:-$_pymmg_repo/.venv}/bin/activate"
unset _pymmg_repo _pymmg_flags
