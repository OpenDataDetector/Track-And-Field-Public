#!/usr/bin/env bash
# Build the pipeline (architecture) figures of the paper.
#
#   bash paper/figscripts/architecture/build.sh [OUT_DIR] [FIGURE ...]
#
# OUT_DIR defaults to .artifacts/paper/architecture under the repository root. FIGURE is any of
# pipelines_baselines, pipelines_variants, pipelines_losses, pipelines_emulations (default: all four). Each figure gives
# OUT_DIR/<figure>.pdf and a 200 dpi preview OUT_DIR/<figure>.png.
#
# Needs python3, tectonic (on PATH, or set TECTONIC) and ghostscript (gs) for the previews.
# SOURCE_DATE_EPOCH is fixed so that two builds of the same source give the same PDF bytes.
set -euo pipefail
HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd -- "$HERE/../../.." && pwd)"
OUT="${1:-$REPO/.artifacts/paper/architecture}"
shift || true
FIGURES=("$@")
[ ${#FIGURES[@]} -gt 0 ] || FIGURES=(pipelines_baselines pipelines_variants pipelines_losses pipelines_emulations)
TECTONIC="${TECTONIC:-tectonic}"
export SOURCE_DATE_EPOCH="${SOURCE_DATE_EPOCH:-1763596800}"
# tectonic downloads its TeX bundle on the first run; keep that cache off a small home quota if SCRATCH exists.
if [ -z "${TECTONIC_CACHE_DIR:-}" ] && [ -n "${SCRATCH:-}" ]; then
  export TECTONIC_CACHE_DIR="$SCRATCH/tectonic_cache"
fi

mkdir -p "$OUT"
OUT="$(cd -- "$OUT" && pwd)"
BUILD="$OUT/.build"
rm -rf "$BUILD"
mkdir -p "$BUILD"
cp "$HERE"/pipeline_style.tex "$HERE"/pipelines_*.tex "$BUILD"/
python3 "$HERE/../utils/model_names.py" > "$BUILD/model_names.tex"
python3 "$HERE/make_icons.py" "$BUILD/pipeline_icons.tex"
for fig in "${FIGURES[@]}"; do
  (cd "$BUILD" && "$TECTONIC" -X compile "$fig.tex" 2>&1 | grep -v -E "^note:|^$|accessing absolute path" || true)
  cp "$BUILD/$fig.pdf" "$OUT/$fig.pdf"
  if command -v gs >/dev/null; then
    gs -q -dSAFER -dBATCH -dNOPAUSE -sDEVICE=png16m -r200 -sOutputFile="$OUT/$fig.png" "$OUT/$fig.pdf"
  fi
  echo "wrote $OUT/$fig.pdf"
done
