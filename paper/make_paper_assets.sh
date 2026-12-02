#!/usr/bin/env bash
# Regenerate every paper figure, table and macro from paper/results into OUT (default .artifacts/paper).
# Uses $PYTHON (default: python) with the `paper` dependency group installed.
set -euo pipefail
cd "$(dirname "$0")/.."
exec "${PYTHON:-python}" paper/assets.py --out "${1:-.artifacts/paper}"
