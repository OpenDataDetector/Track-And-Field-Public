#!/usr/bin/env bash
# Run Python with this checkout's packages on PYTHONPATH. The training recipe's subprocess calls go through this
# file (pilot/process.py). $PYTHON selects the interpreter (default: python).
REPO="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONPATH="$REPO/packages/ml_tracking/src:$REPO/packages/tracking_core/src${PYTHONPATH:+:$PYTHONPATH}"
exec "${PYTHON:-python}" "$@"
