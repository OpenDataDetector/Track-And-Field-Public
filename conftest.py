"""Repository-wide pytest setup.

Shell wrappers under paper/ run "${PYTHON:-python}": point them at the interpreter running the tests. Test
directories whose packages are not installed (the `paper-test` group alone has no torch, hepattn or colliderml) are
skipped at collection instead of failing.
"""

import importlib.util
import os
import sys

os.environ.setdefault("PYTHON", sys.executable)
os.environ.setdefault("MPLBACKEND", "Agg")


def missing(*modules):
    return any(importlib.util.find_spec(module) is None for module in modules)


collect_ignore = []
if missing("torch", "hepattn", "lightning"):
    collect_ignore.append("packages/ml_tracking/tests")
if missing("colliderml", "pyarrow"):
    collect_ignore.append("packages/tracking_core/tests")
