"""tracking_core's package __init__ must not import .io eagerly.

A baseline's adapter (e.g. baselines/acorn/adapter/run.py) only needs
tracking_core.schema to write the predictions contract, and may run in an
environment (a baseline's Docker/Singularity image) with no reason to have
`colliderml` installed -- see __init__.py's module comment. Import in a
subprocess: an in-process check can't observe a clean sys.modules table,
since other tests in the same session may have already imported .io.
"""

from __future__ import annotations

import subprocess
import sys

_PROBE = """
import sys
from tracking_core.schema import write_predictions
assert "tracking_core.io" not in sys.modules, sys.modules.keys()

import tracking_core
for name in tracking_core.__all__:
    getattr(tracking_core, name)
print("ok")
"""


def test_schema_import_does_not_pull_in_io():
    result = subprocess.run(
        [sys.executable, "-c", _PROBE],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "ok"
