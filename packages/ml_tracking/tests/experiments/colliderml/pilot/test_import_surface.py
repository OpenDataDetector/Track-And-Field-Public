"""The torch-free entry points must import without torch: the evaluation environment runs prediction_run."""

import subprocess
import sys

import pytest

PACKAGE = "ml_tracking.experiments.colliderml.pilot"


@pytest.mark.parametrize("module", [f"{PACKAGE}.score.prediction_run", f"{PACKAGE}.execution"])
def test_module_imports_without_torch(module):
    code = f"import sys; sys.modules['torch'] = None; import {module}; print('imported')"
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "imported"
