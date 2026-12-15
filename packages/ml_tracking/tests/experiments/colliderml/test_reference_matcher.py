"""Validate empty events and full query permutations with the optional author solver."""

import os
import subprocess
import sys

import numpy as np
import pytest
import torch
from scipy.optimize import linear_sum_assignment

# Some prebuilt lap1015 wheels use instructions that CI runners lack; importing them kills the
# interpreter (SIGILL), which importorskip cannot catch. Probe in a subprocess first.
if subprocess.run([sys.executable, "-c", "import lap1015"], capture_output=True).returncode != 0:
    pytest.skip("lap1015 is missing or does not load on this CPU", allow_module_level=True)
pytest.importorskip("lap1015")
from ml_tracking.experiments.colliderml.reference_matcher import EmptySafeMatcher, register_double_solver


@pytest.mark.parametrize("solver", ["lap1015_late", "lap1015_late64"])
def test_native_matcher_mixed_empty_batch(solver):
    if solver.endswith("64"):
        if not os.environ.get("PILOT_LAP64_ROOT"):
            pytest.skip("PILOT_LAP64_ROOT (double-precision lap1015 build) not set")
        register_double_solver()
    costs = np.random.default_rng(42).random((2, 8, 8), dtype=np.float32)
    valid = torch.zeros((2, 8), dtype=torch.bool)
    valid[1, :3] = True
    matcher = EmptySafeMatcher(default_solver=solver, adaptive_solver=False)
    indices = matcher(torch.from_numpy(costs), valid)
    assert indices.shape == (2, 8)
    assert torch.equal(indices[0], torch.arange(8))
    for assignment in indices:
        assert torch.equal(assignment.sort().values, torch.arange(8))
    cost = costs[1, :, :3].T
    row, column = linear_sum_assignment(cost)
    obtained = cost[np.arange(3), indices[1, :3].numpy()].sum()
    assert obtained == pytest.approx(cost[row, column].sum(), rel=1e-6, abs=1e-6)


@pytest.mark.parametrize("solver", ["lap1015_late", "lap1015_late64"])
def test_native_matcher_all_empty(solver):
    if solver.endswith("64"):
        if not os.environ.get("PILOT_LAP64_ROOT"):
            pytest.skip("PILOT_LAP64_ROOT (double-precision lap1015 build) not set")
        register_double_solver()
    matcher = EmptySafeMatcher(default_solver=solver, adaptive_solver=False)
    result = matcher(torch.zeros((1, 4, 4)), torch.zeros((1, 4), dtype=torch.bool))
    assert torch.equal(result, torch.arange(4).unsqueeze(0))
