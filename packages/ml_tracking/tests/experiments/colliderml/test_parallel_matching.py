"""Parallel per-layer matching returns exactly the upstream Matcher's permutations."""

import pytest
import torch
from hepattn.models.matcher import SOLVERS
from ml_tracking.experiments.colliderml.parallel_matching import solve_layers
from ml_tracking.experiments.colliderml.reference_matcher import EmptySafeMatcher


@pytest.mark.parametrize('solver', sorted(SOLVERS))
@pytest.mark.parametrize('workers', [1, 3])
@pytest.mark.parametrize('valid_targets', [0, 5, 12])
def test_parallel_layers_match_upstream(solver, workers, valid_targets):
    generator = torch.Generator().manual_seed(valid_targets)
    queries = 12
    costs = [torch.rand(1, queries, queries, generator=generator) for _ in range(4)]
    valid = torch.zeros(1, queries, dtype=torch.bool)
    valid[0, :valid_targets] = True
    matcher = EmptySafeMatcher(default_solver=solver, adaptive_solver=False)
    expected = [matcher(cost, valid) for cost in costs]
    actual = solve_layers(costs, valid, solver, workers)
    for a, e in zip(actual, expected, strict=True):
        assert torch.equal(a.long(), e.long())
