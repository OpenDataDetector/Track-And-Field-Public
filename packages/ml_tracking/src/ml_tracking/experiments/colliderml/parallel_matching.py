"""Solve the per-layer Hungarian matchings of one event concurrently in a persistent process pool.

The pinned MaskFormer loss matches every decoder layer in turn on one CPU core; at PU200 (1408 queries,
~1000 targets, 9 layers) that is 2.5 s per step with lap1015 and 6.8 s with SciPy. The native solvers
hold the GIL, so layers are solved in spawned worker processes (no fork of the CUDA parent). Each solve
is exactly the upstream Matcher's (same solver, same default-index completion, empty events unmatched).
"""
import multiprocessing
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch

_POOL = None


def _solve(task):
    from hepattn.models.matcher import SOLVERS, match_individual
    solver, cost, queries = task
    if cost.shape[0] == 0:  # no valid targets: every query unmatched (reference_matcher.EmptySafeMatcher)
        return np.arange(queries)
    return np.asarray(match_individual(SOLVERS[solver], cost, np.arange(queries)))


def pool(workers):
    global _POOL
    if _POOL is None or _POOL._max_workers != workers:
        _POOL = ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context('spawn'))
    return _POOL


def solve_layers(costs, object_valid, solver, workers):
    """costs: list of [1, queries, targets] tensors; returns one [1, queries] index tensor per layer."""
    if object_valid.shape[0] != 1:
        raise ValueError('Parallel layer matching expects one event per step.')
    valid = int(object_valid[0].sum())
    tasks = [(solver, cost.detach().float()[0, :, :valid].T.cpu().numpy(), cost.shape[1]) for cost in costs]
    results = [_solve(task) for task in tasks] if workers <= 1 else list(pool(workers).map(_solve, tasks))
    return [torch.from_numpy(np.asarray(result)).unsqueeze(0) for result in results]
