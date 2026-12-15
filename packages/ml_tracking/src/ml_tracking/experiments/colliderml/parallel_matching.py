"""Solve the per-layer Hungarian matchings of one event concurrently in a persistent process pool.

The pinned MaskFormer loss matches every decoder layer in turn on one CPU core; at PU200 (1408 queries,
~1000 targets, 9 layers) that is 2.5 s per step with lap1015 and 6.8 s with SciPy. The native solvers
hold the GIL, so layers are solved in spawned worker processes (no fork of the CUDA parent). Each solve
is exactly the upstream Matcher's (same solver, same default-index completion, empty events unmatched).

Guards (as in the training of the released trackers): costs must be finite (graph_attention.finite_costs replaces
non-finite ones and the trainer skips that update), and every solver result must be a permutation of the queries. A
native result that is not one is solved again with SciPy and counted (`report['solver_fallbacks']`) instead of
reaching the CUDA gather as an out-of-bounds index.
"""

import multiprocessing
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch

_POOL = None


def is_permutation(indices, queries):
    indices = np.asarray(indices)
    return indices.shape == (queries,) and bool(np.array_equal(np.sort(indices), np.arange(queries)))


def _solve(task):
    """(assignment, None) or, when the native result is no permutation, (SciPy assignment, failure detail)."""
    from hepattn.models.matcher import SOLVERS, match_individual

    solver, cost, queries = task
    if cost.shape[0] == 0:  # no valid targets: every query unmatched (reference_matcher.EmptySafeMatcher)
        return np.arange(queries), None
    if not np.isfinite(cost).all():
        raise ValueError('Non-finite matching costs reached the solver.')
    result = np.asarray(match_individual(SOLVERS[solver], cost, np.arange(queries)))
    if is_permutation(result, queries):
        return result, None
    detail = {
        'targets': int(cost.shape[0]),
        'queries': int(queries),
        'cost_min': float(cost.min()),
        'cost_max': float(cost.max()),
        'result_len': int(result.size),
        'out_of_range': int(((result < 0) | (result >= queries)).sum()),
        'duplicates': int(result.size - np.unique(result).size),
    }
    return np.asarray(match_individual(SOLVERS['scipy'], cost, np.arange(queries))), detail


def pool(workers):
    global _POOL
    if _POOL is None or _POOL._max_workers != workers:
        _POOL = ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context('spawn'))
    return _POOL


def solve_layers(costs, object_valid, solver, workers, report=None):
    """costs: list of [1, queries, targets] tensors; returns one [1, queries] index tensor per layer.

    `report`, when given, is a dict whose 'solver_fallbacks' count grows by the layers that the native solver
    returned no permutation for (solved again with SciPy); their details go to report['solver_failures']."""
    if object_valid.shape[0] != 1:
        raise ValueError('Parallel layer matching expects one event per step.')
    valid = int(object_valid[0].sum())
    tasks = [(solver, cost.detach().float()[0, :, :valid].T.cpu().numpy(), cost.shape[1]) for cost in costs]
    results = [_solve(task) for task in tasks] if workers <= 1 else list(pool(workers).map(_solve, tasks))
    for (result, _), (_, _, queries) in zip(results, tasks, strict=True):
        if not is_permutation(result, queries):
            raise ValueError('Assignment is not a permutation of the queries.')
    if report is not None:
        failures = [dict(detail, layer=index) for index, (_, detail) in enumerate(results) if detail]
        report['solver_fallbacks'] = report.get('solver_fallbacks', 0) + len(failures)
        if failures:
            report.setdefault('solver_failures', []).extend(failures)
    return [torch.from_numpy(np.asarray(result)).unsqueeze(0) for result, _ in results]
