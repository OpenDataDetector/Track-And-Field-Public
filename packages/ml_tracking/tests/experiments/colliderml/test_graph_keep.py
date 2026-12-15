"""Deterministic, symmetric, nested edge dropping for the graph-efficiency study."""

import torch
from ml_tracking.experiments.colliderml.graph_attention import keep_edges


def edges(n=4000, nodes=900, seed=0):
    generator = torch.Generator().manual_seed(seed)
    return torch.randint(0, nodes, (2, n), generator=generator)


def pairs(e):
    return {(min(a, b), max(a, b)) for a, b in e.T.tolist()}


def test_fraction_symmetry_nesting_determinism():
    e = edges()
    both = torch.cat([e, e.flip(0)], dim=1)
    kept = {}
    for fraction in (0.1, 0.3, 0.5, 0.9):
        k = keep_edges(both, fraction)
        assert abs(k.shape[1] / both.shape[1] - fraction) < 0.04
        assert pairs(keep_edges(e, fraction)) == pairs(keep_edges(e.flip(0), fraction))  # direction-independent
        kept[fraction] = pairs(k)
        assert torch.equal(k, keep_edges(both, fraction))  # deterministic
    assert kept[0.1] <= kept[0.3] <= kept[0.5] <= kept[0.9]
    assert torch.equal(keep_edges(e, 1.0), e)
