"""Target-edge truth and the oracle purity x efficiency edge filter."""

import torch
from ml_tracking.experiments.colliderml.graph_attention import oracle_edges, target_edge_truth


def event(hits=300, particles=20, edges=6000, seed=0):
    generator = torch.Generator().manual_seed(seed)
    owner = torch.randint(-1, particles, (hits,), generator=generator)  # -1: not a selected particle
    order = torch.argsort(owner)
    selected = order[owner[order] >= 0]
    counts = torch.bincount(owner[selected], minlength=particles)
    indptr = torch.cat([torch.zeros(1, dtype=torch.long), counts.cumsum(0)])
    return owner, indptr, selected, torch.randint(0, hits, (2, edges), generator=generator)


def test_truth_matches_owner_loop():
    owner, indptr, indices, edges = event()
    truth = target_edge_truth(edges, indptr, indices, len(owner))
    expected = torch.tensor([bool(owner[a] >= 0 and owner[a] == owner[b]) for a, b in edges.T.tolist()])
    assert torch.equal(truth, expected) and truth.any() and not truth.all()


def test_oracle_rates_and_nesting():
    owner, indptr, indices, edges = event(edges=40000, hits=2000, particles=200)
    truth = target_edge_truth(edges, indptr, indices, len(owner))
    kept = {}
    for efficiency, other in ((1.0, 0.1), (0.95, 0.1), (0.95, 0.03)):
        e = oracle_edges(edges, truth, efficiency, other)
        t = target_edge_truth(e, indptr, indices, len(owner))
        assert abs(t.sum() / truth.sum() - efficiency) < 0.05
        assert abs((~t).sum() / (~truth).sum() - other) < 0.01
        kept[(efficiency, other)] = {tuple(x) for x in e.T.tolist()}
    assert kept[(0.95, 0.03)] <= kept[(0.95, 0.1)] <= kept[(1.0, 0.1)]
    assert torch.equal(oracle_edges(edges, truth, 1.0, 1.0), edges)
