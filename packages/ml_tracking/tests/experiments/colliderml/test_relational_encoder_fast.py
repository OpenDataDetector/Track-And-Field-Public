"""The factorised, edge-chunked relational encoder reproduces the computation of its first version."""

import copy
import math

import pytest
import torch
from ml_tracking.experiments.colliderml import relational_encoder
from ml_tracking.experiments.colliderml.graph_attention import GRAPH, HIT_COORDINATES, GraphEncoder
from ml_tracking.experiments.colliderml.relational_encoder import RelationalEncoder, aggregate_messages


def reference_update(module, x, edges, state):
    """EdgeUpdate.forward as first written."""
    h = module.node_norm(x[0])
    receiver, sender = edges
    return state + module.net(torch.cat((h[receiver], h[sender], module.edge_norm(state)), dim=-1))


def reference_messages(module, x, edge_index, edge_state, **kwargs):
    """RelationalMessages.forward as first written."""
    receiver, sender = edge_index
    attention = module.attention
    q, k, v = attention._prepare_qkv(x, None, None)
    q, k, v = (t[0].transpose(0, 1) for t in (q, k, v))
    scores = (q[receiver].float() * k[sender].float()).sum(-1) / math.sqrt(q.shape[-1])
    scores = scores + module.bias(edge_state).float()
    values = module.values(edge_state).reshape(-1, attention.num_heads, attention.head_dim)
    output = aggregate_messages(v[sender] + values, receiver, x.shape[1], scores)
    return attention.out_proj(output.reshape(1, x.shape[1], module.dim))


def encoders(persistent, geometry, checkpoint_layers):
    torch.manual_seed(5)
    base = GraphEncoder(num_layers=3, dim=16, norm='RMSNorm', attn_kwargs={'num_heads': 2})
    fast = RelationalEncoder(
        base,
        variant='edge',
        edge_dim=8,
        checkpoint_layers=checkpoint_layers,
        persistent_edge_state=persistent,
        relative_geometry=geometry,
    )
    with torch.no_grad():
        for parameter in fast.parameters():
            parameter.add_(0.1 * torch.randn_like(parameter))  # move geometry projections off zero
    reference = copy.deepcopy(fast)
    for update in reference.updates:
        update.forward = reference_update.__get__(update)
    for layer in reference.layers:
        layer.attn.fn.forward = reference_messages.__get__(layer.attn.fn)
    return fast, reference


def run(encoder, x, edges, coordinates):
    graph, hits = GRAPH.set(edges), HIT_COORDINATES.set(coordinates)
    try:
        return encoder(x)
    finally:
        HIT_COORDINATES.reset(hits)
        GRAPH.reset(graph)


@pytest.mark.parametrize('persistent', [False, True])
@pytest.mark.parametrize('geometry', [False, True])
@pytest.mark.parametrize('checkpoint_layers', [False, True])
def test_fast_encoder_matches_reference(monkeypatch, persistent, geometry, checkpoint_layers):
    monkeypatch.setattr(relational_encoder, 'EDGE_CHUNK', 7)  # several chunks, one ragged
    fast, reference = encoders(persistent, geometry, checkpoint_layers)
    fast.train(), reference.train()
    generator = torch.Generator().manual_seed(3)
    x = torch.randn(1, 12, 16, generator=generator)
    edges = torch.randint(0, 12, (2, 20), generator=generator)
    coordinates = torch.stack(
        [
            torch.rand(12, generator=generator) + 0.5,
            torch.rand(12, generator=generator) * 6,
            torch.randn(12, generator=generator),
        ],
        dim=-1,
    )[None]
    x_fast, x_reference = x.clone().requires_grad_(), x.clone().requires_grad_()
    out_fast, out_reference = run(fast, x_fast, edges, coordinates), run(reference, x_reference, edges, coordinates)
    torch.testing.assert_close(out_fast, out_reference, atol=1e-5, rtol=1e-5)
    out_fast.square().sum().backward()
    out_reference.square().sum().backward()
    torch.testing.assert_close(x_fast.grad, x_reference.grad, atol=1e-5, rtol=1e-4)
    for (name, p), q in zip(fast.named_parameters(), reference.parameters(), strict=True):
        assert (p.grad is None) == (q.grad is None), name
        if p.grad is not None:
            torch.testing.assert_close(p.grad, q.grad, atol=1e-5, rtol=1e-4, msg=name)


def test_state_dict_keys_unchanged():
    fast, reference = encoders(False, True, True)
    assert list(fast.state_dict()) == list(reference.state_dict())
