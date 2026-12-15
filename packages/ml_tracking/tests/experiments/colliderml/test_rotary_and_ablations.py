"""Rotary relative-geometry encodings and the edge-encoder ablation switches."""

import math

import torch
from ml_tracking.experiments.colliderml.graph_attention import GRAPH, HIT_COORDINATES, GraphEncoder
from ml_tracking.experiments.colliderml.relational_encoder import RelationalEncoder
from ml_tracking.experiments.colliderml.rotary_window import RotaryWindowEncoder, rotary_angles, rotate


def coordinates(phi, eta):
    r = torch.ones_like(phi)
    return torch.stack([r, phi, torch.sinh(eta) * r], dim=-1)[None]


def test_rotation_preserves_norm_and_makes_scores_relative():
    generator = torch.Generator().manual_seed(0)
    q, k = torch.randn(1, 1, 1, 32, generator=generator), torch.randn(1, 1, 1, 32, generator=generator)

    def score(phi_q, eta_q, phi_k, eta_k):
        angles = rotary_angles(coordinates(torch.tensor([phi_q, phi_k]), torch.tensor([eta_q, eta_k])))
        cos, sin = angles.cos(), angles.sin()
        return (rotate(q, cos[:1], sin[:1]) * rotate(k, cos[1:], sin[1:])).sum()

    angles = rotary_angles(coordinates(torch.tensor([0.3]), torch.tensor([1.2])))
    torch.testing.assert_close(rotate(q, angles.cos(), angles.sin()).norm(), q.norm())
    reference = score(0.3, 1.2, 0.35, 1.25)
    torch.testing.assert_close(score(1.3, -0.4, 1.35, -0.35), reference, atol=2e-4, rtol=1e-4)  # shifted pair
    torch.testing.assert_close(score(0.3 + 2 * math.pi, 1.2, 0.35, 1.25), reference, atol=2e-3, rtol=1e-3)  # periodic


class RecordingEncoder(torch.nn.Module):
    attn_type, window_size, window_wrap, layers = 'flash', 4, True, []

    def forward(self, x, x_sort_value=None, kv_mask=None, rotary=None, **kwargs):
        self.rotary = rotary
        return x


def test_angles_follow_sorted_and_wrapped_token_order():
    phi = torch.tensor([0.5, -1.0, 2.0, 0.1, -2.5])
    encoder = RotaryWindowEncoder(RecordingEncoder())
    token = HIT_COORDINATES.set(coordinates(phi, torch.zeros(5)))
    try:
        encoder(torch.zeros(1, 5, 32), x_sort_value=phi[None])
    finally:
        HIT_COORDINATES.reset(token)
    ordered = phi.sort().values
    expected = torch.cat([ordered[-2:], ordered, ordered[:2]])
    torch.testing.assert_close(encoder.encoder.rotary[0][:, 0], expected.cos())  # frequency 1 phi pair


def run(encoder, x, edges, coords):
    graph, hits = GRAPH.set(edges), HIT_COORDINATES.set(coords)
    try:
        return encoder(x)
    finally:
        HIT_COORDINATES.reset(hits)
        GRAPH.reset(graph)


def test_ablation_switches_change_the_computation_and_train():
    generator = torch.Generator().manual_seed(4)
    x = torch.randn(1, 9, 16, generator=generator)
    edges = torch.randint(0, 9, (2, 14), generator=generator)
    coords = torch.stack(
        [
            torch.rand(9, generator=generator) + 0.5,
            torch.rand(9, generator=generator),
            torch.randn(9, generator=generator),
        ],
        dim=-1,
    )[None]
    outputs = {}
    for name, switches in {
        'full': {},
        'no_values': {'edge_values': False},
        'bias_only': {'edge_values': False, 'edge_mlp': False},
    }.items():
        torch.manual_seed(2)
        base = GraphEncoder(num_layers=2, dim=16, norm='RMSNorm', attn_kwargs={'num_heads': 2})
        encoder = RelationalEncoder(
            base,
            'edge',
            edge_dim=8,
            checkpoint_layers=False,
            persistent_edge_state=False,
            relative_geometry=True,
            **switches,
        )
        with torch.no_grad():
            for projection in encoder.geometry_projections:
                projection.weight.normal_()
        out = run(encoder, x, edges, coords)
        out.square().sum().backward()
        assert encoder.geometry_projections[0].weight.grad.abs().sum() > 0
        used_values = [layer.attn.fn.values.weight.grad for layer in encoder.layers]
        assert all(g is None for g in used_values) == (not encoder.edge_values)
        outputs[name] = out.detach()
    assert not torch.allclose(outputs['full'], outputs['no_values'])
    assert not torch.allclose(outputs['no_values'], outputs['bias_only'])
