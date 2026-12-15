"""Fixed angular phi window: mask semantics, graph union, plan round trip, size refusal, reach."""

import math

import numpy as np
import pytest
import torch
from hepattn.models.encoder import Encoder
from ml_tracking.experiments.colliderml.angle_window import (
    AngleEncoder,
    angle_window_mask,
    field_statistics,
    graph_angle_mask,
)
from ml_tracking.experiments.colliderml.graph_attention import GRAPH, GraphEncoder, UnionAttention, khop_edges
from ml_tracking.experiments.colliderml.paper_model import ENCODER_MASK_KINDS, build_model, encoder_mask_arguments
from ml_tracking.experiments.colliderml.repair_model import configure_repair

KINDS = {
    'angle01': {'kind': 'angle', 'half_width': 0.1},
    'graphangle01': {'kind': 'graph_angle', 'hops': 1, 'half_width': 0.1},
}


def random_phi(n, seed):
    generator = torch.Generator().manual_seed(seed)
    return torch.rand(n, generator=generator) * 2 * math.pi - math.pi


def brute_force(phi, half_width):
    n = len(phi)
    mask = torch.zeros((n, n), dtype=torch.bool)
    for i in range(n):
        for j in range(n):
            d = abs(float(phi[i]) - float(phi[j]))
            mask[i, j] = min(d, 2 * math.pi - d) <= half_width or i == j
    return mask


@pytest.mark.parametrize('half_width', [0.05, 0.3, 1.0])
def test_mask_equals_brute_force_periodic_angle_test(half_width):
    phi = random_phi(60, seed=1)
    mask = angle_window_mask(phi, half_width, chunk=7)  # small chunk exercises the row loop
    assert torch.equal(mask, brute_force(phi, half_width))
    assert torch.equal(mask, mask.T)
    assert bool(mask.diagonal().all())
    assert torch.equal(angle_window_mask(phi.double(), half_width), mask)


def test_self_allowed_and_wraparound_at_pi():
    phi = torch.tensor([-math.pi + 0.01, math.pi - 0.01, 0.0, 1.0])
    mask = angle_window_mask(phi, 0.05)
    assert bool(mask.diagonal().all())
    assert mask[0, 1] and mask[1, 0]  # 0.02 apart across the +-pi seam
    assert not mask[0, 2] and not mask[2, 3]
    assert field_statistics(mask) == {
        'mean_keys': 1.5,
        'min_keys': 1,
        'max_keys': 2,
        'dense_fraction': 6 / 16,
        'hits': 4,
    }
    assert angle_window_mask(phi, math.pi).all()
    for bad in (0.0, -0.1, math.pi + 0.1):
        with pytest.raises(ValueError):
            angle_window_mask(phi, bad)


def test_union_with_graph_equals_or():
    phi = random_phi(40, seed=2)
    edges = torch.randint(0, 40, (2, 30), generator=torch.Generator().manual_seed(4))
    for hops in (1, 2):
        graph = torch.zeros((40, 40), dtype=torch.bool)
        reach = khop_edges(edges, 40, hops)
        graph[reach[0], reach[1]] = True
        union = graph_angle_mask(edges, phi, 0.2, hops)
        assert torch.equal(union, angle_window_mask(phi, 0.2) | graph)
        assert bool(union.diagonal().all())
    assert graph_angle_mask(edges[:, :0], phi, 0.2).sum() == angle_window_mask(phi, 0.2).sum()


def test_refusal_above_max_dense_hits():
    phi = random_phi(50, seed=3)
    with pytest.raises(ValueError, match='max_dense_hits=49'):
        angle_window_mask(phi, 0.1, max_dense_hits=49)
    assert angle_window_mask(phi, 0.1, max_dense_hits=50).shape == (50, 50)
    encoder = AngleEncoder(num_layers=1, dim=32, hybrid_norm=True, norm='RMSNorm', half_width=0.1, max_dense_hits=20)
    with pytest.raises(ValueError, match='block-sparse'):
        encoder(torch.randn(1, 21, 32), x_sort_value=random_phi(21, seed=5).unsqueeze(0))


def dense_reference(encoder, x, mask):
    reference = Encoder(
        num_layers=len(encoder.layers),
        dim=encoder.dim,
        attn_type='torch',
        hybrid_norm=True,
        norm='RMSNorm',
        dense_kwargs={'activation': 'SwiGLU'},
    )
    reference.load_state_dict(encoder.state_dict())
    for layer in reference.layers:
        x = layer(x, attn_mask=mask.unsqueeze(0))
    return x


@pytest.mark.parametrize('use_graph', [False, True])
def test_encoder_equals_dense_masked_attention_and_undoes_the_sort(use_graph):
    torch.manual_seed(21)
    encoder = AngleEncoder(
        num_layers=3,
        dim=32,
        hybrid_norm=True,
        norm='RMSNorm',
        dense_kwargs={'activation': 'SwiGLU'},
        half_width=0.3,
        use_graph=use_graph,
        hops=2,
    )
    assert isinstance(encoder, GraphEncoder) and all(
        isinstance(layer.attn.fn, UnionAttention) for layer in encoder.layers
    )
    assert encoder.union_start == 0
    phi = random_phi(24, seed=6)
    order = phi.argsort()
    edges = torch.tensor([[0, 0, 5, 9, 12], [5, 8, 11, 15, 13]])
    sorted_edges = order.argsort()[edges]
    mask = graph_angle_mask(sorted_edges, phi[order], 0.3, 2) if use_graph else angle_window_mask(phi[order], 0.3)
    x = torch.randn(1, 24, 32, requires_grad=True)
    y = x.detach().clone()[:, order].requires_grad_()
    token = GRAPH.set(edges if use_graph else None)
    try:
        a = encoder(x, x_sort_value=phi.unsqueeze(0))
    finally:
        GRAPH.reset(token)
    b = dense_reference(encoder, y, mask)[:, order.argsort()]
    torch.testing.assert_close(a, b, atol=2e-6, rtol=2e-5)
    a.square().sum().backward()
    b.square().sum().backward()
    torch.testing.assert_close(x.grad[:, order], y.grad, atol=4e-6, rtol=4e-5)
    assert encoder.last_field == pytest.approx(float(mask.sum()) / 24)
    if use_graph:
        with pytest.raises(ValueError, match='event graph'):
            encoder(x, x_sort_value=phi.unsqueeze(0))
    with pytest.raises(ValueError, match='sort value'):
        encoder(x)


def tiny_model(mask, seed=42):
    mode = 'vanilla' if mask['kind'] == 'angle' else 'hybrid'
    torch.manual_seed(seed)
    model = build_model(
        mode=mode,
        backend='torch',
        dim=32,
        num_queries=4,
        encoder_layers=2,
        decoder_layers=1,
        **encoder_mask_arguments(mask, mode),
    )
    configure_repair(model, {'normalize_focal': True, 'safe_reductions': True, 'null_mask_weight': 5.0})
    return model


@pytest.mark.parametrize('name', list(KINDS))
def test_plan_round_trip_builds_forwards_and_shares_initialisation(name):
    from test_paper_optimizations import fixture

    mask = KINDS[name]
    model = tiny_model(mask)
    encoder = model.encoder
    assert (
        isinstance(encoder, AngleEncoder)
        and encoder.half_width == 0.1
        and encoder.use_graph == (mask['kind'] == 'graph_angle')
    )
    assert all(isinstance(layer.layer.attn.fn, UnionAttention) for layer in encoder.layers)
    torch.manual_seed(42)
    reference = build_model(
        mode='vanilla',
        backend='torch',
        dim=32,
        num_queries=4,
        encoder_layers=2,
        decoder_layers=1,
        **encoder_mask_arguments({'kind': 'window', 'size': 512}, 'vanilla'),
    )
    configure_repair(reference, {'normalize_focal': True, 'safe_reductions': True, 'null_mask_weight': 5.0})
    assert model.state_dict().keys() == reference.state_dict().keys()
    for key, value in model.state_dict().items():
        assert torch.equal(value, reference.state_dict()[key])
    inputs, targets = fixture()
    if mask['kind'] == 'angle':
        inputs = {key: value for key, value in inputs.items() if key != 'graph_edge_index'}
    outputs = model(inputs)
    assert 0 < encoder.last_field < inputs['sihit_valid'].shape[1]
    losses, _ = model.loss(outputs, targets)
    loss = sum(value for layer in losses.values() for task in layer.values() for value in task.values())
    assert torch.isfinite(loss)
    loss.backward()
    with pytest.raises(ValueError, match='encoder_mask'):
        configure_repair(model, {'graph_window': {'graph_layers': 1, 'window_size': 64}})


def test_encoder_mask_validation():
    assert set(KINDS[k]['kind'] for k in KINDS) <= set(ENCODER_MASK_KINDS)
    assert encoder_mask_arguments({'kind': 'angle', 'half_width': 0.1}, 'vanilla') == {'angle_half_width': 0.1}
    assert encoder_mask_arguments({'kind': 'graph_angle', 'hops': 2, 'half_width': 0.25}, 'hybrid') == {
        'graph_hops': 2,
        'angle_half_width': 0.25,
    }
    for mask, mode in [
        ({'kind': 'angle', 'half_width': 0.1}, 'hybrid'),
        ({'kind': 'graph_angle', 'hops': 1, 'half_width': 0.1}, 'vanilla'),
        ({'kind': 'angle'}, 'vanilla'),
        ({'kind': 'angle', 'half_width': 0.1, 'size': 64}, 'vanilla'),
        ({'kind': 'angle', 'half_width': 0.0}, 'vanilla'),
        ({'kind': 'angle', 'half_width': 4.0}, 'vanilla'),
        ({'kind': 'angle', 'half_width': True}, 'vanilla'),
        ({'kind': 'graph_angle', 'hops': 0, 'half_width': 0.1}, 'hybrid'),
        ({'kind': 'graph_angle', 'half_width': 0.1}, 'hybrid'),
    ]:
        with pytest.raises(ValueError):
            encoder_mask_arguments(mask, mode)
    with pytest.raises(ValueError):
        build_model(
            mode='vanilla',
            backend='torch',
            dim=32,
            num_queries=4,
            encoder_layers=1,
            decoder_layers=1,
            angle_half_width=0.1,
            graph_hops=2,
        )
    with pytest.raises(ValueError):
        build_model(
            mode='hybrid',
            backend='torch',
            dim=32,
            num_queries=4,
            encoder_layers=1,
            decoder_layers=1,
            angle_half_width=0.1,
            union_window_size=64,
        )


def toy_reach_event():
    """Six hits on two particles plus one noise hit, phi chosen so the angular window is not the graph."""
    phi = np.array([0.00, 0.05, 0.12, 3.10, -3.10, 1.00, 1.04])
    hit_particle = np.array([0, 0, 0, 1, 1, 1, -1])
    edges = np.array([[0, 1, 3, 4], [1, 2, 4, 5]])  # 0-1-2 chained; 3-4-5 chained
    return 7, edges, phi, hit_particle


def test_reach_matches_graph_reachability_semantics_on_a_toy_event():
    from ml_tracking.experiments.colliderml.pilot.score.mask_ladder import one_layer_field, variant_of

    n, edges, phi, hp = toy_reach_event()
    on = np.nonzero(hp >= 0)[0]
    angle = one_layer_field({'kind': 'angle', 'half_width': 0.1}, n, edges, phi, on)
    expected = brute_force(torch.from_numpy(phi), 0.1).numpy()[on]
    assert np.array_equal(angle, expected)
    assert angle[0, 1] and angle[1, 2] and not angle[0, 2]  # 0.12 > 0.1 rad
    assert angle[3, 4]  # across the +-pi seam: 0.08 rad apart
    graph = one_layer_field({'kind': 'graph', 'hops': 1}, n, edges, phi, on)
    union = one_layer_field({'kind': 'graph_angle', 'hops': 1, 'half_width': 0.1}, n, edges, phi, on)
    assert np.array_equal(union, angle | graph)
    assert not angle[5, 4] and graph[5, 4] and union[5, 4]  # graph-only key
    assert angle[5, 6] and not graph[5, 6] and union[5, 6]  # angle-only key (the noise hit)
    same = hp[on][:, None] == hp[None, :]
    same[np.arange(len(on)), on] = False
    reach = (angle & same).sum(1) / same.sum(1)
    assert reach.tolist() == pytest.approx([0.5, 1.0, 0.5, 0.5, 0.5, 0.0])
    assert variant_of({'kind': 'angle', 'half_width': 0.1}) == 'angle01'
    assert variant_of({'kind': 'graph_angle', 'hops': 1, 'half_width': 0.1}) == 'graphangle01'
    assert variant_of({'kind': 'graph_angle', 'hops': 2, 'half_width': 0.05}) == 'graph2angle005'


def test_plan_variants_are_valid_and_routed():
    from ml_tracking.experiments.colliderml.pilot.train.mask_plans import VANILLA_KINDS, VARIANTS

    for name in KINDS:
        mask = VARIANTS[name]
        assert mask == KINDS[name]
        mode = 'vanilla' if mask['kind'] in VANILLA_KINDS else 'hybrid'
        assert encoder_mask_arguments(mask, mode)
