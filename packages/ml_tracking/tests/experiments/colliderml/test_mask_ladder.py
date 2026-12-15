"""Plan-level encoder masks: k-hop graph closure, full attention, and every-layer graph/window union."""

import importlib.util

import numpy as np
import pytest
import scipy.sparse as sp
import torch
from hepattn.models.attention import Attention
from hepattn.models.encoder import Encoder
from ml_tracking.experiments.colliderml.graph_attention import (
    GRAPH,
    GraphEncoder,
    UnionAttention,
    attention_edges,
    graph_window_mask,
    khop_edges,
)
from ml_tracking.experiments.colliderml.paper_model import build_model, encoder_mask_arguments
from ml_tracking.experiments.colliderml.repair_model import configure_repair

CUDA = pytest.mark.skipif(
    not torch.cuda.is_available() or importlib.util.find_spec('flash_attn') is None,
    reason='needs a CUDA GPU and flash-attn',
)
LADDER = {
    'full': {'kind': 'full'},
    'window512': {'kind': 'window', 'size': 512},
    'window64': {'kind': 'window', 'size': 64},
    'graph1': {'kind': 'graph', 'hops': 1},
    'graph2': {'kind': 'graph', 'hops': 2},
    'graph4': {'kind': 'graph', 'hops': 4},
    'graphwindow64': {'kind': 'graph_window', 'hops': 1, 'size': 64},
}


def variant_mode(mask):
    return 'vanilla' if mask['kind'] in {'window', 'full'} else 'hybrid'


def toy_edges(num_nodes=40, num_edges=60, seed=3):
    generator = torch.Generator().manual_seed(seed)
    return torch.randint(0, num_nodes, (2, num_edges), generator=generator)


def dense_reference(encoder, x, mask):
    """The pinned encoder layers with an explicit boolean mask, on an already sorted event."""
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


def scipy_closure(edges, num_nodes, hops):
    adjacency = sp.coo_matrix(
        (np.ones(edges.shape[1]), (edges[0].numpy(), edges[1].numpy())), shape=(num_nodes, num_nodes)
    ).tocsr()
    adjacency = ((adjacency + adjacency.T) > 0).astype(np.float64) + sp.eye(num_nodes, format='csr')
    reach = adjacency.copy()
    for _ in range(hops - 1):
        reach = ((reach @ adjacency) > 0).astype(np.float64)
    rows, cols = (reach > 0).nonzero()
    order = np.lexsort((cols, rows))
    return torch.from_numpy(np.stack([rows[order], cols[order]])).long()


@pytest.mark.parametrize('hops', [1, 2, 3, 4])
def test_khop_closure_matches_scipy_and_is_sorted(hops):
    edges = toy_edges()
    result = khop_edges(edges, 40, hops)
    assert torch.equal(result, scipy_closure(edges, 40, hops))
    keys = result[0] * 40 + result[1]
    assert torch.equal(keys, keys.unique(sorted=True))
    assert torch.equal(result, khop_edges(edges.repeat(1, 2), 40, hops))
    if hops > 1:
        assert result.shape[1] > khop_edges(edges, 40, hops - 1).shape[1]


def test_one_hop_is_attention_edges_and_more_hops_saturate():
    edges = toy_edges(seed=11)
    assert torch.equal(khop_edges(edges, 40, 1), attention_edges(edges, 40))
    chain = torch.stack([torch.arange(5), torch.arange(1, 6)])
    assert khop_edges(chain, 6, 5).shape[1] == 36
    assert torch.equal(khop_edges(chain, 6, 5), khop_edges(chain, 6, 9))
    with pytest.raises(ValueError):
        khop_edges(chain, 6, 0)


def test_full_attention_equals_all_true_mask_on_the_pinned_encoder():
    torch.manual_seed(5)
    model = build_model(
        mode='vanilla',
        backend='torch',
        window_size=None,
        dim=32,
        num_queries=4,
        encoder_layers=2,
        decoder_layers=1,
        checkpoint_encoder=False,
    )
    encoder = model.encoder
    assert encoder.window_size is None and not encoder.window_wrap and encoder.mask_mod is None
    x, phi = torch.randn(1, 20, 32), torch.rand(1, 20)
    order = phi[0].argsort()
    expected = dense_reference(encoder, x[:, order], torch.ones(20, 20, dtype=torch.bool))[:, order.argsort()]
    torch.testing.assert_close(encoder(x, x_sort_value=phi), expected)
    assert encoder.mask_mod is None
    windowed = build_model(
        mode='vanilla',
        backend='torch',
        window_size=4,
        dim=32,
        num_queries=4,
        encoder_layers=2,
        decoder_layers=1,
        checkpoint_encoder=False,
    ).encoder
    windowed.load_state_dict(encoder.state_dict())
    assert not torch.allclose(windowed(x, x_sort_value=phi), expected)


@pytest.mark.parametrize('hops', [1, 2])
def test_graph_window_union_in_every_layer_equals_dense_masked_attention(hops):
    torch.manual_seed(21)
    encoder = GraphEncoder(
        num_layers=3, dim=32, hybrid_norm=True, norm='RMSNorm', dense_kwargs={'activation': 'SwiGLU'}, hops=hops
    )
    encoder.configure_window_union(graph_layers=0, window_size=4)
    assert all(isinstance(layer.attn.fn, UnionAttention) for layer in encoder.layers)
    edges = torch.tensor([[0, 0, 5, 9, 12], [5, 8, 11, 15, 13]])
    mask = graph_window_mask(khop_edges(edges, 16, hops), 16, 4)
    x = torch.randn(1, 16, 32, requires_grad=True)
    y = x.detach().clone().requires_grad_()
    token = GRAPH.set(edges)
    try:
        a = encoder(x, x_sort_value=torch.arange(16.0).unsqueeze(0))
    finally:
        GRAPH.reset(token)
    b = dense_reference(encoder, y, mask)
    torch.testing.assert_close(a, b, atol=2e-6, rtol=2e-5)
    a.square().sum().backward()
    b.square().sum().backward()
    torch.testing.assert_close(x.grad, y.grad, atol=4e-6, rtol=4e-5)


def test_union_from_layer_zero_is_not_the_continued_schedule():
    encoder = GraphEncoder(num_layers=4, dim=32, hybrid_norm=True, norm='RMSNorm')
    encoder.configure_window_union(graph_layers=0, window_size=4)
    assert encoder.union_start == 0
    with pytest.raises(ValueError):
        encoder.configure_window_union(graph_layers=2, window_size=4)


def tiny_model(name, seed=42):
    from test_paper_optimizations import fixture  # noqa: F401

    mask = LADDER[name]
    torch.manual_seed(seed)
    model = build_model(
        mode=variant_mode(mask),
        backend='torch',
        dim=32,
        num_queries=4,
        encoder_layers=2,
        decoder_layers=1,
        **encoder_mask_arguments(mask, variant_mode(mask)),
    )
    configure_repair(model, {'normalize_focal': True, 'safe_reductions': True, 'null_mask_weight': 5.0})
    return model


@pytest.mark.parametrize('name', list(LADDER))
def test_plan_round_trip_builds_forwards_and_shares_initialisation(name):
    from test_paper_optimizations import fixture

    mask = LADDER[name]
    model = tiny_model(name)
    encoder = model.encoder
    layers = [layer.layer for layer in encoder.layers]
    if mask['kind'] == 'window':
        assert encoder.window_size == mask['size'] and encoder.window_wrap
    elif mask['kind'] == 'full':
        assert encoder.window_size is None and not encoder.window_wrap
    else:
        assert isinstance(encoder, GraphEncoder) and encoder.hops == mask['hops']
        if mask['kind'] == 'graph_window':
            assert encoder.union_start == 0 and encoder.union_window_size == mask['size']
            assert all(isinstance(layer.attn.fn, UnionAttention) for layer in layers)
        else:
            assert encoder.union_start is None and not any(
                isinstance(layer.attn.fn, UnionAttention) for layer in layers
            )
    reference = tiny_model('window512')
    assert model.state_dict().keys() == reference.state_dict().keys()
    for key, value in model.state_dict().items():
        assert torch.equal(value, reference.state_dict()[key])
    inputs, targets = fixture()
    outputs = model(inputs)
    losses, _ = model.loss(outputs, targets)
    loss = sum(value for layer in losses.values() for task in layer.values() for value in task.values())
    assert torch.isfinite(loss)
    loss.backward()


def test_encoder_mask_validation():
    assert encoder_mask_arguments(None, 'vanilla') == {}
    assert encoder_mask_arguments({'kind': 'window', 'size': 64}, 'vanilla') == {'window_size': 64}
    assert encoder_mask_arguments({'kind': 'graph_window', 'hops': 2, 'size': 64}, 'hybrid') == {
        'graph_hops': 2,
        'union_window_size': 64,
    }
    for mask, mode in [
        ({'kind': 'window', 'size': 64}, 'hybrid'),
        ({'kind': 'graph', 'hops': 1}, 'vanilla'),
        ({'kind': 'full', 'size': 4}, 'vanilla'),
        ({'kind': 'graph'}, 'hybrid'),
        ({'kind': 'window', 'size': 63}, 'vanilla'),
        ({'kind': 'graph', 'hops': 0}, 'hybrid'),
        ({'kind': 'ring'}, 'vanilla'),
    ]:
        with pytest.raises(ValueError):
            encoder_mask_arguments(mask, mode)
    with pytest.raises(ValueError):
        build_model(
            mode='vanilla', backend='torch', dim=32, num_queries=4, encoder_layers=1, decoder_layers=1, graph_hops=2
        )
    model = tiny_model('graphwindow64')
    with pytest.raises(ValueError, match='encoder_mask'):
        configure_repair(model, {'graph_window': {'graph_layers': 1, 'window_size': 64}})


@CUDA
def test_flash_window_none_is_full_attention():
    torch.manual_seed(8)
    torch_attention = Attention(64, num_heads=4, attn_type='torch').cuda()
    flash = Attention(64, num_heads=4, attn_type='flash', window_size=None).cuda()
    flash.load_state_dict(torch_attention.state_dict())
    assert flash.window_size == (-1, -1)
    x = torch.randn(1, 700, 64, device='cuda')
    with torch.autocast('cuda', dtype=torch.bfloat16):
        expected = torch_attention(x, attn_mask=torch.ones(1, 700, 700, dtype=torch.bool, device='cuda'))
        actual = flash(x)
    torch.testing.assert_close(actual.float(), expected.float(), atol=2e-2, rtol=2e-2)
    windowed = Attention(64, num_heads=4, attn_type='flash', window_size=64).cuda()
    windowed.load_state_dict(torch_attention.state_dict())
    with torch.autocast('cuda', dtype=torch.bfloat16):
        assert not torch.allclose(windowed(x).float(), expected.float(), atol=2e-2, rtol=2e-2)
