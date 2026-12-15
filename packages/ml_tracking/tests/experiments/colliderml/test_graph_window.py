import pytest
import torch
from hepattn.models.attention import Attention
from ml_tracking.experiments.colliderml.graph_attention import (
    GRAPH,
    GraphEncoder,
    UnionAttention,
    attention_edges,
    graph_window_mask,
)
from ml_tracking.experiments.colliderml.paper_model import build_model
from ml_tracking.experiments.colliderml.repair_model import configure_repair


def test_union_is_periodic_includes_edges_and_deduplicates():
    edges = attention_edges(torch.tensor([[0, 0, 0], [5, 5, 1]]), 12)
    mask = graph_window_mask(edges, 12, 4)
    assert mask[0, 11] and mask[0, 2] and mask[0, 5] and mask[5, 0]
    assert not mask[0, 6]
    assert mask.sum() == 62  # 60 periodic window entries plus two graph-only edges.
    assert torch.equal(mask, graph_window_mask(edges.repeat(1, 3), 12, 4))
    assert graph_window_mask(edges[:, :0], 12, 512).all()


@pytest.mark.parametrize(
    'device',
    [
        'cpu',
        pytest.param('cuda', marks=pytest.mark.skipif(not torch.cuda.is_available(), reason='Requires a CUDA GPU')),
    ],
)
def test_union_attention_matches_dense_outputs_and_gradients(device):
    torch.manual_seed(7)
    source = Attention(32, num_heads=4).to(device)
    union = UnionAttention.from_upstream(source.cpu()).to(device)
    source.to(device)
    edges = attention_edges(torch.tensor([[0, 0, 5], [5, 8, 11]], device=device), 16)
    mask = graph_window_mask(edges, 16, 4)
    x = torch.randn(1, 16, 32, device=device, requires_grad=True)
    y = x.detach().clone().requires_grad_()
    a = source(x, attn_mask=mask)
    b = union(y, attn_mask=mask)
    torch.testing.assert_close(a, b, atol=2e-6, rtol=2e-5)
    a.square().sum().backward()
    b.square().sum().backward()
    torch.testing.assert_close(x.grad, y.grad, atol=4e-6, rtol=4e-5)


def test_schedule_preserves_parameters_and_event_permutation():
    torch.manual_seed(12)
    encoder = GraphEncoder(num_layers=4, dim=32, hybrid_norm=True, norm='RMSNorm')
    before = {key: value.clone() for key, value in encoder.state_dict().items()}
    encoder.configure_window_union(graph_layers=2, window_size=4)
    for key, value in encoder.state_dict().items():
        assert torch.equal(value, before[key])
    assert sum(isinstance(layer.attn.fn, UnionAttention) for layer in encoder.layers) == 2
    x, phi = torch.randn(1, 12, 32), torch.rand(1, 12)
    edges = torch.tensor([[0, 2, 4], [5, 6, 9]])
    token = GRAPH.set(edges)
    a = encoder(x, x_sort_value=phi)
    GRAPH.reset(token)
    permutation = torch.randperm(12)
    token = GRAPH.set(permutation.argsort()[edges])
    b = encoder(x[:, permutation], x_sort_value=phi[:, permutation])
    GRAPH.reset(token)
    torch.testing.assert_close(a[:, permutation], b)


def test_loss_weighting_does_not_change_matching_costs():
    model = build_model(mode='hybrid', dim=32, num_queries=4, encoder_layers=2, decoder_layers=2)
    before = {task.name: dict(task.costs) for task in model.tasks}
    configure_repair(model, {'loss_multipliers': {'object_bce': 2.0, 'mask_focal': 0.75}})
    for task in model.tasks:
        assert task.costs == before[task.name]
    assert model.tasks[0].losses['object_bce'] == 0.2
    assert model.tasks[1].losses['mask_focal'] == 37.5


def test_filtered_hybrid_requires_explicit_filter_but_allows_relocation():
    from ml_tracking.experiments.colliderml.filter_contract import uses_filter

    config = {'mode': 'hybrid', 'cache_config': {'filter_dir': '/frozen/calibration/keep'}}
    assert uses_filter(config, '/frozen/calibration')
    assert uses_filter(config, '/different/calibration')
    with pytest.raises(ValueError):
        uses_filter(config, None)
