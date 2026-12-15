import copy

import pytest
import torch
from ml_tracking.experiments.colliderml.graph_attention import GRAPH, GraphEncoder
from ml_tracking.experiments.colliderml.relational_encoder import (
    RelationalEncoder,
    RelationalMessages,
    aggregate_messages,
)


def test_receiver_softmax_normalizes_messages():
    messages = torch.tensor([[2.0, 3.0], [2.0, 3.0], [2.0, 3.0]])
    receivers = torch.tensor([0, 1, 1])
    logits = torch.zeros(3)
    mean = aggregate_messages(messages, receivers, 2, logits)
    torch.testing.assert_close(mean[0], mean[1])


def test_edge_score_and_value_paths_each_affect_messages():
    torch.manual_seed(7)
    base = GraphEncoder(num_layers=1, dim=16, attn_kwargs={'num_heads': 2})
    attention = base.layers[0].attn.fn
    messages = RelationalMessages(attention, edge_dim=8)
    nodes = torch.randn(1, 3, 16)
    edges = torch.tensor([[0, 0], [1, 2]])
    state = torch.randn(2, 8)
    with torch.no_grad():
        messages.bias.weight.normal_()
        messages.values.weight.normal_()
    reference = messages(nodes, edges, state)
    without_bias = copy.deepcopy(messages)
    with torch.no_grad():
        without_bias.bias.weight.zero_()
        without_bias.bias.bias.zero_()
    without_values = copy.deepcopy(messages)
    with torch.no_grad():
        without_values.values.weight.zero_()
    assert not torch.allclose(reference, without_bias(nodes, edges, state))
    assert not torch.allclose(reference, without_values(nodes, edges, state))


def test_relational_encoder_is_equivariant_and_differentiable():
    torch.manual_seed(31)
    base = GraphEncoder(num_layers=2, dim=16, norm='RMSNorm', attn_kwargs={'num_heads': 2})
    encoder = RelationalEncoder(base, variant='edge', edge_dim=8, checkpoint_layers=False)
    x = torch.randn(1, 5, 16, requires_grad=True)
    edges = torch.tensor([[0, 1, 2], [1, 2, 3]])
    token = GRAPH.set(edges)
    try:
        a = encoder(x)
    finally:
        GRAPH.reset(token)
    permutation = torch.tensor([4, 2, 0, 3, 1])
    token = GRAPH.set(permutation.argsort()[edges])
    try:
        b = encoder(x[:, permutation])
    finally:
        GRAPH.reset(token)
    torch.testing.assert_close(a[:, permutation], b, atol=2e-6, rtol=2e-5)
    a.square().mean().backward()
    assert torch.isfinite(x.grad).all()
    assert encoder.updates[0].net[-1].weight.grad.abs().sum() > 0


def test_checkpointing_preserves_edge_state_gradients():
    torch.manual_seed(11)
    base = GraphEncoder(num_layers=3, dim=16, attn_kwargs={'num_heads': 2})
    eager = RelationalEncoder(base, variant='edge', edge_dim=8, checkpoint_layers=False)
    checked = copy.deepcopy(eager)
    checked.checkpoint_layers = True
    x = torch.randn(1, 4, 16, requires_grad=True)
    y = x.detach().clone().requires_grad_()
    token = GRAPH.set(torch.tensor([[0, 1, 2], [1, 2, 3]]))
    try:
        a, b = eager(x), checked(y)
        a.square().mean().backward()
        b.square().mean().backward()
    finally:
        GRAPH.reset(token)
    torch.testing.assert_close(a, b)
    torch.testing.assert_close(x.grad, y.grad)
    for (_, p), (_, q) in zip(eager.named_parameters(), checked.named_parameters(), strict=True):
        assert (p.grad is None) == (q.grad is None)
        if p.grad is not None:
            torch.testing.assert_close(p.grad, q.grad)


def test_disconnected_hits_do_not_exchange_information():
    base = GraphEncoder(num_layers=2, dim=16, attn_kwargs={'num_heads': 2})
    encoder = RelationalEncoder(base, variant='edge', edge_dim=8, checkpoint_layers=False).eval()
    x = torch.randn(1, 4, 16)
    changed = x.clone()
    changed[:, 3] += 10
    token = GRAPH.set(torch.tensor([[0, 1], [1, 2]]))
    try:
        torch.testing.assert_close(encoder(x)[:, :3], encoder(changed)[:, :3])
    finally:
        GRAPH.reset(token)


@pytest.mark.parametrize('persistent', [True, False])
@pytest.mark.parametrize('geometry', [False, True])
def test_full_tracker_checkpoint_roundtrip(tmp_path, persistent, geometry):
    from ml_tracking.experiments.colliderml.graph_data import adapt_graph
    from ml_tracking.experiments.colliderml.paper_model import build_model
    from ml_tracking.experiments.colliderml.pilot.infer.checkpoint import load_model
    from ml_tracking.experiments.colliderml.pilot.train.loop import aggregate
    from ml_tracking.experiments.colliderml.repair_model import configure_repair
    from test_graph_pilot import example_graph

    inputs, targets = adapt_graph(example_graph(), num_queries=4, truth_scope='acorn_training')
    options = {
        'normalize_focal': True,
        'safe_reductions': True,
        'null_mask_weight': 5.0,
        'relational_encoder': {
            'variant': 'edge',
            'edge_dim': 8,
            'persistent_edge_state': persistent,
            'relative_geometry': geometry,
        },
    }
    model = build_model(mode='hybrid', dim=32, num_queries=4, encoder_layers=2, decoder_layers=2, backend='torch')
    configure_repair(model, options)
    loss = aggregate(model.loss(model(inputs), targets)[0])
    assert torch.isfinite(loss)
    loss.backward()
    assert model.encoder.updates[0].net[-1].weight.grad.abs().sum() > 0
    config = {
        'mode': 'hybrid',
        'dim': 32,
        'cache_config': {'queries': 4},
        'encoder_layers': 2,
        'decoder_layers': 2,
        'backend': 'torch',
        'repair': options,
        'encoder_mask': {'kind': 'graph', 'hops': 1},
    }
    path = tmp_path / 'checkpoint.pt'
    torch.save({'config': config, 'model': model.state_dict(), 'step': 1}, path)
    restored, _, step = load_model(path, 'cpu')
    assert step == 1
    with torch.no_grad():
        torch.testing.assert_close(model.eval()(inputs), restored(inputs))


def test_persistent_state_affects_next_layer():
    encoder = RelationalEncoder(GraphEncoder(num_layers=2, dim=16), 'edge', edge_dim=8)
    x = torch.randn(1, 3, 16)
    edges = torch.tensor([[0, 1, 2], [1, 2, 0]])
    zero = torch.zeros(3, 8)
    a, _ = encoder.block(1, x, zero, edges)
    b, _ = encoder.block(1, x, torch.randn_like(zero), edges)
    assert not torch.allclose(a, b)


def test_edge_memory_ablation_preserves_parameters_and_resets_only_state():
    def make(persistent):
        torch.manual_seed(77)
        return RelationalEncoder(
            GraphEncoder(num_layers=2, dim=16), 'edge', edge_dim=8, persistent_edge_state=persistent
        )

    carried, reset = make(True), make(False)
    assert carried.state_dict().keys() == reset.state_dict().keys()
    for name, value in carried.state_dict().items():
        torch.testing.assert_close(value, reset.state_dict()[name], rtol=0, atol=0)
    x, state = torch.randn(1, 3, 16), torch.randn(3, 8)
    edges = torch.tensor([[0, 1, 2], [1, 2, 0]])
    expected, _ = carried.block(1, x, torch.zeros_like(state), edges)
    actual, _ = reset.block(1, x, state, edges)
    torch.testing.assert_close(actual, expected)
    actual.square().sum().backward()
    assert reset.updates[1].net[-1].weight.grad.abs().sum() > 0
