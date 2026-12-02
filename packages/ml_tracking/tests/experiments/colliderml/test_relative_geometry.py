import copy
import math

import pytest
import torch
from ml_tracking.experiments.colliderml.graph_attention import GRAPH, HIT_COORDINATES, GraphEncoder
from ml_tracking.experiments.colliderml.relational_encoder import RelationalEncoder, relative_edge_features


def test_geometry_wrap_direction_self_loops_and_units():
    coordinates = torch.tensor([[[10., math.pi-.01, 30.], [20., -math.pi+.01, 60.]]])
    edges = torch.tensor([[0, 1, 0], [1, 0, 0]])
    features = relative_edge_features(coordinates, edges)
    assert features.shape == (3, 5)
    torch.testing.assert_close(features[0, :2], torch.tensor([1., 1.]))
    torch.testing.assert_close(features[0, 2], torch.tensor(math.sin(.02)), atol=1e-6, rtol=1e-5)
    torch.testing.assert_close(features[0, [0, 1, 2, 4]], -features[1, [0, 1, 2, 4]])
    torch.testing.assert_close(features[0, 3], features[1, 3])
    torch.testing.assert_close(features[2], torch.zeros(5), atol=0, rtol=0)
    assert torch.isfinite(relative_edge_features(torch.zeros(1, 2, 3), edges)).all()


def make(enabled):
    torch.manual_seed(31)
    return RelationalEncoder(GraphEncoder(num_layers=2, dim=16, attn_kwargs={'num_heads': 2}),
                             'edge', edge_dim=8, relative_geometry=enabled, checkpoint_layers=False)


def test_opt_in_preserves_initial_computation_and_learns_geometry():
    old, new = make(False), make(True)
    for name, value in old.state_dict().items():
        torch.testing.assert_close(value, new.state_dict()[name], atol=0, rtol=0)
    x = torch.randn(1, 3, 16)
    graph = GRAPH.set(torch.tensor([[0, 1], [1, 2]]))
    coordinates = HIT_COORDINATES.set(torch.tensor([[[1., .1, 2.], [3., .3, 5.], [4., -.5, 8.]]]))
    try:
        torch.testing.assert_close(old(x), new(x), atol=0, rtol=0)
        new(x).square().sum().backward()
        assert new.geometry_projections[0].weight.grad.abs().sum() > 0
    finally:
        GRAPH.reset(graph)
        HIT_COORDINATES.reset(coordinates)


def test_geometry_requires_context_and_preserves_checkpoint_gradients():
    eager = make(True)
    with pytest.raises(ValueError, match='coordinates'):
        token = GRAPH.set(torch.tensor([[0], [1]]))
        try:
            eager(torch.randn(1, 2, 16))
        finally:
            GRAPH.reset(token)
    for projection in eager.geometry_projections:
        torch.nn.init.normal_(projection.weight)
    checked = copy.deepcopy(eager)
    checked.checkpoint_layers = True
    x = torch.randn(1, 3, 16, requires_grad=True)
    y = x.detach().clone().requires_grad_()
    graph = GRAPH.set(torch.tensor([[0, 1], [1, 2]]))
    coordinates = HIT_COORDINATES.set(torch.tensor([[[1., .1, 2.], [3., .3, 5.], [4., -.5, 8.]]]))
    try:
        a, b = eager(x), checked(y)
    finally:
        GRAPH.reset(graph)
        HIT_COORDINATES.reset(coordinates)
    a.square().mean().backward()
    b.square().mean().backward()
    torch.testing.assert_close(a, b)
    torch.testing.assert_close(x.grad, y.grad)
    for p, q in zip(eager.parameters(), checked.parameters(), strict=True):
        if p.grad is not None:
            torch.testing.assert_close(p.grad, q.grad)


def test_nonzero_geometry_is_equivariant_to_hit_permutation():
    encoder = make(True).eval()
    for projection in encoder.geometry_projections:
        torch.nn.init.normal_(projection.weight)
    x = torch.randn(1, 3, 16)
    coordinates = torch.tensor([[[1., .1, 2.], [3., .3, 5.], [4., -.5, 8.]]])
    edges = torch.tensor([[0, 1], [1, 2]])

    def evaluate(embeddings, positions, graph):
        token = GRAPH.set(graph)
        position_token = HIT_COORDINATES.set(positions)
        try:
            return encoder(embeddings)
        finally:
            GRAPH.reset(token)
            HIT_COORDINATES.reset(position_token)

    expected = evaluate(x, coordinates, edges)
    permutation = torch.tensor([2, 0, 1])
    actual = evaluate(x[:, permutation], coordinates[:, permutation], permutation.argsort()[edges])
    torch.testing.assert_close(expected[:, permutation], actual, atol=2e-6, rtol=2e-5)


def test_model_forward_clears_geometry_context_on_success_and_error():
    from ml_tracking.experiments.colliderml.graph_data import adapt_graph
    from ml_tracking.experiments.colliderml.paper_model import build_model
    from ml_tracking.experiments.colliderml.repair_model import configure_repair
    from test_graph_pilot import example_graph

    inputs, _ = adapt_graph(example_graph(), num_queries=4, truth_scope='acorn_training')
    model = build_model(mode='hybrid', dim=32, num_queries=4, encoder_layers=2, decoder_layers=2,
                        backend='torch')
    configure_repair(model, {'relational_encoder': {'variant': 'edge', 'edge_dim': 8,
                                                    'relative_geometry': True}})
    model.eval()
    with torch.no_grad():
        model(inputs)
    assert HIT_COORDINATES.get() is None
    with pytest.raises(KeyError, match='sihit_phi'):
        model({key: value for key, value in inputs.items() if key != 'sihit_phi'})
    assert HIT_COORDINATES.get() is None
