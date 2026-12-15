"""Equal connectivity must preserve the complete encoder, not just its attention kernel."""

import torch
from hepattn.models.encoder import Encoder
from ml_tracking.experiments.colliderml.graph_attention import GRAPH, CheckpointLayer, GraphEncoder


def test_complete_graph_matches_source_encoder_and_gradients():
    settings = dict(num_layers=3, dim=32, norm="RMSNorm", hybrid_norm=True)
    torch.manual_seed(712)
    reference = Encoder(**settings, attn_type="torch")
    torch.manual_seed(712)
    graph = GraphEncoder(**settings)
    reference.layers = torch.nn.ModuleList([CheckpointLayer(layer) for layer in reference.layers])
    graph.layers = torch.nn.ModuleList([CheckpointLayer(layer) for layer in graph.layers])
    assert reference.state_dict().keys() == graph.state_dict().keys()
    for key, value in reference.state_dict().items():
        torch.testing.assert_close(value, graph.state_dict()[key], rtol=0, atol=0)
    x = torch.randn(1, 11, 32, requires_grad=True)
    y = x.detach().clone().requires_grad_()
    order = torch.rand(1, 11)
    nodes = torch.arange(11)
    edges = torch.stack([nodes.repeat_interleave(11), nodes.repeat(11)])
    expected = reference(x, x_sort_value=order)
    token = GRAPH.set(edges)
    try:
        actual = graph(y, x_sort_value=order)
    finally:
        GRAPH.reset(token)
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)
    expected.square().mean().backward()
    actual.square().mean().backward()
    torch.testing.assert_close(x.grad, y.grad, rtol=1e-4, atol=1e-6)
    for left, right in zip(reference.parameters(), graph.parameters(), strict=True):
        torch.testing.assert_close(left.grad, right.grad, rtol=1e-4, atol=1e-5)
