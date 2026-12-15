import copy

import pytest
import torch
from ml_tracking.experiments.colliderml import relational_encoder as relational
from ml_tracking.experiments.colliderml.graph_attention import GRAPH, GraphEncoder
from ml_tracking.experiments.colliderml.inference_compile import prepare_compilation


def encoder():
    return relational.RelationalEncoder(
        GraphEncoder(num_layers=1, dim=16, attn_kwargs={'num_heads': 2}),
        variant='edge',
        edge_dim=8,
        checkpoint_layers=False,
    )


def test_preparation_is_model_local_preserves_weights_and_outputs():
    model = encoder().eval()
    original = copy.deepcopy(model)
    topology, chunks = relational.attention_edges, relational.edge_chunks
    prepare_compilation(model)
    prepare_compilation(model)
    assert relational.attention_edges is topology and relational.edge_chunks is chunks
    assert not hasattr(original, '_inference_topology')
    for key, value in original.state_dict().items():
        assert torch.equal(value, model.state_dict()[key])
    with torch.no_grad():
        for nodes in (4, 7):
            x = torch.randn(1, nodes, 16)
            token = GRAPH.set(torch.tensor([[0, 1], [1, 2]]))
            try:
                torch.testing.assert_close(model(x), original(x))
            finally:
                GRAPH.reset(token)


def test_training_model_is_rejected_before_mutation():
    model = encoder()
    with pytest.raises(ValueError, match='eval'):
        prepare_compilation(model)
    assert not hasattr(model, '_inference_topology')


def test_geometric_preparation_does_not_change_module_globals():
    from ml_tracking.experiments.colliderml import geometric_flex as geo

    model = geo.GeometricFlexEncoder(
        GraphEncoder(num_layers=1, dim=16, attn_kwargs={'num_heads': 2}),
        rotary=False,
    ).eval()
    original = geo.compiled_flex
    prepare_compilation(model)
    assert geo.compiled_flex is original
    assert model.layers[0].attn.fn._inference_flex is not original


def test_opaque_flex_boundary_preserves_inner_compilation(monkeypatch):
    from ml_tracking.experiments.colliderml import geometric_flex as geo

    captured = []

    def backend(graph, inputs):
        captured.append(graph)
        return graph.forward

    def inner(value):
        return value.sin()

    monkeypatch.setattr(geo, 'compiled_flex', torch.compile(inner, backend=backend))
    model = geo.GeometricFlexEncoder(
        GraphEncoder(num_layers=1, dim=16, attn_kwargs={'num_heads': 2}),
        rotary=False,
    ).eval()
    prepare_compilation(model)
    value = torch.ones(3)
    torch.testing.assert_close(model.layers[0].attn.fn._inference_flex(value), value.sin())
    assert captured, 'The opaque boundary must not unwrap or disable the compiled FlexAttention call.'
