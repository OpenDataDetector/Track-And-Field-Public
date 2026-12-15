import torch
from ml_tracking.experiments.colliderml.inference_benchmark import AttentionPredictions


def test_flexgeo_filter_uses_eager_topology_boundary(monkeypatch):
    from ml_tracking.experiments.colliderml import geometric_flex as geo
    from ml_tracking.experiments.colliderml import relational_encoder  # noqa: F401
    from ml_tracking.experiments.colliderml.graph_attention import GraphEncoder

    model = torch.nn.Module()
    model.encoder = geo.GeometricFlexEncoder(
        GraphEncoder(num_layers=1, dim=16, attn_kwargs={'num_heads': 2}), rotary=False
    )
    candidate = AttentionPredictions(model, 'filter').eval()
    compiled = []
    monkeypatch.setattr(torch, 'compile', lambda module, **kwargs: compiled.append(module) or module)
    candidate.prepare_compilation()
    assert compiled == [model]
    assert getattr(model.encoder._inference_order, '_torchdynamo_disable', False)
    assert getattr(model.encoder._inference_mask, '_torchdynamo_disable', False)
    phi, eta = torch.tensor([1.0, -1.0, 0.0]), torch.tensor([0.0, 1.0, -1.0])
    torch.testing.assert_close(model.encoder._inference_order(phi, eta, 32), geo.geometric_order(phi, eta, 32))


def test_filter_and_tracker_output_semantics():
    class Model(torch.nn.Module):
        def forward(self, graph):
            return {'final': {'hit_filter': {'sihit_logit': graph['scores']}}, 'unused': {}}

        def predict(self, output):
            assert list(output) == ['final']
            return {'masks': output['final']['hit_filter']['sihit_logit'].sigmoid()}

    graph = {'scores': torch.tensor([0.0, 1.0]), 'event_id': 35}
    torch.testing.assert_close(AttentionPredictions(Model(), 'filter')(graph), graph['scores'].sigmoid())
    result = AttentionPredictions(Model(), 'edgegeo')(graph)
    torch.testing.assert_close(result['masks'], graph['scores'].sigmoid())
