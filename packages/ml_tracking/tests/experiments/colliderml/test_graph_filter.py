"""Edge-aware graph hit filter: builds, trains a step on CPU, uses the graph, and round-trips a checkpoint."""

import pytest
import torch
from ml_tracking.experiments.colliderml.graph_data import FEATURES
from ml_tracking.experiments.colliderml.paper_model import GraphAwareHitFilter, build_filter, filter_from_checkpoint
from ml_tracking.experiments.colliderml.relational_encoder import RelationalEncoder


def event(hits=40, edges=60, seed=0):
    generator = torch.Generator().manual_seed(seed)
    inputs = {f'sihit_{name}': torch.randn(1, hits, generator=generator) for name in FEATURES}
    inputs['sihit_r'] = inputs['sihit_r'].abs() + 0.5
    inputs['sihit_valid'] = torch.ones(1, hits, dtype=torch.bool)
    inputs['graph_edge_index'] = torch.randint(0, hits, (2, edges), generator=generator)
    targets = {
        'sihit_on_valid_particle': torch.rand(1, hits, generator=generator) < 0.3,
        'sihit_valid': inputs['sihit_valid'],
    }
    return inputs, targets


def logits(model, inputs):
    return model(inputs)['final']['hit_filter']['sihit_logit']


def test_graph_filter_trains_and_reads_the_graph():
    torch.manual_seed(0)
    model = build_filter(checkpoint_encoder=False, encoder='edgegeo').train()
    assert isinstance(model, GraphAwareHitFilter) and isinstance(model.encoder, RelationalEncoder)
    inputs, targets = event()
    losses, _ = model.loss(model(inputs), targets)
    loss = sum(value for task in losses['final'].values() for value in task.values())
    assert torch.isfinite(loss)
    loss.backward()
    edge_grads = [p.grad for name, p in model.encoder.named_parameters() if 'updates' in name]
    assert edge_grads and any(g is not None and g.abs().sum() > 0 for g in edge_grads)
    model.eval()
    with torch.no_grad():
        base = logits(model, inputs)
        rewired = dict(inputs, graph_edge_index=inputs['graph_edge_index'].flip(1)[:, :10])
        assert not torch.allclose(base, logits(model, rewired))


def test_graph_filter_requires_a_graph():
    model = build_filter(checkpoint_encoder=False, encoder='edgegeo').eval()
    inputs, _ = event()
    inputs.pop('graph_edge_index')
    with pytest.raises(ValueError, match='graph'):
        model(inputs)


def test_checkpoint_round_trip_keeps_encoder():
    torch.manual_seed(1)
    model = build_filter(checkpoint_encoder=True, encoder='edgegeo').eval()
    state = {'config': {'window_size': 1024, 'encoder': 'edgegeo'}, 'model': model.state_dict()}
    restored = filter_from_checkpoint(state).eval()
    inputs, _ = event(seed=2)
    with torch.no_grad():
        torch.testing.assert_close(logits(restored, inputs), logits(model, inputs))


def test_window_filter_unchanged_by_default():
    window = build_filter(checkpoint_encoder=True)
    assert type(window).__name__ == 'HitFilter'
    assert filter_from_checkpoint({'config': {'window_size': 1024}, 'model': window.state_dict()}) is not None
