"""Memory optimizations must preserve the pinned model's outputs and gradients."""

import pytest
import torch
from ml_tracking.experiments.colliderml.graph_data import adapt_graph, materialize_masks
from ml_tracking.experiments.colliderml.paper_model import build_model


def fixture(**kwargs):
    n = 12
    graph = {
        "event_id": "11",
        "hit_id": torch.arange(n),
        "hit_x": torch.linspace(30, 130, n),
        "hit_y": torch.linspace(-5, 15, n),
        "hit_z": torch.linspace(-70, 100, n),
        "hit_phi": torch.linspace(-0.2, 0.3, n),
        "edge_index": torch.stack([torch.arange(n - 1), torch.arange(1, n)]),
        "track_edges": torch.tensor([[0, 1, 2, 3, 4, 6, 7, 8, 9, 10], [1, 2, 3, 4, 5, 7, 8, 9, 10, 11]]),
        "track_particle_id": torch.tensor([10] * 5 + [20] * 5),
        "track_particle_pt": torch.full((10,), 2.0),
        "track_particle_eta": torch.zeros(10),
        "track_particle_nhits": torch.full((10,), 6),
        "track_particle_primary": torch.ones(10, dtype=torch.bool),
        "track_particle_pdg_id": torch.full((10,), 211),
        "track_particle_radius": torch.zeros(10),
    }
    return adapt_graph(graph, num_queries=4, truth_scope="standard", **kwargs)


def flatten(value, prefix=""):
    out = {}
    for key, item in value.items():
        if isinstance(item, dict):
            out.update(flatten(item, prefix + key + "/"))
        elif isinstance(item, torch.Tensor):
            out[prefix + key] = item
    return out


@pytest.mark.parametrize("mode", ["vanilla", "hybrid"])
def test_checkpointing_preserves_model_and_loss(mode, monkeypatch):
    from ml_tracking.experiments.colliderml import sparse_cost

    original_cost = sparse_cost.sparse_mask_costs
    calls = []

    def observed_cost(*args, **kwargs):
        calls.append(True)
        return original_cost(*args, **kwargs)

    monkeypatch.setattr(sparse_cost, "sparse_mask_costs", observed_cost)
    common = dict(mode=mode, num_queries=4, dim=32, encoder_layers=2, decoder_layers=2, window_size=4, backend="torch")
    torch.manual_seed(99)
    reference = build_model(
        **common,
        checkpoint_encoder=False,
        checkpoint_decoder=False,
        checkpoint_losses=False,
        contiguous_decoder_masks=False,
        unified_single_input=False,
    )
    torch.manual_seed(99)
    optimized = build_model(
        **common,
        checkpoint_encoder=True,
        checkpoint_decoder=True,
        checkpoint_losses=True,
        contiguous_decoder_masks=True,
        unified_single_input=True,
        sparse_matching_costs=True,
    )
    parameters_a = list(reference.parameters())
    parameters_b = list(optimized.parameters())
    assert len(parameters_a) == len(parameters_b)
    for a, b in zip(parameters_a, parameters_b, strict=False):
        torch.testing.assert_close(a, b, rtol=0, atol=0)
    inputs, targets = fixture()
    outputs_a, outputs_b = reference(inputs), optimized(inputs)
    tensors_a, tensors_b = flatten(outputs_a), flatten(outputs_b)
    assert tensors_a.keys() == tensors_b.keys()
    for name in tensors_a:
        torch.testing.assert_close(tensors_a[name], tensors_b[name], atol=1e-6, rtol=1e-5)
    losses_a, _ = reference.loss(outputs_a, targets)
    losses_b, _ = optimized.loss(outputs_b, targets)
    assert calls, "The optimized task must actually evaluate sparse matching costs."
    loss_a = sum(flatten(losses_a).values())
    loss_b = sum(flatten(losses_b).values())
    torch.testing.assert_close(loss_a, loss_b)
    loss_a.backward()
    loss_b.backward()
    for a, b in zip(parameters_a, parameters_b, strict=False):
        assert (a.grad is None) == (b.grad is None)
        if a.grad is not None:
            torch.testing.assert_close(a.grad, b.grad, atol=1e-5, rtol=1e-4)


@pytest.mark.parametrize("max_hits", [None, 1, 7])
def test_compact_truth_preserves_masks(max_hits):
    _, dense = fixture(max_hits=max_hits)
    _, compact = fixture(max_hits=max_hits, sparse_masks=True)
    restored = materialize_masks(compact)
    assert restored.keys() == dense.keys()
    for key in dense:
        torch.testing.assert_close(restored[key], dense[key], atol=0, rtol=0)
