import pytest
import torch
from hepattn.models.attention import Attention
from ml_tracking.experiments.colliderml.graph_attention import (
    GRAPH,
    EdgeAttention,
    GraphEncoder,
    attention_edges,
    contiguous_mask_sdpa,
)
from ml_tracking.experiments.colliderml.graph_data import adapt_graph
from ml_tracking.experiments.colliderml.paper_model import build_model


def test_sparse_attention_matches_dense_outputs_and_gradients():
    torch.manual_seed(42)
    dense = Attention(16, num_heads=4)
    sparse = EdgeAttention.from_upstream(dense)
    edges = attention_edges(torch.tensor([[0, 1, 1, 2, 3, 3], [1, 2, 2, 3, 4, 5]]), 7)
    mask = torch.zeros((7, 7), dtype=torch.bool)
    mask[edges[0], edges[1]] = True
    x = torch.randn(1, 7, 16, requires_grad=True)
    y = x.detach().clone().requires_grad_()
    a = dense(x, attn_mask=mask)
    b = sparse(y, edge_index=edges)
    torch.testing.assert_close(a, b, atol=2e-6, rtol=2e-5)
    a.square().sum().backward()
    b.square().sum().backward()
    torch.testing.assert_close(x.grad, y.grad, atol=3e-6, rtol=3e-5)
    for left, right in zip(dense.parameters(), sparse.parameters(), strict=False):
        torch.testing.assert_close(left.grad, right.grad, atol=5e-6, rtol=3e-5)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires a CUDA GPU")
def test_bf16_sparse_attention_matches_gpu_sdpa():
    torch.manual_seed(123)
    dense = Attention(64, num_heads=4).cuda()
    sparse = EdgeAttention.from_upstream(dense.cpu()).cuda()
    dense = dense.cuda()
    edges = attention_edges(torch.randint(0, 128, (2, 1024), device="cuda"), 128)
    mask = torch.zeros((128, 128), device="cuda", dtype=torch.bool)
    mask[edges[0], edges[1]] = True
    x = torch.randn(1, 128, 64, device="cuda", requires_grad=True)
    y = x.detach().clone().requires_grad_()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        a = dense(x, attn_mask=mask)
        b = sparse(y, edge_index=edges)
    torch.testing.assert_close(a, b, atol=0.004, rtol=0.02)
    a.float().square().mean().backward()
    b.float().square().mean().backward()
    torch.testing.assert_close(x.grad, y.grad, atol=2e-6, rtol=0.04)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires a CUDA GPU")
def test_decoder_mask_layout_preserves_gpu_outputs_and_gradients():
    import torch.nn.functional as F
    from torch.nn.attention import SDPBackend, sdpa_kernel

    torch.manual_seed(777)
    q = torch.randn(1, 4, 33, 16, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    k = torch.randn(1, 4, 101, 16, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    v = torch.randn_like(k, requires_grad=True)
    q2, k2, v2 = [value.detach().clone().requires_grad_() for value in (q, k, v)]
    mask = (torch.rand(1, 1, 101, 33, device="cuda") > 0.4).transpose(-1, -2)
    assert mask.stride(-1) != 1
    with sdpa_kernel(SDPBackend.MATH):
        reference = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
    with sdpa_kernel(SDPBackend.EFFICIENT_ATTENTION):
        actual = contiguous_mask_sdpa(q2, k2, v2, attn_mask=mask)
    torch.testing.assert_close(reference, actual, atol=0.004, rtol=0.02)
    reference.float().square().mean().backward()
    actual.float().square().mean().backward()
    for a, b in zip((q, k, v), (q2, k2, v2), strict=False):
        torch.testing.assert_close(a.grad, b.grad, atol=4e-6, rtol=0.04)


def test_encoder_permutation_and_isolated_node():
    torch.manual_seed(7)
    encoder = GraphEncoder(num_layers=2, dim=16)
    x = torch.randn(1, 7, 16)
    phi = torch.randn(1, 7)
    edges = torch.tensor([[0, 1, 2, 3, 4], [1, 2, 3, 4, 5]])
    token = GRAPH.set(edges)
    try:
        original = encoder(x, x_sort_value=phi)
    finally:
        GRAPH.reset(token)
    permutation = torch.tensor([3, 0, 5, 2, 6, 4, 1])
    token = GRAPH.set(permutation.argsort()[edges])
    try:
        changed = encoder(x[:, permutation], x_sort_value=phi[:, permutation])
    finally:
        GRAPH.reset(token)
    torch.testing.assert_close(original[:, permutation], changed)


def example_graph():
    n = 7
    return {
        "event_id": "15",
        "hit_id": torch.arange(100, 100 + n),
        "hit_x": torch.linspace(20, 100, n),
        "hit_y": torch.linspace(-2, 10, n),
        "hit_z": torch.linspace(-50, 80, n),
        "hit_phi": torch.linspace(-0.2, 0.2, n),
        "edge_index": torch.tensor([[0, 1, 2, 3, 4, 5], [1, 2, 3, 4, 5, 6]]),
        "track_edges": torch.tensor([[0, 1, 2, 4, 5], [1, 2, 3, 5, 6]]),
        "track_particle_id": torch.tensor([10, 10, 10, 20, 20]),
        "track_particle_pt": torch.full((5,), 2.0),
        "track_particle_eta": torch.zeros(5),
        "track_particle_nhits": torch.tensor([4, 4, 4, 3, 3]),
        "track_particle_primary": torch.ones(5, dtype=torch.bool),
        "track_particle_pdg_id": torch.full((5,), 211),
        "track_particle_radius": torch.zeros(5),
    }


def test_truth_and_original_hit_mapping_survive_filtering():
    graph = example_graph()
    retained = torch.tensor([6, 4, 5, 1])
    inputs, targets = adapt_graph(graph, num_queries=4, keep_ids=retained, truth_scope="acorn_training")
    assert inputs["sihit_original_hit_id"].tolist() == [[106, 104, 105, 101]]
    assert targets["particle_id"][0, 0] == 20
    assert targets["particle_sihit_valid"][0, 0].tolist() == [True, True, True, False]
    assert targets["raw_selected_particles"].item() == 2
    assert targets["num_selected_particles"].item() == 1
    assert inputs["graph_edge_index"].tolist() == [[1, 2], [2, 0]]


def test_tiny_paper_model_forward_loss_and_writer_probabilities():
    torch.manual_seed(3)
    inputs, targets = adapt_graph(example_graph(), num_queries=4, truth_scope="acorn_training")
    for mode in ("vanilla", "hybrid"):
        model = build_model(
            mode=mode,
            num_queries=4,
            dim=32,
            encoder_layers=2,
            decoder_layers=2,
            window_size=4,
            backend="torch",
            checkpoint_encoder=True,
        )
        outputs = model(inputs)
        losses, _ = model.loss(outputs, targets)
        total = sum(value for layer in losses.values() for task in layer.values() for value in task.values())
        assert torch.isfinite(total)
        total.backward()
        assert any(parameter.grad is not None for parameter in model.parameters())
        predictions = model.predict(outputs)["final"]
        assert predictions["flow_valid"]["flow_valid_prob"].shape == (1, 4)
        assert predictions["flow_sihit_assignment"]["flow_sihit_valid_prob"].shape == (1, 4, 7)


def test_memory_checkpoints_preserve_outputs_losses_and_gradients():
    inputs, targets = adapt_graph(example_graph(), num_queries=4, truth_scope="acorn_training")
    kwargs = dict(
        num_queries=4,
        dim=32,
        encoder_layers=2,
        decoder_layers=2,
        window_size=4,
        backend="torch",
        checkpoint_encoder=False,
    )
    torch.manual_seed(99)
    reference = build_model(
        **kwargs,
        checkpoint_decoder=False,
        checkpoint_losses=False,
        contiguous_decoder_masks=False,
        unified_single_input=False,
    )
    torch.manual_seed(99)
    checkpointed = build_model(**kwargs, checkpoint_decoder=True, checkpoint_losses=True)
    assert reference.state_dict().keys() == checkpointed.state_dict().keys()
    for key, value in reference.state_dict().items():
        torch.testing.assert_close(value, checkpointed.state_dict()[key], rtol=0, atol=0)
    left, right = reference(inputs), checkpointed(inputs)
    torch.testing.assert_close(left, right)
    a, _ = reference.loss(left, targets)
    b, _ = checkpointed.loss(right, targets)
    total_a = sum(v for layer in a.values() for task in layer.values() for v in task.values())
    total_b = sum(v for layer in b.values() for task in layer.values() for v in task.values())
    torch.testing.assert_close(total_a, total_b)
    total_a.backward()
    total_b.backward()
    for x, y in zip(reference.parameters(), checkpointed.parameters(), strict=False):
        if x.grad is not None or y.grad is not None:
            torch.testing.assert_close(x.grad, y.grad, atol=2e-5, rtol=2e-4)
