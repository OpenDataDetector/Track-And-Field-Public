"""CPU unit tests for the ported round-3 encoder arms: dyn_knn (blocks.dynamic_knn) and head_windows (blocks.flex_headwin)."""

import math
from pathlib import Path

import pytest
import torch
from ml_tracking.experiments.colliderml import geometric_flex, inference_compile
from ml_tracking.experiments.colliderml.geometric_flex import BLOCK, PAD_ETA, geometric_order
from ml_tracking.experiments.colliderml.graph_attention import GRAPH, HIT_COORDINATES, attention_edges
from ml_tracking.experiments.colliderml.paper_model import build_model, encoder_mask_arguments
from ml_tracking.experiments.colliderml.pilot.infer import checkpoint as infer_checkpoint
from ml_tracking.experiments.colliderml.pilot.train.lightning_fresh import build_tracker
from ml_tracking.experiments.colliderml.pilot.train.optimizer import parameter_groups
from ml_tracking.experiments.colliderml.pu0 import building_blocks, encoder_blocks
from ml_tracking.experiments.colliderml.repair_model import configure_repair
from test_pu0_building_blocks import event, total  # same directory (pytest prepend import mode)
from torch.nn.attention.flex_attention import flex_attention

DYN_KNN_BLOCK = {'dynamic_knn': {'k': 16, 'every': 2}}
HEAD_WIN_BLOCK = {'flex_headwin': {'heads': 4, 'phi_scale': 0.5, 'eta_scale': 2.0}}

EDGEGEO_REPAIR = {
    'normalize_focal': True,
    'safe_reductions': True,
    'null_mask_weight': 5.0,
    'chunked_mask_loss': 64,
    'relational_encoder': {
        'variant': 'edge',
        'edge_dim': 16,
        'relative_geometry': True,
        'persistent_edge_state': False,
    },
}

FLEXGEO_REPAIR = {
    'normalize_focal': True,
    'safe_reductions': True,
    'null_mask_weight': 5.0,
    'chunked_mask_loss': 64,
    'geometric_flex': {
        'dphi': 0.15,
        'deta': 0.3,
        'bands': 32,
        'rotary': True,
    },
}


@pytest.fixture(autouse=True)
def eager_flex(monkeypatch):
    from ml_tracking.experiments.colliderml import graph_attention

    torch._dynamo.reset()
    monkeypatch.setattr(geometric_flex, 'compiled_flex', flex_attention)
    # Eager CPU flex_attention inside activation checkpointing trips PyTorch's CPU device-state check.
    monkeypatch.setattr(graph_attention.CheckpointLayer, 'forward', lambda self, x, **kwargs: self.layer(x, **kwargs))


def edgegeo_config(blocks=None, seed=42, encoder_layers=4):
    cfg = {
        'seed': seed,
        'mode': 'hybrid',
        'sparse_matching_costs': True,
        'assignment_solver': 'scipy',
        'encoder_mask': {'kind': 'graph', 'hops': 1},
        'cache_config': {'queries': 8},
        'dim': 64,
        'encoder_layers': encoder_layers,
        'decoder_layers': 2,
        'repair': EDGEGEO_REPAIR,
    }
    if blocks is not None:
        cfg['blocks'] = blocks
    return cfg


def flexgeo_config(blocks=None, seed=42):
    cfg = {
        'seed': seed,
        'mode': 'vanilla',
        'sparse_matching_costs': True,
        'assignment_solver': 'scipy',
        'encoder_mask': {'kind': 'window', 'size': 512},
        'cache_config': {'queries': 8},
        'dim': 256,
        'encoder_layers': 2,
        'decoder_layers': 2,
        'repair': FLEXGEO_REPAIR,
    }
    if blocks is not None:
        cfg['blocks'] = blocks
    return cfg


def flex_tracker_cpu(blocks=None, seed=42):
    torch.manual_seed(seed)
    model = build_model(
        mode='vanilla',
        num_queries=8,
        dim=256,
        encoder_layers=2,
        decoder_layers=1,
        backend='torch',
        **encoder_mask_arguments({'kind': 'window', 'size': 512}, 'vanilla'),
    )
    configure_repair(model, FLEXGEO_REPAIR)
    building_blocks.apply(model, blocks, seed)
    return model


def sorted_hits(n, seed):
    generator = torch.Generator().manual_seed(seed)
    phi = (torch.rand(n - 7, generator=generator) * 2 - 1) * math.pi
    eta = torch.randn(n - 7, generator=generator) * 1.5
    order = geometric_order(phi, eta, 8)
    return torch.cat([phi[order], phi.new_zeros(7)]), torch.cat([eta[order], eta.new_full((7,), PAD_ETA)])


def test_default_plan_paths_untouched():
    inputs, targets = event(0)
    eg = build_tracker(edgegeo_config())
    assert 'forward' not in eg.encoder.__dict__
    assert not hasattr(eg, 'encoder_block_options')
    eg_out = eg(inputs)
    eg_loss = total(eg.loss(eg_out, targets)[0])
    assert torch.isfinite(eg_loss)

    fg = build_tracker(flexgeo_config())
    assert not hasattr(fg.encoder, '_head_windows')
    assert not hasattr(fg, 'encoder_block_options')
    fg_out = fg(inputs)
    fg_loss = total(fg.loss(fg_out, targets)[0])
    assert torch.isfinite(fg_loss)


def test_dyn_knn_forward_backward_and_knn_union():
    inputs, targets = event(1)
    control = build_tracker(edgegeo_config(blocks=None, encoder_layers=4))
    arm = build_tracker(edgegeo_config(blocks=DYN_KNN_BLOCK, encoder_layers=4))

    # Zero new parameters; identical initial weights and locked optimizer parameter groups.
    assert building_blocks.shared_parameter_sha256(arm) == building_blocks.shared_parameter_sha256(control)
    assert [len(g['params']) for g in parameter_groups(arm, {'weight_decay': 1.0, 'decay': 'blocks'})] == [
        len(g['params']) for g in parameter_groups(control, {'weight_decay': 1.0, 'decay': 'blocks'})
    ]

    # Record edge counts seen by each encoder layer block.
    seen_edges = []
    orig_block = arm.encoder.block

    def spy_block(index, x, state, edges, geometry=None):
        seen_edges.append((index, edges.shape[1]))
        return orig_block(index, x, state, edges, geometry=geometry)

    arm.encoder.block = spy_block

    arm.train()
    outputs = arm(inputs)
    losses, _ = arm.loss(outputs, targets)
    loss = total(losses)
    assert torch.isfinite(loss)
    assert all(
        torch.isfinite(t).all()
        for t in (
            outputs['final']['flow_valid']['flow_logit'],
            outputs['final']['flow_sihit_assignment']['flow_sihit_logit'],
        )
    )

    # Layers 0 and 1 use the module-map 1-hop graph; layer 2 (every=2) unites k=16 nearest hidden neighbours.
    base_edge_count = attention_edges(inputs['graph_edge_index'], inputs['sihit_x'].shape[1]).shape[1]
    assert seen_edges[0] == (0, base_edge_count)
    assert seen_edges[1] == (1, base_edge_count)
    assert seen_edges[2][0] == 2 and seen_edges[2][1] > base_edge_count
    assert seen_edges[3] == (3, seen_edges[2][1])

    control.train()
    control_loss = total(control.loss(control(inputs), targets)[0])
    assert not torch.equal(loss, control_loss)

    loss.backward()
    for prefix in ('encoder.geometry_projections.0.', 'encoder.updates.0.', 'encoder.layers.0.', 'decoder.'):
        grads = [p.grad for n, p in arm.named_parameters() if n.startswith(prefix)]
        assert grads and all(g is not None and torch.isfinite(g).all() for g in grads), prefix
        assert any(bool(g.abs().sum() > 0) for g in grads), prefix

    # Eval forward (uncheckpointed branch) also produces finite outputs.
    arm.eval()
    with torch.no_grad():
        eval_out = arm(inputs)
    assert torch.isfinite(eval_out['final']['flow_sihit_assignment']['flow_sihit_logit']).all()


def test_dyn_knn_disabled_reproduces_control_and_validation_checks():
    inputs, targets = event(2)
    control = build_tracker(edgegeo_config(blocks=None))
    disabled = build_tracker(edgegeo_config(blocks={'dynamic_knn': {'k': 16, 'every': 2, 'enabled': False}}))
    assert 'forward' not in disabled.encoder.__dict__
    control.eval()
    disabled.eval()
    with torch.no_grad():
        out_c = control(inputs)
        out_d = disabled(inputs)
    torch.testing.assert_close(
        out_d['final']['flow_sihit_assignment']['flow_sihit_logit'],
        out_c['final']['flow_sihit_assignment']['flow_sihit_logit'],
        rtol=0,
        atol=0,
    )
    torch.testing.assert_close(
        total(disabled.loss(out_d, targets)[0]), total(control.loss(out_c, targets)[0]), rtol=0, atol=0
    )

    # Rejects incompatible encoders or invalid parameters.
    with pytest.raises(ValueError, match='dynamic_knn needs the EdgeGeo'):
        build_tracker(flexgeo_config(blocks=DYN_KNN_BLOCK))
    bad_persist = edgegeo_config(blocks=DYN_KNN_BLOCK)
    bad_persist['repair'] = {
        **EDGEGEO_REPAIR,
        'relational_encoder': {
            **EDGEGEO_REPAIR['relational_encoder'],
            'persistent_edge_state': True,
        },
    }
    with pytest.raises(ValueError, match='dynamic_knn needs the EdgeGeo'):
        build_tracker(bad_persist)
    with pytest.raises(ValueError, match='k >= 1'):
        build_tracker(edgegeo_config(blocks={'dynamic_knn': {'k': 0, 'every': 2}}))


def test_head_windows_forward_backward_and_dense_equivalence():
    inputs, targets = event(0)
    control = build_tracker(flexgeo_config(blocks=None))
    arm = build_tracker(flexgeo_config(blocks=HEAD_WIN_BLOCK))

    assert building_blocks.shared_parameter_sha256(arm) == building_blocks.shared_parameter_sha256(control)
    assert arm.encoder._head_windows and arm.encoder._inference_mask is not None

    arm.train()
    outputs = arm(inputs)
    losses, _ = arm.loss(outputs, targets)
    loss = total(losses)
    assert torch.isfinite(loss)
    assert all(
        torch.isfinite(t).all()
        for t in (
            outputs['final']['flow_valid']['flow_logit'],
            outputs['final']['flow_sihit_assignment']['flow_sihit_logit'],
        )
    )

    control.train()
    control_loss = total(control.loss(control(inputs), targets)[0])
    assert not torch.equal(loss, control_loss)

    loss.backward()
    for prefix in ('encoder.layers.0.', 'decoder.'):
        grads = [p.grad for n, p in arm.named_parameters() if n.startswith(prefix)]
        assert grads and all(g is not None and torch.isfinite(g).all() for g in grads), prefix
        assert any(bool(g.abs().sum() > 0) for g in grads), prefix

    # Dense SDPA equivalence for head_window_block_mask with distinct per-head (phi, eta) cuts.
    n = 2 * BLOCK
    phi, eta = sorted_hits(n, 3)
    phi_cut = torch.tensor([0.4, 0.4, 0.2, 0.2])
    eta_cut = torch.tensor([0.5, 0.5, 1.0, 1.0])
    generator = torch.Generator().manual_seed(2)
    q, k, v = (torch.randn(1, 4, n, 8, generator=generator) for _ in range(3))
    sparse = flex_attention(q, k, v, block_mask=encoder_blocks.head_window_block_mask(phi, eta, phi_cut, eta_cut))
    real = slice(0, n - 7)
    d = encoder_blocks._wrapped(phi[real, None] - phi[None, real]).abs()
    e = (eta[real, None] - eta[None, real]).abs()
    mask = (d[None] < phi_cut[:, None, None]) & (e[None] < eta_cut[:, None, None])
    dense = torch.nn.functional.scaled_dot_product_attention(
        q[:, :, real], k[:, :, real], v[:, :, real], attn_mask=mask[None]
    )
    torch.testing.assert_close(sparse[:, :, real], dense, atol=1e-5, rtol=1e-5)


def test_head_windows_disabled_and_validation_checks():
    inputs, targets = event(3)
    control = flex_tracker_cpu(None)
    disabled = flex_tracker_cpu({'flex_headwin': {'heads': 4, 'phi_scale': 0.5, 'eta_scale': 2.0, 'enabled': False}})
    assert not hasattr(disabled.encoder, '_head_windows')
    control.eval()
    disabled.eval()
    with torch.no_grad():
        out_c = control(inputs)
        out_d = disabled(inputs)
    torch.testing.assert_close(
        out_d['final']['flow_sihit_assignment']['flow_sihit_logit'],
        out_c['final']['flow_sihit_assignment']['flow_sihit_logit'],
        rtol=0,
        atol=0,
    )
    torch.testing.assert_close(
        total(disabled.loss(out_d, targets)[0]), total(control.loss(out_c, targets)[0]), rtol=0, atol=0
    )

    # Rejects non-FlexGeo encoders (even when disabled), overridden inference masks, and out-of-range parameters.
    with pytest.raises(ValueError, match='geometric flex encoder'):
        build_tracker(edgegeo_config(blocks=HEAD_WIN_BLOCK))
    with pytest.raises(ValueError, match='geometric flex encoder'):
        build_tracker(edgegeo_config(blocks={'flex_headwin': {'enabled': False}}))
    with pytest.raises(ValueError, match='0 <= heads <= 8'):
        flex_tracker_cpu({'flex_headwin': {'heads': 9}})
    with pytest.raises(ValueError, match='different encoders'):
        building_blocks.apply(flex_tracker_cpu(None), {**DYN_KNN_BLOCK, **HEAD_WIN_BLOCK}, 42)

    # Compilation preparation keeps the head-window mask (the training code refused to run such a model instead).
    windows, prepared = flex_tracker_cpu(HEAD_WIN_BLOCK), flex_tracker_cpu(HEAD_WIN_BLOCK)
    windows.eval()
    prepared.eval()
    inference_compile.prepare_compilation(prepared, eager_topology=True)
    with torch.no_grad():
        expected, out = windows(inputs), prepared(inputs)
    torch.testing.assert_close(
        out['final']['flow_sihit_assignment']['flow_sihit_logit'],
        expected['final']['flow_sihit_assignment']['flow_sihit_logit'],
        rtol=0,
        atol=0,
    )
    assert not torch.equal(
        expected['final']['flow_sihit_assignment']['flow_sihit_logit'],
        out_c['final']['flow_sihit_assignment']['flow_sihit_logit'],
    )


def test_encoders_standalone_forward_finite_and_gradients():
    inputs, _ = event(5)
    hits = inputs['sihit_x'].shape[1]
    coords = torch.stack([inputs['sihit_r'][0], inputs['sihit_phi'][0], inputs['sihit_z'][0]], dim=-1)[None]

    # Standalone EdgeGeo RelationalEncoder with dynamic_knn
    eg = build_tracker(edgegeo_config(blocks={'dynamic_knn': {'k': 6, 'every': 2}}, encoder_layers=4))
    eg.train()
    x_eg = torch.randn(1, hits, 64, requires_grad=True)
    g_tok = GRAPH.set(inputs['graph_edge_index'])
    c_tok = HIT_COORDINATES.set(coords)
    try:
        out_eg = eg.encoder(x_eg)
    finally:
        HIT_COORDINATES.reset(c_tok)
        GRAPH.reset(g_tok)
    assert out_eg.shape == (1, hits, 64) and torch.isfinite(out_eg).all()
    out_eg.square().mean().backward()
    assert x_eg.grad is not None and torch.isfinite(x_eg.grad).all() and bool(x_eg.grad.abs().sum() > 0)
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in eg.encoder.parameters())

    # Standalone FlexGeo GeometricFlexEncoder with flex_headwin
    fg = build_tracker(flexgeo_config(blocks=HEAD_WIN_BLOCK))
    fg.train()
    x_fg = torch.randn(1, hits, 256, requires_grad=True)
    c_tok = HIT_COORDINATES.set(coords)
    try:
        out_fg = fg.encoder(x_fg)
    finally:
        HIT_COORDINATES.reset(c_tok)
    assert out_fg.shape == (1, hits, 256) and torch.isfinite(out_fg).all()
    out_fg.square().mean().backward()
    assert x_fg.grad is not None and torch.isfinite(x_fg.grad).all() and bool(x_fg.grad.abs().sum() > 0)
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in fg.encoder.parameters())


def test_checkpoint_loader_restores_encoder_blocks(monkeypatch):
    inputs, _ = event(4)
    for cfg in (
        {**edgegeo_config(blocks=DYN_KNN_BLOCK), 'backend': 'torch', 'contiguous_decoder_masks': False},
        {**flexgeo_config(blocks=HEAD_WIN_BLOCK), 'backend': 'torch', 'contiguous_decoder_masks': False},
    ):
        trained = build_tracker(cfg).eval()
        weights = {k: v.clone() for k, v in trained.state_dict().items()}
        monkeypatch.setattr(
            infer_checkpoint,
            'read_checkpoint',
            lambda _ckpt, _cfg=cfg, _w=weights: {'config': _cfg, 'step': 120, 'weights': _w},
        )
        loaded, loaded_cfg, step = infer_checkpoint.load_model(Path('synthetic.ckpt'), 'cpu')
        assert step == 120 and loaded_cfg['blocks'] == cfg['blocks']
        with torch.no_grad():
            expected = trained(inputs)['final']['flow_sihit_assignment']['flow_sihit_logit']
            actual = loaded(inputs)['final']['flow_sihit_assignment']['flow_sihit_logit']
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
