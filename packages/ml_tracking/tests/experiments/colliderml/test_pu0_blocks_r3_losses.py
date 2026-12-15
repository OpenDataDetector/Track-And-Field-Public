"""CPU unit tests for the five ported PU0 ablation loss arms:
ignore_nontarget, infonce (HEPTv2 paper form), hinge, oc_aux, and influencer_aux."""

import math
from pathlib import Path

import pytest
import torch
from lion_pytorch import Lion
from ml_tracking.experiments.colliderml.audited_losses import chunked_mask_losses
from ml_tracking.experiments.colliderml.paper_model import build_model
from ml_tracking.experiments.colliderml.pilot.train import lightning_fresh
from ml_tracking.experiments.colliderml.pilot.train.lightning_fresh import build_tracker
from ml_tracking.experiments.colliderml.pilot.train.loop import aggregate
from ml_tracking.experiments.colliderml.pilot.train.optimizer import parameter_groups
from ml_tracking.experiments.colliderml.pu0 import blocks_r3, building_blocks
from ml_tracking.experiments.colliderml.repair_model import configure_repair


def build_optimizer(model, config):
    """Lion over the plan's parameter groups, as PilotTracker.configure_optimizers builds it."""
    return Lion(parameter_groups(model, config.get('optimizer')), lr=1e-5, weight_decay=1e-5)


REPAIR = {
    'normalize_focal': True,
    'safe_reductions': True,
    'null_mask_weight': 5.0,
    'chunked_mask_loss': 4,
    'parallel_matching': 3,
    'relational_encoder': {
        'variant': 'edge',
        'edge_dim': 8,
        'relative_geometry': True,
        'persistent_edge_state': False,
    },
}
LOCKED_OPTIMIZER = {'weight_decay': 1.0, 'decay': 'blocks'}
QUERIES, TARGETS, PER_TARGET, NOISE = 8, 3, 6, 12

# Exact plan `"blocks"` fragments (with placeholder positive weights for CPU unit tests; campaign weights use
# Protocol Section 2.1 Convention 3 calibration on seed 901).
PLAN_ARMS = {
    'ignore_nontarget': {'ignore_nontarget': {}},
    'infonce': {'infonce': {'weight': 2.8, 'dim': 32, 'tau': 0.1, 'negatives': 256, 'form': 'paper'}},
    'hinge': {'hinge': {'weight': 19.715, 'dim': 32, 'radius': 1.0, 'negatives': 256}},
    'oc_aux': {'oc_aux': {'weight': 3.182, 'dim': 8, 'q_min': 0.1, 'noise_weight': 1.0}},
    'influencer_aux': {'influencer_aux': {'weight': 18.688, 'dim': 12, 'margin': 1.0, 'negatives': 256}},
}


def synthetic_event(seed=0):
    generator = torch.Generator().manual_seed(seed)
    hits = TARGETS * PER_TARGET + NOISE
    owner = torch.cat([torch.arange(TARGETS).repeat_interleave(PER_TARGET), torch.full((NOISE,), -1)])
    phi0 = torch.rand(TARGETS + 1, generator=generator) * 2 * math.pi - math.pi
    phi = torch.where(owner >= 0, phi0[owner.clamp_min(0)], torch.rand(hits, generator=generator) * 6 - 3)
    phi = phi + 0.01 * torch.randn(hits, generator=generator)
    r = torch.cat(
        [
            torch.arange(1, PER_TARGET + 1).repeat(TARGETS).float() * 0.3,
            torch.rand(NOISE, generator=generator) + 0.3,
        ]
    )
    z = torch.randn(hits, generator=generator) * 0.3
    x, y = r * phi.cos(), r * phi.sin()
    eta = torch.asinh(z / r)
    inputs = {
        f'sihit_{name}': value[None]
        for name, value in dict(
            x=x, y=y, z=z, r=r, eta=eta, phi=phi, u=x / r**2, v=y / r**2, s=torch.ones(hits)
        ).items()
    }
    inputs['sihit_valid'] = torch.ones((1, hits), dtype=torch.bool)
    edges = [(i, i + 1) for t in range(TARGETS) for i in range(t * PER_TARGET, (t + 1) * PER_TARGET - 1)]
    edges += [(TARGETS * PER_TARGET + i, i) for i in range(NOISE)]
    inputs['graph_edge_index'] = torch.tensor(edges).T
    masks = torch.zeros((1, QUERIES, hits), dtype=torch.bool)
    for t in range(TARGETS):
        masks[0, t, owner == t] = True
    valid = torch.zeros((1, QUERIES), dtype=torch.bool)
    valid[0, :TARGETS] = True
    targets = {
        'event_id': torch.tensor([7]),
        'sihit_valid': inputs['sihit_valid'],
        'particle_valid': valid,
        'particle_sihit_valid': masks,
        'particle_id': torch.arange(QUERIES)[None] + 100,
    }
    return inputs, targets


def cpu_tracker(blocks=None, seed=42):
    torch.manual_seed(seed)
    model = build_model(
        mode='hybrid',
        num_queries=QUERIES,
        dim=32,
        encoder_layers=2,
        decoder_layers=2,
        backend='torch',
        graph_hops=1,
        sparse_matching_costs=True,
        assignment_solver='lap1015_late',
    )
    configure_repair(model, REPAIR)
    building_blocks.apply(model, blocks, seed)
    return model


def forward_and_loss(model, inputs, targets, step=0):
    model.train()
    building_blocks.set_targets(model, targets, step)
    outputs = model(inputs)
    losses, matched = model.loss(outputs, targets)
    return outputs, losses, matched


def test_imports_resolve_to_work_package_code_copy():
    expected_src = Path(__file__).resolve().parents[3] / 'src'
    for module in (blocks_r3, building_blocks, lightning_fresh):
        assert Path(module.__file__).resolve().is_relative_to(expected_src), module.__file__


def test_default_plan_path_is_untouched():
    inputs, targets = synthetic_event()
    # Reference model without calling building_blocks.apply at all
    torch.manual_seed(42)
    raw = build_model(
        mode='hybrid',
        num_queries=QUERIES,
        dim=32,
        encoder_layers=2,
        decoder_layers=2,
        backend='torch',
        graph_hops=1,
        sparse_matching_costs=True,
        assignment_solver='lap1015_late',
    )
    configure_repair(raw, REPAIR)
    raw.train()
    raw_out = raw(inputs)
    raw_losses, _ = raw.loss(raw_out, targets)
    raw_total = aggregate(raw_losses)

    for empty_blocks in (None, {}):
        model = cpu_tracker(empty_blocks, seed=42)
        assert not hasattr(model, 'blocks')
        assert not hasattr(model, 'blocks_r3')
        assert len(model.encoder._forward_hooks) == 0
        assert model.loss.__func__.__code__ is raw.loss.__func__.__code__
        for raw_task, model_task in zip(raw.tasks, model.tasks, strict=True):
            assert model_task.loss.__func__.__code__ is raw_task.loss.__func__.__code__
        assert list(model.state_dict().keys()) == list(raw.state_dict().keys())
        for key, tensor in raw.state_dict().items():
            assert torch.equal(model.state_dict()[key], tensor), key
        out, losses, _ = forward_and_loss(model, inputs, targets)
        assert losses.keys() == raw_losses.keys()
        torch.testing.assert_close(aggregate(losses), raw_total, rtol=0, atol=0)
        torch.testing.assert_close(
            out['final']['flow_sihit_assignment']['flow_sihit_logit'],
            raw_out['final']['flow_sihit_assignment']['flow_sihit_logit'],
            rtol=0,
            atol=0,
        )


def test_shared_parameters_and_switched_off_blocks_match_default():
    inputs, targets = synthetic_event()
    control = cpu_tracker(None, seed=901)
    reference_sha = building_blocks.shared_parameter_sha256(control)
    _, control_losses, _ = forward_and_loss(control, inputs, targets)
    control_total = aggregate(control_losses)

    for name, blocks in PLAN_ARMS.items():
        active = cpu_tracker(blocks, seed=901)
        assert building_blocks.shared_parameter_sha256(active) == reference_sha, name

        off = {key: {**value, 'enabled': False} for key, value in blocks.items()}
        disabled = cpu_tracker(off, seed=901)
        assert building_blocks.shared_parameter_sha256(disabled) == reference_sha, name
        _, losses, _ = forward_and_loss(disabled, inputs, targets)
        assert losses.keys() == control_losses.keys(), name
        torch.testing.assert_close(aggregate(losses), control_total, rtol=0, atol=0)


@pytest.mark.parametrize('arm_name', list(PLAN_ARMS))
def test_each_ported_arm_is_finite_and_has_gradients(arm_name):
    inputs, targets = synthetic_event()
    _, control_losses, _ = forward_and_loss(cpu_tracker(None, seed=901), inputs, targets)

    model = cpu_tracker(PLAN_ARMS[arm_name], seed=901)
    optimizer = build_optimizer(model, {'optimizer': LOCKED_OPTIMIZER})
    outputs, losses, _ = forward_and_loss(model, inputs, targets, step=3)
    loss = aggregate(losses)
    assert torch.isfinite(loss), arm_name

    loss.backward()
    backbone_grads = [
        p.grad
        for n, p in model.named_parameters()
        if not n.startswith(('blocks.', 'blocks_r3.')) and p.grad is not None
    ]
    assert backbone_grads and all(torch.isfinite(g).all() for g in backbone_grads), arm_name
    assert any(bool(g.abs().sum() > 0) for g in backbone_grads), arm_name

    if arm_name == 'ignore_nontarget':
        assert 'aux' not in losses
        assert not torch.isclose(
            losses['final']['flow_sihit_assignment']['mask_focal'],
            control_losses['final']['flow_sihit_assignment']['mask_focal'],
        )
        # Protocol Convention 1: null_mask_focal and object_bce are unchanged at update 0
        torch.testing.assert_close(
            losses['final']['flow_sihit_assignment']['null_mask_focal'],
            control_losses['final']['flow_sihit_assignment']['null_mask_focal'],
            rtol=0,
            atol=0,
        )
        torch.testing.assert_close(
            losses['final']['flow_valid']['object_bce'],
            control_losses['final']['flow_valid']['object_bce'],
            rtol=0,
            atol=0,
        )
    else:
        assert arm_name in losses.get('aux', {}), arm_name
        aux_term = losses['aux'][arm_name][arm_name]
        assert torch.isfinite(aux_term) and float(aux_term.detach()) > 0.0, arm_name
        # At update 0, auxiliary heads do not alter the matched decoder outputs or matched losses
        for layer_key in control_losses:
            torch.testing.assert_close(
                aggregate({layer_key: losses[layer_key]}),
                aggregate({layer_key: control_losses[layer_key]}),
                rtol=0,
                atol=0,
            )
        head_module = model.blocks['infonce'] if arm_name == 'infonce' else model.blocks_r3[arm_name]
        head_grads = [p.grad for p in head_module.parameters()]
        assert all(g is not None and torch.isfinite(g).all() for g in head_grads), arm_name
        assert any(bool(g.abs().sum() > 0) for g in head_grads), arm_name

    # Verify a full Lion step under the locked parameter groups stays finite
    optimizer.step()
    assert all(torch.isfinite(p).all() for p in model.parameters()), arm_name
    assert outputs['final']['flow_valid']['flow_logit'].shape == (1, QUERIES)


def test_build_tracker_wiring_optimizer_groups_and_checkpoint_roundtrip():
    base_config = {
        'seed': 901,
        'mode': 'hybrid',
        'sparse_matching_costs': True,
        'assignment_solver': 'lap1015_late',
        'encoder_mask': {'kind': 'graph', 'hops': 1},
        'cache_config': {'queries': 16},
        'dim': 64,
        'encoder_layers': 2,
        'decoder_layers': 2,
        'repair': {**REPAIR, 'chunked_mask_loss': 64, 'parallel_matching': 9},
        'optimizer': LOCKED_OPTIMIZER,
    }
    default_model = build_tracker(base_config)
    default_sha = building_blocks.shared_parameter_sha256(default_model)
    default_decayed_count = len(parameter_groups(default_model, LOCKED_OPTIMIZER)[0]['params'])

    for name, blocks in PLAN_ARMS.items():
        config = {**base_config, 'blocks': blocks}
        model = build_tracker(config)
        assert building_blocks.shared_parameter_sha256(model) == default_sha, name

        groups = parameter_groups(model, LOCKED_OPTIMIZER)
        assert groups[0]['weight_decay'] == 1.0 and groups[1]['weight_decay'] == 0.0
        # Auxiliary 2-D weights live outside DECAY_SCOPES['blocks'] and remain undecayed
        assert len(groups[0]['params']) == default_decayed_count, name

        reloaded = build_tracker(config)
        reloaded.load_state_dict(model.state_dict(), strict=True)


def test_ignore_nontarget_matches_manual_slice_and_keeps_cost():
    generator = torch.Generator().manual_seed(3)
    logits = torch.randn(2, 6, 20, generator=generator)
    truth = torch.rand(2, 6, 20, generator=generator) < 0.3
    object_valid = torch.tensor([[1, 1, 1, 0, 0, 0], [1, 1, 1, 1, 0, 0]], dtype=torch.bool)
    hit_valid = torch.ones(2, 20, dtype=torch.bool)
    hit_valid[1, 15:] = False

    reference = chunked_mask_losses(logits, truth, object_valid, hit_valid, 1.0, 4)
    unflagged = blocks_r3.weighted_mask_losses(logits, truth, object_valid, hit_valid, 1.0, 4, ignore_nontarget=False)
    for key in reference:
        assert torch.equal(reference[key], unflagged[key]), key

    logits_1 = torch.randn(1, 3, 12, generator=generator)
    truth_1 = torch.zeros(1, 3, 12, dtype=torch.bool)
    truth_1[0, 0, :4] = True
    truth_1[0, 1, 4:8] = True
    valid_1 = torch.tensor([[True, True, False]])
    hits_1 = torch.ones(1, 12, dtype=torch.bool)
    full = blocks_r3.weighted_mask_losses(logits_1, truth_1, valid_1, hits_1)
    ignored = blocks_r3.weighted_mask_losses(logits_1, truth_1, valid_1, hits_1, ignore_nontarget=True)
    manual = blocks_r3.weighted_mask_losses(logits_1[..., :8], truth_1[..., :8], valid_1, hits_1[..., :8])
    assert not torch.isclose(full['mask_focal'], ignored['mask_focal'])
    torch.testing.assert_close(ignored['mask_focal'], manual['mask_focal'])
    torch.testing.assert_close(ignored['mask_dice'], manual['mask_dice'])

    # Matching cost on the mask task is untouched (Protocol Convention 1)
    inputs, targets = synthetic_event()
    control = cpu_tracker(None, seed=42)
    armed = cpu_tracker({'ignore_nontarget': {}}, seed=42)
    out_c = control(inputs)
    out_a = armed(inputs)
    task_c = next(t for t in control.tasks if t.name == 'flow_sihit_assignment')
    task_a = next(t for t in armed.tasks if t.name == 'flow_sihit_assignment')
    cost_c = task_c.cost(out_c['final']['flow_sihit_assignment'], targets)
    cost_a = task_a.cost(out_a['final']['flow_sihit_assignment'], targets)
    for key in cost_c:
        assert torch.equal(cost_c[key], cost_a[key]), key


def test_infonce_paper_form_matches_heptv2_reduction_and_differs_from_supcon():
    z = torch.tensor([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0], [math.cos(1.0), math.sin(1.0)]])
    targets = {
        'particle_sihit_valid': torch.tensor([[[1, 1, 1, 0]]], dtype=torch.bool),
        'particle_valid': torch.tensor([[True]]),
    }
    # Manual calculation across the 3 anchors (hits 0, 1, 2 of target 0) against 1 hard negative (hit 3)
    sim = z @ z.T
    manual_terms = []
    for anchor in (0, 1, 2):
        pos_idx = [j for j in (0, 1, 2) if j != anchor]
        pos = sim[anchor, pos_idx]
        neg = sim[anchor, [3]]
        manual_terms.append(torch.logsumexp(torch.cat([pos, neg]), 0) - torch.logsumexp(pos, 0))
    expected = torch.stack(manual_terms).mean()

    paper = building_blocks.infonce_loss(z[None], targets, tau=1.0, negatives=1, form='paper')
    supcon = building_blocks.infonce_loss(z[None], targets, tau=1.0, negatives=1, form='supcon')
    torch.testing.assert_close(paper, expected)
    assert float(paper) > 0.0
    assert not torch.isclose(paper, supcon)

    _, event_targets = synthetic_event()
    owner = event_targets['particle_sihit_valid'][0].float().argmax(0)
    covered = event_targets['particle_sihit_valid'][0].any(0)
    aligned = (
        torch.nn.functional.one_hot(
            torch.where(covered, owner, TARGETS + torch.arange(len(owner)) % 4), TARGETS + 4
        ).float()[None]
        * 5.0
    )
    noisy = torch.randn_like(aligned)
    assert building_blocks.infonce_loss(aligned, event_targets, form='paper') < building_blocks.infonce_loss(
        noisy, event_targets, form='paper'
    )
    with pytest.raises(ValueError, match='Unknown InfoNCE form'):
        building_blocks.infonce_loss(z[None], targets, form='other')


def test_hinge_oc_and_influencer_losses_prefer_clustered_embeddings_and_handle_empty():
    _, targets = synthetic_event()
    hits = targets['sihit_valid'].shape[1]
    owner = torch.full((hits,), -1)
    owner[: TARGETS * PER_TARGET] = torch.arange(TARGETS).repeat_interleave(PER_TARGET)
    clustered = torch.zeros(hits, 8)
    for t in range(TARGETS):
        clustered[owner == t, t] = 5.0
    clustered[owner < 0, TARGETS] = 5.0
    random = torch.randn(hits, 8, generator=torch.Generator().manual_seed(0))
    beta = torch.zeros(hits)

    assert blocks_r3.hinge_loss(clustered[None], targets) < blocks_r3.hinge_loss(random[None], targets)
    assert float(blocks_r3.hinge_loss(clustered[None], targets)) == 0.0
    assert blocks_r3.oc_loss(beta, clustered, targets) < blocks_r3.oc_loss(beta, random, targets)
    assert blocks_r3.influencer_loss(clustered, clustered, targets) < blocks_r3.influencer_loss(random, random, targets)

    # Empty targets return a differentiable zero scalar
    empty_targets = {**targets, 'particle_valid': torch.zeros_like(targets['particle_valid'])}
    emb = random.clone().requires_grad_(True)
    beta_req = beta.clone().requires_grad_(True)
    for val in (
        building_blocks.infonce_loss(emb[None], empty_targets, form='paper'),
        blocks_r3.hinge_loss(emb[None], empty_targets),
        blocks_r3.oc_loss(beta_req, emb, empty_targets),
        blocks_r3.influencer_loss(emb, emb, empty_targets),
    ):
        assert torch.isfinite(val) and float(val.detach()) == 0.0
        val.backward()


def test_composition_and_argument_validation():
    with pytest.raises(ValueError, match='denoising'):
        cpu_tracker({'ignore_nontarget': {}, 'denoising': {}})
    model = cpu_tracker(None)
    model.loss_variant_kind = 'softmax_ce'
    with pytest.raises(ValueError, match='loss_variant'):
        blocks_r3.apply(model, {'ignore_nontarget': {}}, 42)
    for name in ('hinge', 'oc_aux', 'influencer_aux'):
        with pytest.raises(ValueError, match='weight'):
            cpu_tracker({name: {}})
    with pytest.raises(ValueError, match='Unknown building blocks'):
        cpu_tracker({'nonexistent_block': {}})
