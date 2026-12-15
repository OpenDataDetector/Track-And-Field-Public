"""CPU checks of the PU0 round-1 building blocks (experiments/colliderml/building_blocks.py)."""

import math

import torch
from ml_tracking.experiments.colliderml.paper_model import build_model
from ml_tracking.experiments.colliderml.pu0 import building_blocks
from ml_tracking.experiments.colliderml.repair_model import configure_repair

REPAIR = {
    'normalize_focal': True,
    'safe_reductions': True,
    'null_mask_weight': 5.0,
    'relational_encoder': {'variant': 'edge', 'edge_dim': 8, 'relative_geometry': True, 'persistent_edge_state': False},
}
QUERIES, TARGETS, PER_TARGET, NOISE = 8, 3, 6, 12


def event(seed=0):
    generator = torch.Generator().manual_seed(seed)
    hits = TARGETS * PER_TARGET + NOISE
    owner = torch.cat([torch.arange(TARGETS).repeat_interleave(PER_TARGET), torch.full((NOISE,), -1)])
    phi0 = torch.rand(TARGETS + 1, generator=generator) * 2 * math.pi - math.pi
    phi = torch.where(owner >= 0, phi0[owner.clamp_min(0)], torch.rand(hits, generator=generator) * 6 - 3)
    phi = phi + 0.01 * torch.randn(hits, generator=generator)
    r = torch.cat(
        [torch.arange(1, PER_TARGET + 1).repeat(TARGETS).float() * 0.3, torch.rand(NOISE, generator=generator) + 0.3]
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
        'particle_parameters': torch.randn((1, QUERIES, 5), generator=generator),
    }
    return inputs, targets


def tracker(blocks, seed=42):
    torch.manual_seed(seed)
    model = build_model(
        mode='hybrid', num_queries=QUERIES, dim=32, encoder_layers=2, decoder_layers=2, backend='torch', graph_hops=1
    )
    configure_repair(model, REPAIR)
    building_blocks.apply(model, blocks, seed)
    return model


def total(losses):
    return sum(value for layer in losses.values() for task in layer.values() for value in task.values())


ARMS = {
    'infonce': {'infonce': {'weight': 0.5}},
    'quality_target': {'quality_target': {}},
    'denoising': {'denoising': {}},
    'hit_parameters': {'hit_parameters': {'weight': 0.1}},
}


def run(model, inputs, targets, step=0):
    model.train()
    building_blocks.set_targets(model, targets, step)
    outputs = model(inputs)
    losses, _ = model.loss(outputs, targets)
    return outputs, losses


def test_shared_parameters_identical_across_arms():
    reference = building_blocks.shared_parameter_sha256(tracker(None))
    for blocks in ARMS.values():
        assert building_blocks.shared_parameter_sha256(tracker(blocks)) == reference


def test_switched_off_blocks_reproduce_the_control():
    inputs, targets = event()
    _, control = run(tracker(None), inputs, targets)
    for name, blocks in ARMS.items():
        off = {key: {**value, 'enabled': False} for key, value in blocks.items()}
        _, losses = run(tracker(off), inputs, targets)
        assert losses.keys() == control.keys(), name
        torch.testing.assert_close(total(losses), total(control), rtol=0, atol=0)


def test_every_arm_trains_and_adds_its_terms():
    inputs, targets = event()
    _, control = run(tracker(None), inputs, targets)
    for name, blocks in ARMS.items():
        model = tracker(blocks)
        outputs, losses = run(model, inputs, targets)
        value = total(losses)
        assert torch.isfinite(value), name
        value.backward()
        grads = [p.grad for n, p in model.named_parameters() if n.startswith('blocks.')]
        if name != 'quality_target':
            assert any(g is not None and bool(g.abs().sum() > 0) for g in grads), name
        if name in ('infonce', 'hit_parameters'):
            assert 'aux' in losses
        if name == 'denoising':
            assert any(key.startswith('dn_') for key in losses)
        if name == 'quality_target':
            assert not torch.allclose(total(losses), total(control))
        assert outputs['final']['flow_valid']['flow_logit'].shape == (1, QUERIES)


def test_denoising_leaves_matched_queries_and_hits_unchanged():
    """With the denoising queries masked out of matched self-attention and hit updates, the matched outputs equal
    the control's."""
    inputs, targets = event(3)
    control_outputs, _ = run(tracker(None), inputs, targets)
    denoising = tracker(ARMS['denoising'])
    outputs, _ = run(denoising, inputs, targets)
    for layer in control_outputs:
        for task, values in control_outputs[layer].items():
            if not isinstance(values, dict):
                continue
            for key, value in values.items():
                torch.testing.assert_close(outputs[layer][task][key], value, atol=1e-5, rtol=1e-4)


def test_hit_feedback_starts_at_zero():
    inputs, targets = event(1)
    control_outputs, _ = run(tracker(None), inputs, targets)
    outputs, _ = run(tracker(ARMS['hit_parameters']), inputs, targets)
    torch.testing.assert_close(
        outputs['final']['flow_sihit_assignment']['flow_sihit_logit'],
        control_outputs['final']['flow_sihit_assignment']['flow_sihit_logit'],
    )


def test_infonce_prefers_aligned_embeddings():
    _, targets = event()
    owner = targets['particle_sihit_valid'][0].float().argmax(0)
    covered = targets['particle_sihit_valid'][0].any(0)
    aligned = (
        torch.nn.functional.one_hot(
            torch.where(covered, owner, TARGETS + torch.arange(len(owner)) % 4), TARGETS + 4
        ).float()[None]
        * 5
    )
    noisy = torch.randn_like(aligned)
    assert building_blocks.infonce_loss(aligned, targets) < building_blocks.infonce_loss(noisy, targets)


def test_noised_masks_keep_rows_nonempty_and_close():
    truth = torch.zeros((4, 50), dtype=torch.bool)
    for row in range(4):
        truth[row, row * 10 : row * 10 + 8] = True
    generator = torch.Generator().manual_seed(0)
    noised = building_blocks.noised_masks(truth, torch.linspace(-3, 3, 50), 0.2, 0.1, 8, generator)
    assert bool(noised.any(-1).all())
    overlap = (noised & truth).sum() / truth.sum()
    assert 0.5 < float(overlap) < 1


def test_denoising_skip_loss_layers_drops_only_those_terms():
    inputs, targets = event()
    torch.manual_seed(0)
    _, full = run(tracker({'denoising': {}}), inputs, targets)
    torch.manual_seed(0)
    _, skipped = run(tracker({'denoising': {'skip_loss_layers': ['layer_0']}}), inputs, targets)
    assert 'dn_layer_0' in full and 'dn_layer_0' not in skipped
    assert set(full) - {'dn_layer_0'} == set(skipped)
    for key in skipped:
        torch.testing.assert_close(total({key: skipped[key]}), total({key: full[key]}), rtol=0, atol=0)
