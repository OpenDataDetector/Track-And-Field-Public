"""CPU checks of the round-2 loss variants (loss_variants.py ROUND2_KINDS) and of the round-1 fixes
(non-finite matching costs, softmax_ce writer tie, softmax_ce + denoising composition)."""

import itertools
import math

import pytest
import torch
from ml_tracking.experiments.colliderml import parallel_matching
from ml_tracking.experiments.colliderml.paper_model import build_model
from ml_tracking.experiments.colliderml.pilot.train.lightning_fresh import build_tracker
from ml_tracking.experiments.colliderml.prediction_writer import assign_hits
from ml_tracking.experiments.colliderml.pu0 import building_blocks
from ml_tracking.experiments.colliderml.pu0 import loss_variants as lv
from ml_tracking.experiments.colliderml.repair_model import configure_repair
from test_pu0_building_blocks import REPAIR as BLOCK_REPAIR
from test_pu0_building_blocks import event as block_event
from test_pu0_loss_variants import BASE, clone, event, orders, synthetic, total

ROUND2 = {
    'softmax_ce_lossonly': {'kind': 'softmax_ce_lossonly'},
    'ownership_attention_only': {'kind': 'ownership_attention_only'},
    'softmax_ce_tracknorm_noobj': {'kind': 'softmax_ce_tracknorm_noobj'},
    'lovasz_matched': {'kind': 'lovasz_matched'},
    'lovasz_matched_dice_cost': {'kind': 'lovasz_matched', 'cost': 'dice'},
    'pairwise_coassign': {'kind': 'pairwise_coassign', 'chunk': 16},
    'focal_rescaled': {'kind': 'focal_rescaled', 'scale': 1.7},
    'sinkhorn_converged': {'kind': 'sinkhorn_converged'},
}


def all_terms(losses):
    return sum(v for layer in losses.values() for terms in layer.values() for v in terms.values())


# Absent option, shared weights, gradients


def test_absent_option_is_the_control_bitwise():
    reference = build_tracker(BASE)
    for spec in (None, {}):
        model = build_tracker({**BASE, 'loss_variant': spec})
        assert vars(model)['loss'].__func__.__qualname__ == vars(reference)['loss'].__func__.__qualname__
        assert vars(model)['loss'].__func__.__qualname__.startswith('configure_repair')
        assert not hasattr(model, 'loss_variant_kind')
        state, base = model.state_dict(), reference.state_dict()
        assert state.keys() == base.keys() and all(torch.equal(state[k], base[k]) for k in base)
        outputs, targets = synthetic(reference)
        a, _ = reference.loss(clone(outputs), targets)
        b, _ = model.loss(clone(outputs), targets)
        assert float(all_terms(a)) == float(all_terms(b))


@pytest.mark.parametrize('name', sorted(ROUND2))
def test_round2_kinds_keep_initial_weights_and_backpropagate(name):
    spec = ROUND2[name]
    reference = build_tracker(BASE).state_dict()
    model = build_tracker({**BASE, 'loss_variant': spec})
    state = model.state_dict()
    assert all(torch.equal(reference[key], state[key]) for key in reference)
    learned = spec['kind'] in lv.LEARNED_NOISE
    assert set(state) - set(reference) == ({'loss_variant_noise'} if learned else set())
    model.train()
    outputs, targets = synthetic(model)
    leaf = outputs['final']['flow_sihit_assignment']['flow_sihit_logit']
    losses, _ = model.loss(outputs, targets)
    assert set(losses) == {'layer_0', 'layer_1', 'final'}
    value = all_terms(losses)
    assert torch.isfinite(value)
    value.backward()
    assert leaf.grad is not None and bool(torch.isfinite(leaf.grad).all()) and bool(leaf.grad.abs().sum() > 0)
    if learned:
        assert model.loss_variant_noise.grad is not None and torch.isfinite(model.loss_variant_noise.grad)
    if spec['kind'] in {'softmax_ce_tracknorm_noobj', 'pairwise_coassign'}:  # no object loss at all
        assert all('object' not in key for layer in losses.values() for t in layer.values() for key in t)


def empty_targets(model, hits=40, particles=0, hollow=False):
    """Synthetic outputs with P real targets; `hollow`: the targets exist but have no valid hit."""
    outputs, targets = synthetic(model, particles=max(particles, 1), hits=hits)
    targets['particle_valid'][:] = False
    targets['particle_valid'][0, :particles] = True
    targets['particle_sihit_valid'][:] = False
    if hollow:
        targets['particle_sihit_valid'][0, :particles, :3] = True
        targets['sihit_valid'][0, :3] = False
    return outputs, targets


@pytest.mark.parametrize('name', sorted(ROUND2))
@pytest.mark.parametrize('case', ['no_targets', 'hollow_target', 'no_hits'])
def test_round2_kinds_handle_empty_events(name, case):
    model = build_tracker({**BASE, 'loss_variant': ROUND2[name]}).train()
    if case == 'no_targets':
        outputs, targets = empty_targets(model)
    elif case == 'hollow_target':
        outputs, targets = empty_targets(model, particles=2, hollow=True)
    else:
        outputs, targets = synthetic(model)
        targets['sihit_valid'][:] = False
    value = all_terms(model.loss(outputs, targets)[0])
    assert torch.isfinite(value)
    value.backward()
    for layer in outputs.values():
        for values in layer.values():
            for tensor in values.values():
                assert tensor.grad is None or bool(torch.isfinite(tensor.grad).all())


# Assignment, solver and non-finite costs


def test_tracknorm_hungarian_minimises_its_loss_and_weights_equalise_targets():
    x, z, y, w = event()
    logp = lv.softmax_logp(x, torch.tensor(0.2))
    weights = lv.DEFAULTS['softmax_ce_tracknorm_noobj']
    best = min(total(lv.tracknorm_loss(logp, y, w, order, weights)) for order in orders(6, 3))
    order = lv.solve(lv.tracknorm_cost(logp, y, w, weights))
    assert total(lv.tracknorm_loss(logp, y, w, order, weights)) == pytest.approx(best, rel=1e-6)
    per_target, noise, weight_sum = lv.tracknorm_weights(y, w)
    torch.testing.assert_close(per_target * y.float().sum(1), w)  # every target sums to w_p
    sizes = y.float().sum(1)
    # target / noise weight split equals round-1's hit-count split
    assert float(w.sum() / noise.sum()) == pytest.approx(float(sizes.sum() / (~y.any(0)).sum()), rel=1e-5)
    assert float(weight_sum) == pytest.approx(float(w.sum() + noise.sum()))


def test_softmax_lossonly_hungarian_minimises_its_loss_with_zero_noise():
    x, z, y, w = event()
    logp = lv.softmax_logp(x, torch.tensor(0.0))
    weights = lv.DEFAULTS['softmax_ce_lossonly']
    best = min(total(lv.softmax_loss(logp, y, z, w, order, weights)) for order in orders(6, 3))
    order = lv.solve(lv.softmax_cost(logp, y, z, w, weights))
    assert total(lv.softmax_loss(logp, y, z, w, order, weights)) == pytest.approx(best, rel=1e-6)


@pytest.mark.parametrize(
    'name', ['softmax_ce_lossonly', 'softmax_ce_tracknorm_noobj', 'lovasz_matched', 'shared_focal', 'softmax_ce']
)
def test_nonfinite_costs_are_reported_not_raised(name):
    model = build_tracker({**BASE, 'loss_variant': {'kind': name}}).train()
    outputs, targets = synthetic(model)
    with torch.no_grad():
        outputs['final']['flow_sihit_assignment']['flow_sihit_logit'][0, 0, 0] = float('nan')
    losses, _ = model.loss(outputs, targets)
    assert 'final' in model.matching_report['nonfinite_cost_layers']
    assert 'layer_1' not in model.matching_report['nonfinite_cost_layers']


def test_round2_hungarian_uses_the_configured_solver(monkeypatch):
    seen = []
    source = parallel_matching.solve_layers

    def spy(costs, valid, solver, workers, report=None):
        seen.append(solver)
        return source(costs, valid, solver, workers, report=report)

    monkeypatch.setattr(parallel_matching, 'solve_layers', spy)
    model = build_tracker({**BASE, 'loss_variant': {'kind': 'lovasz_matched'}}).train()
    model.matcher.solver = 'scipy'
    outputs, targets = synthetic(model)
    model.loss(outputs, targets)
    assert seen == ['scipy']


# Lovasz


def lovasz_reference(logits, labels):
    """Berman et al.'s lovasz_hinge_flat (reference code, one row)."""
    signs = 2.0 * labels.float() - 1.0
    errors = 1.0 - logits * signs
    errors_sorted, perm = torch.sort(errors, dim=0, descending=True)
    gt_sorted = labels[perm].float()
    gts = gt_sorted.sum()
    intersection = gts - gt_sorted.cumsum(0)
    union = gts + (1.0 - gt_sorted).cumsum(0)
    jaccard = 1.0 - intersection / union
    jaccard[1:] = jaccard[1:] - jaccard[:-1]
    return torch.dot(torch.relu(errors_sorted), jaccard)


def test_lovasz_hinge_matches_the_reference_and_vanishes_on_separated_masks():
    generator = torch.Generator().manual_seed(1)
    x = torch.randn(5, 30, generator=generator) * 3
    y = torch.rand(5, 30, generator=generator) < 0.3
    y[4] = False  # empty target
    rows = lv.lovasz_hinge_rows(x, y)
    for i in range(5):
        assert float(rows[i]) == pytest.approx(float(lovasz_reference(x[i], y[i])), rel=1e-5, abs=1e-6)
    separated = torch.where(y, 2.0, -2.0)
    assert torch.equal(lv.lovasz_hinge_rows(separated, y), torch.zeros(5))
    pairs = lv.lovasz_pairs(x, y, chunk=7)
    for q, p in itertools.product(range(5), range(5)):
        assert float(pairs[q, p]) == pytest.approx(float(lovasz_reference(x[q], y[p])), rel=1e-5, abs=1e-6)


def test_lovasz_loss_does_not_saturate_like_dice():
    y = torch.zeros(1, 50, dtype=torch.bool)
    y[0, :8] = True
    x = torch.full((1, 50), -30.0, requires_grad=True)
    lv.lovasz_hinge_rows(x, y).sum().backward()
    assert bool((x.grad[0, :8] < -1e-3).all())  # positive hits keep a finite push at very negative logits


# Pairwise co-assignment


def test_pairwise_is_permutation_invariant_and_small_for_a_clean_assignment():
    x, _, y, w = event(queries=6, particles=3, hits=40)
    noise = torch.tensor(0.4)
    weights = {'pair': 2.0, 'chunk': 7}
    terms = lv.pairwise_terms(x, noise, y, w, weights)
    permuted = lv.pairwise_terms(x[torch.tensor([3, 1, 5, 0, 2, 4])], noise, y, w, weights)
    for key in terms:
        assert float(terms[key]) == pytest.approx(float(permuted[key]), rel=1e-5)
    clean = torch.full_like(x, -20.0)
    for p in range(3):
        clean[p + 2, y[p]] = 20.0
    clean_terms = lv.pairwise_terms(clean, torch.tensor(0.0), y, w, weights)
    assert total(clean_terms) < 1e-3 < total(terms)


def test_pairwise_positive_term_weights_targets_equally():
    y = torch.zeros(2, 12, dtype=torch.bool)
    y[0, :2] = True
    y[1, 2:10] = True
    x = torch.full((3, 12), -20.0)
    x[0, :2] = 20.0  # target 0 fully co-assigned
    x[1, 2:6], x[2, 6:10] = 20.0, 20.0  # target 1 split in two halves
    terms = lv.pairwise_terms(x, torch.tensor(-20.0), y, torch.ones(2), {'pair': 2.0, 'chunk': 5})
    # target 1: 32 of its 56 ordered pairs are split (c = 2 e^-40, -log c = 40 - log 2); target 0 adds 0; the mean
    # over the two targets halves it; pair (L_pos + L_neg) / 2 with pair = 2 leaves L_pos.
    split = 0.5 * 32 / 56 * (40.0 - math.log(2))
    assert float(terms['pair_positive']) == pytest.approx(split, rel=1e-3)
    # a fully co-assigned negative pair keeps a finite value and a gradient (linear continuation above 1 - eps)
    leaf = torch.full((2, 3), -20.0)
    leaf[0] = 20.0
    leaf.requires_grad_()
    none = torch.zeros(0, 3, dtype=torch.bool)
    value = lv.pairwise_terms(leaf, torch.tensor(-20.0), none, torch.ones(0), {'pair': 2.0, 'chunk': 2})
    value['pair_negative'].backward()
    assert torch.isfinite(value['pair_negative']) and bool(leaf.grad.abs().sum() > 0)


# Sinkhorn converged


def test_sinkhorn_converged_meets_tolerance_and_uses_the_envelope_gradient():
    x, z, y, w = event()
    pair, null = lv.focal_terms(x, y)
    weights = lv.DEFAULTS['sinkhorn_converged']
    cost = lv.square_cost(pair, null, z, w, weights).detach()
    converged, _, used, residual = lv.sinkhorn_converged_plan(cost, 0.03, 1e-3, 100000)
    assert residual < 1e-3 and used < 100000
    assert float((converged.sum(1) - 1).abs().max()) < 1e-3 and float((converged.sum(0) - 1).abs().max()) < 1e-3
    capped = lv.sinkhorn_converged_plan(cost, 0.03, 0.0, 30)
    assert capped[2] == 30 and capped[3] > 1e-3  # the cap stops it and the residual is reported
    plan, log_plan, iterations, residual = lv.sinkhorn_converged_plan(cost, 0.03, 1e-3, 1000)
    log = {}
    leaf = x.clone().requires_grad_()
    value = lv.sinkhorn_converged_terms(leaf, z, y, w, weights, log, 'final')['sinkhorn']
    assert log['train/sinkhorn/final/iterations'] == iterations
    # envelope: d value / d C = Pi / P, checked through a cost leaf
    cost_leaf = cost.clone().requires_grad_()
    envelope = ((plan.to(cost.dtype) * cost_leaf).sum() + 0.03 * float((plan * (log_plan - 1)).sum())) / 3
    envelope.backward()
    torch.testing.assert_close(cost_leaf.grad, (plan / 3).to(cost.dtype))
    assert float(value) == pytest.approx(float(envelope), rel=1e-6)
    # the regularised value is below the hard C3 minimum by at most eps Q log Q / P (entropy bound)
    order = lv.solve(lv.shared_cost(pair, null, z, w, weights))
    hard = total(lv.shared_loss(pair, null, z, w, order, weights))
    assert float(value) <= hard + 1e-4
    value.backward()
    assert bool(torch.isfinite(leaf.grad).all())


def test_sinkhorn_converged_value_is_invariant_to_query_order():
    x, z, y, w = event()
    weights = lv.DEFAULTS['sinkhorn_converged']
    permutation = torch.tensor([4, 2, 0, 5, 1, 3])
    a = lv.sinkhorn_converged_terms(x, z, y, w, weights, {}, 'final')['sinkhorn']
    b = lv.sinkhorn_converged_terms(x[permutation], z[permutation], y, w, weights, {}, 'final')['sinkhorn']
    assert float(a) == pytest.approx(float(b), rel=1e-4)


def test_hungarian_kinds_are_invariant_to_query_order():
    for name in ('softmax_ce_lossonly', 'softmax_ce_tracknorm_noobj', 'lovasz_matched'):
        model = build_tracker({**BASE, 'loss_variant': {'kind': name}}).train()
        outputs, targets = synthetic(model)
        permutation = torch.tensor([4, 2, 0, 5, 1, 3])
        shuffled = clone(outputs)
        for layer in shuffled.values():
            for values in layer.values():
                for key, value in values.items():
                    values[key] = value.detach()[:, permutation].clone()
        a = all_terms(model.loss(clone(outputs), targets)[0])
        b = all_terms(model.loss(shuffled, targets)[0])
        assert float(a) == pytest.approx(float(b), rel=1e-5), name


# focal_rescaled


def test_focal_rescaled_scales_focal_in_loss_and_cost_and_needs_a_scale():
    model = build_tracker({**BASE, 'loss_variant': {'kind': 'focal_rescaled', 'scale': 2.5}})
    control = build_tracker({**BASE, 'loss_variant': {'kind': 'focal_only'}})
    task = next(t for t in model.tasks if t.name == 'flow_sihit_assignment')
    reference = next(t for t in control.tasks if t.name == 'flow_sihit_assignment')
    assert task.losses == {k: v * 2.5 for k, v in reference.losses.items()}
    assert task.costs == {k: v * 2.5 for k, v in reference.costs.items()}
    for spec in (
        {'kind': 'focal_rescaled'},
        {'kind': 'focal_rescaled', 'scale': 0},
        {'kind': 'focal_rescaled', 'scale': 1, 'x': 1},
    ):
        with pytest.raises(ValueError, match='focal_rescaled'):
            build_tracker({**BASE, 'loss_variant': spec})


# Forward: ownership attention, decoding, writer


def tiny(spec=None, blocks=None, seed=42):
    """The building-block test's CPU tracker (8 queries, real forward) with a loss variant and blocks."""
    torch.manual_seed(seed)
    model = build_model(
        mode='hybrid', num_queries=8, dim=32, encoder_layers=2, decoder_layers=2, backend='torch', graph_hops=1
    )
    configure_repair(model, BLOCK_REPAIR)
    lv.apply(model, spec)
    building_blocks.apply(model, blocks, seed)
    return model


def run(model, inputs, targets, step=0):
    model.train()
    building_blocks.set_targets(model, targets, step)
    outputs = model(inputs)
    return outputs, model.loss(outputs, targets)[0]


def test_ownership_attention_rows_and_denoising_rows():
    model = tiny({'kind': 'ownership_attention_only'})
    task = next(t for t in model.tasks if t.name == 'flow_sihit_assignment')
    logits = torch.randn(1, 8, 20)
    mask = next(iter(task.attn_mask({'flow_sihit_logit': logits}).values()))
    expected = (logits == logits.amax(1, keepdim=True)) & (logits > 0)
    assert torch.equal(mask, expected)
    extended = torch.cat([logits, torch.full((1, 3, 20), 50.0)], 1)  # denoising rows must not steal hits
    mask_extended = next(iter(task.attn_mask({'flow_sihit_logit': extended}).values()))
    assert torch.equal(mask_extended[:, :8], expected) and not bool(mask_extended[:, 8:].any())


def test_ownership_attention_only_keeps_the_control_loss_and_predictions():
    inputs, targets = block_event()
    control, variant = tiny(None), tiny({'kind': 'ownership_attention_only'})
    variant.load_state_dict(control.state_dict())
    control.eval()
    variant.eval()
    with torch.no_grad():
        outputs = variant(inputs)
        assert torch.equal(
            variant.predict(outputs)['final']['flow_valid']['flow_valid_prob'],
            control.predict(outputs)['final']['flow_valid']['flow_valid_prob'],
        )
        a, _ = variant.loss(clone_outputs(outputs), targets)
        b, _ = control.loss(clone_outputs(outputs), targets)
    assert float(all_terms(a)) == float(all_terms(b))


def clone_outputs(outputs):
    return {
        layer: {
            task: ({k: v.clone() for k, v in values.items()} if isinstance(values, dict) else values)
            for task, values in tasks.items()
        }
        for layer, tasks in outputs.items()
    }


@pytest.mark.parametrize('name', ['softmax_ce_tracknorm_noobj', 'pairwise_coassign'])
def test_ownership_existence_predictions_and_writer(name):
    model = tiny({'kind': name}).eval()
    inputs, _ = block_event()
    with torch.no_grad():
        model.loss_variant_noise.fill_(-1.0)
        outputs = model(inputs)
        predictions = model.predict(outputs)['final']
    logits = outputs['final']['flow_sihit_assignment']['flow_sihit_logit']
    owns, probabilities = lv.ownership(logits, model.loss_variant_noise)
    existence = predictions['flow_valid']['flow_valid_prob']
    torch.testing.assert_close(existence, lv.existence_scores(owns, probabilities))
    assert bool((existence[~owns.any(-1)] == 0).all())
    masks = predictions['flow_sihit_assignment']['flow_sihit_valid_prob'][0]
    assignments, _ = assign_hits(torch.ones(8), masks, 0.3, 0.5)
    owner = torch.where(owns[0].any(0), owns[0].float().argmax(0), torch.tensor(-1))
    assert torch.equal(assignments, owner)


def test_round1_softmax_tie_passes_only_the_owner():
    model = tiny({'kind': 'softmax_ce'})
    logits = torch.tensor([[[100.0, 3.0], [100.0, -5.0], [-100.0, -5.0]]])
    logits = torch.cat([logits, torch.full((1, 5, 2), -100.0)], 1)
    outputs = {
        'final': {
            'flow_valid': {'flow_logit': torch.tensor([[-5.0, 5.0, 5.0, -5, -5, -5, -5, -5]])},
            'flow_sihit_assignment': {'flow_sihit_logit': logits},
        }
    }
    predictions = model.predict(outputs)['final']
    masks = predictions['flow_sihit_assignment']['flow_sihit_valid_prob'][0]
    objects = predictions['flow_valid']['flow_valid_prob'][0]
    assert int((masks[:, 0] >= 0.5).sum()) == 1
    assignments, _ = assign_hits(objects, masks, 0.3, 0.5)
    assert int(assignments[0]) == -1  # owner (query 0) fails the object cut; the tied query 1 does not take the hit


# Composition with building blocks


def test_softmax_ce_with_denoising_uses_the_ce_form_and_keeps_matched_outputs():
    inputs, targets = block_event(3)
    plain_outputs, _ = run(tiny({'kind': 'softmax_ce'}), inputs, targets)
    model = tiny({'kind': 'softmax_ce'}, {'denoising': {}})
    outputs, losses = run(model, inputs, targets)
    for layer in plain_outputs:  # denoising rows do not change the matched queries' ownership attention
        for task, values in plain_outputs[layer].items():
            if isinstance(values, dict):
                for key, value in values.items():
                    torch.testing.assert_close(outputs[layer][task][key], value, atol=1e-5, rtol=1e-4)
    dn = [key for key in losses if key.startswith('dn_')]
    assert dn
    for key in dn:
        mask_terms = losses[key].get('flow_sihit_assignment', {})
        assert set(mask_terms) == {'mask_ce'}
    record = model.block_state['denoising']
    logits = record['outputs']['final']['flow_sihit_assignment']['flow_sihit_logit'][0].float()
    truth = record['truth']
    expected = lv.softmax_loss(
        lv.softmax_logp(logits, model.loss_variant_noise),
        truth,
        torch.zeros(truth.shape[0]),
        torch.ones(truth.shape[0]),
        torch.arange(truth.shape[0]),
        {'object': 0.0, 'ce': 2.0},
    )['mask_ce']
    torch.testing.assert_close(losses['dn_final']['flow_sihit_assignment']['mask_ce'], expected)
    value = all_terms(losses)
    value.backward()
    assert torch.isfinite(value)
    assert model.loss_variant_noise.grad is not None
    assert model.blocks['denoising']['content'].grad is not None


@pytest.mark.parametrize(
    'kind,blocks',
    [
        ('shared_focal', {'denoising': {}}),
        ('sinkhorn', {'denoising': {}}),
        ('final_only', {'denoising': {}}),
        ('softmax_ce_lossonly', {'denoising': {}}),
        ('softmax_ce_tracknorm_noobj', {'denoising': {}}),
        ('lovasz_matched', {'denoising': {}}),
        ('pairwise_coassign', {'denoising': {}}),
        ('sinkhorn_converged', {'denoising': {}}),
        ('shared_focal', {'quality_target': {}}),
        ('sinkhorn', {'quality_target': {}}),
        ('softmax_ce', {'quality_target': {}}),
        ('lovasz_matched', {'quality_target': {}}),
        ('softmax_ce_tracknorm_noobj', {'quality_target': {}}),
    ],
)
def test_unsupported_compositions_are_rejected(kind, blocks):
    with pytest.raises(ValueError, match='does not compose'):
        tiny({'kind': kind}, blocks)


def test_supported_compositions_build():
    for kind, blocks in (
        ('focal_rescaled', {'denoising': {}}),
        ('ownership_attention_only', {'denoising': {}}),
        ('pairwise_coassign', {'infonce': {'weight': 0.5}}),
        ('softmax_ce', {'denoising': {}}),
        ('focal_only', {'quality_target': {}}),
        ('softmax_ce', {'denoising': {'enabled': False}, 'quality_target': {'enabled': False}}),
    ):
        tiny({'kind': kind, **({'scale': 1.5} if kind == 'focal_rescaled' else {})}, blocks)
