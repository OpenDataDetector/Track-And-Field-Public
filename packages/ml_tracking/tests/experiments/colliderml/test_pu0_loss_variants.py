import itertools

import pytest
import torch
from ml_tracking.experiments.colliderml.pilot.train.lightning_fresh import build_tracker
from ml_tracking.experiments.colliderml.pu0 import loss_variants as lv

REPAIR = {'normalize_focal': True, 'safe_reductions': True, 'null_mask_weight': 5.0}
BASE = {
    'seed': 42,
    'mode': 'vanilla',
    'cache_config': {'queries': 6},
    'repair': REPAIR,
    'encoder_mask': None,
    'dim': 256,
    'encoder_layers': 2,
    'decoder_layers': 2,
}
W = {'object': 0.1, 'focal': 50.0, 'null': 5.0}


def event(queries=6, particles=3, hits=40, seed=0):
    generator = torch.Generator().manual_seed(seed)
    x = torch.randn(queries, hits, generator=generator) * 2
    z = torch.randn(queries, generator=generator)
    owner = torch.randint(-1, particles, (hits,), generator=generator)
    y = torch.stack([owner == p for p in range(particles)])
    w = torch.rand(particles, generator=generator) + 0.5
    return x, z, y, w / w.mean()


def orders(queries, particles):
    for matched in itertools.permutations(range(queries), particles):
        rest = [q for q in range(queries) if q not in matched]
        yield torch.tensor([*matched, *rest])


def total(terms):
    return float(sum(terms.values()))


def test_shared_cost_hungarian_minimises_the_shared_loss():
    x, z, y, w = event()
    pair, null = lv.focal_terms(x, y)
    best = min(total(lv.shared_loss(pair, null, z, w, order, W)) for order in orders(6, 3))
    order = lv.solve(lv.shared_cost(pair, null, z, w, W))
    assert total(lv.shared_loss(pair, null, z, w, order, W)) == pytest.approx(best, rel=1e-6)


def test_square_cost_of_a_permutation_is_the_shared_loss_and_sharp_sinkhorn_reaches_the_minimum():
    x, z, y, w = event()
    pair, null = lv.focal_terms(x, y)
    cost = lv.square_cost(pair, null, z, w, W)
    order = lv.solve(lv.shared_cost(pair, null, z, w, W))
    permutation = torch.zeros(6, 6)
    permutation[order, torch.arange(6)] = 1  # dustbin columns are interchangeable
    assert float((permutation * cost).sum() / 3) == pytest.approx(
        total(lv.shared_loss(pair, null, z, w, order, W)), rel=1e-5
    )
    plan = lv.sinkhorn_plan(cost.double(), 2e-2, 20000)
    assert float((plan * cost.double()).sum() / 3) == pytest.approx(float((permutation * cost).sum() / 3), rel=1e-3)
    assert torch.allclose(plan.sum(0), torch.ones(6, dtype=torch.float64), atol=1e-6)
    assert torch.allclose(plan.sum(1), torch.ones(6, dtype=torch.float64), atol=1e-4)


def test_softmax_cost_hungarian_minimises_the_cross_entropy():
    x, z, y, w = event()
    noise = torch.tensor(0.3)
    logp = lv.softmax_logp(x, noise)
    weights = lv.DEFAULTS['softmax_ce']
    best = min(total(lv.softmax_loss(logp, y, z, w, order, weights)) for order in orders(6, 3))
    order = lv.solve(lv.softmax_cost(logp, y, z, w, weights))
    assert total(lv.softmax_loss(logp, y, z, w, order, weights)) == pytest.approx(best, rel=1e-6)


def test_ownership_gives_each_hit_at_most_one_query_and_threshold_equals_argmax():
    x = torch.randn(1, 6, 50)
    owns, probabilities = lv.ownership(x, torch.tensor(0.0))
    assert int(owns.sum(1).max()) <= 1
    raised = torch.where(owns, probabilities.clamp(min=0.5), probabilities)
    assert torch.equal(raised >= 0.5, owns)


def synthetic(model, particles=3, hits=40, seed=0):
    generator = torch.Generator().manual_seed(seed)
    queries = model.decoder.num_queries
    # layer_0 has no object output (has_first_layer_loss false for the object task), as in the decoder.
    outputs = {
        'layer_0': {
            'flow_sihit_assignment': {
                'flow_sihit_logit': (2 * torch.randn(1, queries, hits, generator=generator)).requires_grad_()
            }
        }
    }
    for layer in ('layer_1', 'final'):
        outputs[layer] = {
            'flow_valid': {'flow_logit': torch.randn(1, queries, generator=generator).requires_grad_()},
            'flow_sihit_assignment': {
                'flow_sihit_logit': (2 * torch.randn(1, queries, hits, generator=generator)).requires_grad_()
            },
        }
    owner = torch.randint(-1, particles, (hits,), generator=generator)
    truth = torch.zeros(1, queries, hits, dtype=torch.bool)
    for p in range(particles):
        truth[0, p] = owner == p
    valid = torch.zeros(1, queries, dtype=torch.bool)
    valid[0, :particles] = True
    targets = {
        'particle_valid': valid,
        'particle_sihit_valid': truth,
        'sihit_valid': torch.ones(1, hits, dtype=torch.bool),
    }
    return outputs, targets


def clone(outputs):
    return {
        layer: {
            task: {key: value.detach().clone().requires_grad_() for key, value in values.items()}
            for task, values in tasks.items()
        }
        for layer, tasks in outputs.items()
    }


def layer_total(losses, layer):
    return float(sum(value for terms in losses[layer].values() for value in terms.values()))


def test_shared_focal_reaches_at_most_the_focal_only_loss_on_the_same_outputs():
    focal_only = build_tracker({**BASE, 'loss_variant': {'kind': 'focal_only'}})
    shared = build_tracker({**BASE, 'loss_variant': {'kind': 'shared_focal'}})
    outputs, targets = synthetic(focal_only)
    reference, _ = focal_only.loss(clone(outputs), targets)
    losses, _ = shared.loss(clone(outputs), targets)
    assert float(losses['layer_0']['flow_sihit_assignment']['object_bce']) == 0
    for layer in ('layer_0', 'layer_1', 'final'):
        assert set(losses[layer]['flow_sihit_assignment']) == {'object_bce', 'mask_focal', 'null_mask_focal'}
        assert layer_total(losses, layer) <= layer_total(reference, layer) + 1e-5


def test_variants_build_backpropagate_and_keep_initial_weights():
    reference = build_tracker(BASE).state_dict()
    for spec in (
        {'kind': 'dice_only'},
        {'kind': 'focal_only'},
        {'kind': 'shared_focal'},
        {'kind': 'sinkhorn'},
        {'kind': 'softmax_ce'},
        {'kind': 'final_only'},
    ):
        model = build_tracker({**BASE, 'loss_variant': spec})
        state = model.state_dict()
        assert all(torch.equal(reference[key], state[key]) for key in reference)
        assert set(state) - set(reference) == ({'loss_variant_noise'} if spec['kind'] == 'softmax_ce' else set())
        model.train()
        outputs, targets = synthetic(model)
        leaf = outputs['final']['flow_sihit_assignment']['flow_sihit_logit']
        losses, _ = model.loss(outputs, targets)
        assert set(losses) == ({'final'} if spec['kind'] == 'final_only' else {'layer_0', 'layer_1', 'final'})
        value = sum(v for layer in losses.values() for terms in layer.values() for v in terms.values())
        value.backward()
        assert torch.isfinite(value)
        assert leaf.grad is not None and bool(leaf.grad.abs().sum() > 0)


def test_dice_only_and_focal_only_drop_terms_from_loss_and_cost():
    model = build_tracker({**BASE, 'loss_variant': {'kind': 'dice_only'}})
    task = next(task for task in model.tasks if task.name == 'flow_sihit_assignment')
    assert set(task.losses) == {'mask_dice'} == set(task.costs)
    with pytest.raises(ValueError, match='kind must be one of'):
        build_tracker({**BASE, 'loss_variant': {'kind': 'other'}})
