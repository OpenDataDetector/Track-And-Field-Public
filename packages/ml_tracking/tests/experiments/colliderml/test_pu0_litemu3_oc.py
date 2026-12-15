"""CPU tests of the litemu3 OC normalisation option: oc.normalisation "object"."""

import torch
from ml_tracking.experiments.colliderml.pilot.train.lightning_fresh import build_tracker
from ml_tracking.experiments.colliderml.pu0 import litemu_blocks
from ml_tracking.experiments.colliderml.pu0.blocks_r3 import oc_loss
from test_pu0_building_blocks import event, total  # same directory (pytest prepend import mode)
from test_pu0_encoder_blocks_r3 import edgegeo_config


def oc_blocks(**kw):
    return {
        'decoder_free': {
            'head': 'oc',
            'oc': {'dim': 4, 'q_min': 0.5, 'noise_weight': 1.0, **kw},
            'readout': {'t_beta': 0.5, 't_d': 0.5, 'min_hits': 3},
        }
    }


def test_default_normalisation_is_unchanged():
    inputs, targets = event(4)
    model = build_tracker(edgegeo_config(blocks=oc_blocks(normalisation='hits')))
    model.train()
    model(inputs)
    head = model.le2_state['head']
    torch.testing.assert_close(
        total(model.loss({}, targets)[0]), oc_loss(head['beta_logit'], head['coords'], targets, 0.5, 1.0)
    )


def test_object_normalisation_by_hand_and_trains():
    inputs, targets = event(4)
    model = build_tracker(edgegeo_config(blocks=oc_blocks(normalisation='object', s_rep=0.5)))
    model.train()
    model(inputs)
    head = model.le2_state['head']
    value = total(model.loss({}, targets)[0])
    # by hand, one object at a time
    beta = head['beta_logit'].float().sigmoid().clamp(1e-6, 1 - 1e-4)
    q = torch.atanh(beta).square() + 0.5
    x = head['coords'].float()
    hits = targets['sihit_valid'][0]
    truth = targets['particle_sihit_valid'][0][targets['particle_valid'][0]] & hits[None]
    truth = truth[truth.any(-1)]
    att, rep, cps = [], [], []
    for row in truth:
        members = row.nonzero().flatten()
        a = members[q[members].argmax()]
        cps.append(a)
        d = (x - x[a]).norm(dim=-1)
        att.append((q[a] * q[members] * d[members] ** 2).mean())
        near = (~row) & hits & (d < 1)
        rep.append((q[a] * q[near] * (1 - d[near])).mean() if near.any() else d.sum() * 0)
    noise = hits & ~truth.any(0)
    expected = (
        torch.stack(att).mean()
        + 0.5 * torch.stack(rep).mean()
        + (1 - beta[torch.stack(cps)]).mean()
        + (beta[noise].mean() if noise.any() else 0)
    )
    torch.testing.assert_close(value, expected, rtol=1e-4, atol=1e-5)
    assert not torch.isclose(value, oc_loss(head['beta_logit'], head['coords'], targets, 0.5, 1.0))
    value.backward()
    grads = [p.grad for n, p in model.named_parameters() if n.startswith('blocks_le2.')]
    assert grads and all(g is not None and torch.isfinite(g).all() for g in grads)


def test_unknown_normalisation_raises():
    inputs, targets = event(4)
    model = build_tracker(edgegeo_config(blocks=oc_blocks(normalisation='per_hit')))
    model.train()
    model(inputs)
    try:
        model.loss({}, targets)
    except ValueError as exc:
        assert 'normalisation' in str(exc)
    else:
        raise AssertionError('expected ValueError')
    assert litemu_blocks.oc_loss_object is not None
