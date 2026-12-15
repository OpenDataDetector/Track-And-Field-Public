"""CPU tests of the AlphaHits-faithful arm: the pT axis, per-axis ordinal smoothing and class
weights, mean reduction, charge and Huber regression heads, register tokens, the charge-aware preconditioner, and the
refiner on the preconditioned candidates."""

import copy
import hashlib
import math

import numpy as np
import pytest
import torch
from ml_tracking.experiments.colliderml.pilot.train.lightning_fresh import build_tracker
from ml_tracking.experiments.colliderml.pu0 import litemu_blocks, refiner_blocks
from test_pu0_building_blocks import event, total  # same directory (pytest prepend import mode)
from test_pu0_encoder_blocks_r3 import edgegeo_config
from torch.nn import functional as F

AXES = [
    {'name': 'pt', 'edges': [2.0, 5.0, 10.0], 'smoothing': 0.04, 'class_weights': [0.5, 1.0, 1.5, 2.0]},
    {'name': 'eta', 'edges': [-1.0, 0.0, 1.0], 'smoothing': 0.06},
    {'name': 'phi', 'edges': [-math.pi / 2, 0.0, math.pi / 2], 'periodic': True, 'smoothing': 0.08},
]
TOKEN = {
    'axes': AXES,
    'joint': False,
    'smoothing': 0.1,
    'signal_weight': 0.5,
    'reduce': 'mean',
    'token_weight': 1.0,
    'charge_weight': 0.2,
    'regression': {'weight': 1.0, 'delta': 1.0, 'mean': [1.0, 0.0, 0.0, 0.0], 'std': [0.8, 1.5, 0.7, 0.7]},
}
PRE = {
    'confidence': 0.8,
    'split_fraction': 0.5,
    'split_min': 2,
    'merge_max': 2,
    'merge_min_target': 4,
    'merge_ratio': 2.0,
    'prefer_ratio': 2.0,
}
READOUT = {'signal_cut': 0.5, 'grouping': 'exact', 'min_hits': 3, 'precondition': PRE}
SMALL = {'dim': 16, 'heads': 2, 'hit_layers': 1, 'decoder_layers': 2, 'slots': 4}


def config(token=TOKEN, readout=READOUT, registers=8, refiner=None, seed=42):
    graph_free = {'pattern': 'full', **({'registers': registers} if registers else {})}
    blocks = {'graph_free': graph_free, 'decoder_free': {'head': 'token', 'token': token, 'readout': readout}}
    if refiner is not None:
        blocks['refiner'] = refiner
    cfg = edgegeo_config(blocks=blocks, seed=seed)
    cfg['maskformer'] = {'edge_features': False}
    return cfg


def head(codes, signal, charge):
    """Head outputs whose per-axis argmax gives `codes` [N, 3] (4 bins per axis), with signal and charge probs."""
    codes = torch.as_tensor(codes)
    logits = torch.full((codes.shape[0], 12), -4.0)
    for axis in range(3):
        logits[torch.arange(codes.shape[0]), 4 * axis + codes[:, axis]] = 4.0
    signal, charge = torch.as_tensor(signal, dtype=torch.float32), torch.as_tensor(charge, dtype=torch.float32)
    return {'signal_logit': torch.logit(signal), 'token_logits': logits, 'charge_logit': torch.logit(charge)}


def test_head_layout_and_losses():
    model = build_tracker(config())
    assert model.blocks_le2['token'][-1].out_features == 1 + 12 + 1 + 4
    inputs, targets = event(3)
    model.train()
    model(inputs)
    out = model.le2_state['head']
    assert out['token_logits'].shape[-1] == 12 and out['charge_logit'].ndim == 1 and out['regression'].shape[-1] == 4
    losses = model.loss({}, targets)[0]['final']['le2_token']
    assert set(losses) == {'signal_bce', 'token_ce', 'charge_bce', 'regression_huber'}
    owner = litemu_blocks.hit_owner(targets)
    on = owner >= 0
    p = targets['particle_parameters'][0][owner[on]]
    # charge: BCE on hits of valid targets, weight 0.2
    expected = 0.2 * F.binary_cross_entropy_with_logits(out['charge_logit'][on], (p[:, 0] > 0).float())
    torch.testing.assert_close(losses['charge_bce'], expected)
    # regression: Huber(delta 1) on standardised (log pT, eta, sin phi, cos phi)
    values = torch.stack([torch.log(1 / p[:, 0].abs()), p[:, 3], p[:, 1], p[:, 2]], -1)
    mean, std = torch.tensor([1.0, 0, 0, 0]), torch.tensor([0.8, 1.5, 0.7, 0.7])
    torch.testing.assert_close(losses['regression_huber'], F.huber_loss(out['regression'][on], (values - mean) / std))
    # token: mean over axes of per-axis smoothed CE, pT class weighted
    bins = litemu_blocks.token_bins(TOKEN, targets['particle_parameters'][0])[owner[on]]
    parts, start = [], 0
    for i, axis in enumerate(AXES):
        target = litemu_blocks.smoothed_targets(bins[:, i], 4, axis['smoothing'], bool(axis.get('periodic')))
        ce = -(target * F.log_softmax(out['token_logits'][on, start : start + 4], -1)).sum(-1)
        if 'class_weights' in axis:
            w = torch.tensor(axis['class_weights'])[bins[:, i]]
            parts.append((w * ce).sum() / w.sum())
        else:
            parts.append(ce.mean())
        start += 4
    torch.testing.assert_close(losses['token_ce'], sum(parts) / 3)
    torch.testing.assert_close(
        losses['signal_bce'], 0.5 * F.binary_cross_entropy_with_logits(out['signal_logit'], on.float())
    )
    loss = total(model.loss({}, targets)[0])
    loss.backward()
    assert model.encoder.registers.grad is not None and torch.isfinite(model.encoder.registers.grad).all()


def test_pt_axis_bins():
    params = torch.tensor([[1 / 1.5, 0, 1, 0, 0], [-1 / 3.0, 0, 1, 0, 0], [1 / 20.0, 0, 1, 0, 0]])
    assert litemu_blocks.token_bins({'axes': AXES[:1]}, params)[:, 0].tolist() == [0, 1, 3]


def test_registers_keep_other_initial_weights_and_shapes():
    with_reg, without = build_tracker(config()), build_tracker(config(registers=0))
    ref = dict(without.named_parameters())
    names = {n for n, _ in with_reg.named_parameters()}
    assert names - set(ref) == {'encoder.registers'} and with_reg.encoder.registers.shape == (8, 64)
    for name, parameter in with_reg.named_parameters():
        if name != 'encoder.registers':
            torch.testing.assert_close(parameter, ref[name], rtol=0, atol=0)
    inputs, _ = event(4)
    with_reg.eval()
    without.eval()
    with torch.no_grad():
        with_reg(inputs)
        a = with_reg.le2_state['encoder']
        without(inputs)
        b = without.le2_state['encoder']
    assert a.shape == b.shape and not torch.allclose(a, b)
    with torch.no_grad():
        with_reg.encoder.registers.zero_()  # registers only change the output through attention
        with_reg(inputs)
    assert with_reg.le2_state['encoder'].shape == b.shape


def test_old_token_plans_are_unchanged():
    old = {
        'axes': [
            {'name': 'qpt', 'edges': [-0.5, 0.0, 0.5]},
            {'name': 'eta', 'edges': [-1.0, 0.0, 1.0]},
            {'name': 'phi', 'edges': [-math.pi / 2, 0.0, math.pi / 2], 'periodic': True},
        ],
        'joint': False,
        'smoothing': 0.1,
    }
    model = build_tracker(
        config(token=old, readout={'signal_cut': 0.5, 'grouping': 'exact', 'min_hits': 3}, registers=0)
    )
    assert model.blocks_le2['token'][-1].out_features == 13
    inputs, targets = event(5)
    model.train()
    model(inputs)
    assert set(model.le2_state['head']) == {'signal_logit', 'token_logits'}
    assert set(model.loss({}, targets)[0]['final']['le2_token']) == {'signal_bce', 'token_ce'}


def test_candidates_without_preconditioner_equal_exact_grouping():
    rng = np.random.default_rng(1)
    readout = {'signal_cut': 0.5, 'grouping': 'exact', 'min_hits': 3}
    for trial in range(20):
        codes = rng.integers(0, 4, (50, 3))
        codes[:20] = codes[0]
        h = head(codes, rng.uniform(0.05, 0.95, 50), rng.uniform(0.05, 0.95, 50))
        found = litemu_blocks.candidates(
            TOKEN, h['signal_logit'].sigmoid().numpy(), h['token_logits'].numpy(), h['charge_logit'].numpy(), readout
        )
        mine = np.full(50, -1)
        for label, (hits, _, _) in enumerate(found):
            mine[hits] = label
        theirs = litemu_blocks.token_assignment(
            TOKEN,
            h['signal_logit'].sigmoid().numpy(),
            h['token_logits'].numpy(),
            {**litemu_blocks.DEFAULT_READOUT['token'], **readout},
        )
        np.testing.assert_array_equal(litemu_blocks.keep_large(mine, 3), theirs, err_msg=f'trial {trial}')


def run(codes, signal, charge, pre=PRE):
    h = head(codes, signal, charge)
    return litemu_blocks.candidates(
        TOKEN,
        h['signal_logit'].sigmoid().numpy(),
        h['token_logits'].numpy(),
        h['charge_logit'].numpy(),
        {**READOUT, 'precondition': pre},
    )


def test_preconditioner_split():
    codes = [(1, 1, 1)] * 6
    found = run(codes, [0.9] * 6, [0.95, 0.95, 0.95, 0.05, 0.05, 0.05])
    assert [(sorted(h.tolist()), c, q) for h, c, q in found] == [([3, 4, 5], (1, 1, 1), -1), ([0, 1, 2], (1, 1, 1), 1)]
    # not enough confident hits of one sign: no split
    found = run(codes, [0.9] * 6, [0.95, 0.95, 0.95, 0.95, 0.95, 0.05])
    assert len(found) == 1 and found[0][2] == 1
    # under split_fraction confident hits: no split
    found = run([(1, 1, 1)] * 10, [0.9] * 10, [0.95, 0.95, 0.05, 0.05] + [0.6, 0.4] * 3)
    assert len(found) == 1


def test_preconditioner_merge():
    # a 4-hit candidate (1, 1, 1) and a 2-hit fragment in the neighbouring token (1, 1, 2), same charge sign
    codes = [(1, 1, 1)] * 4 + [(1, 1, 2)] * 2
    found = run(codes, [0.9] * 6, [0.9] * 6)
    assert len(found) == 1 and sorted(found[0][0].tolist()) == list(range(6))
    # opposite charge sign: no merge, the fragment is dropped
    found = run(codes, [0.9] * 6, [0.9] * 4 + [0.1] * 2)
    assert len(found) == 1 and sorted(found[0][0].tolist()) == [0, 1, 2, 3]
    # target too small (3 hits < merge_min_target 4): no merge
    found = run([(1, 1, 1)] * 3 + [(1, 1, 2)] * 2, [0.9] * 5, [0.9] * 5)
    assert len(found) == 1 and sorted(found[0][0].tolist()) == [0, 1, 2]
    # two equally preferred neighbours: not clearly preferred, no merge
    codes = [(1, 1, 0)] * 4 + [(1, 1, 2)] * 4 + [(1, 1, 1)]
    found = run(codes, [0.9] * 9, [0.9] * 9)
    assert sorted(len(h) for h, _, _ in found) == [4, 4]
    # fragment not adjacent (two phi bins away): no merge
    found = run([(1, 1, 0)] * 4 + [(1, 1, 2)], [0.9] * 5, [0.9] * 5)
    assert sorted(found[0][0].tolist()) == [0, 1, 2, 3]


def test_validation_errors():
    with pytest.raises(ValueError, match='charge head'):
        build_tracker(config(token={k: v for k, v in TOKEN.items() if k != 'charge_weight'}))
    with pytest.raises(ValueError, match='Unknown token keys'):
        build_tracker(config(token={**TOKEN, 'gate': 1}))
    with pytest.raises(ValueError, match='class weight'):
        bad = copy.deepcopy(TOKEN)
        bad['axes'][0]['class_weights'] = [1.0]
        build_tracker(config(token=bad))
    with pytest.raises(ValueError, match='registers'):
        cfg = config()
        cfg['blocks']['graph_free'] = {'pattern': 'knn', 'k': 4, 'every': 2, 'registers': 2}
        build_tracker(cfg)


def saved_tracker(tmp_path):
    model = build_tracker(config(seed=7))
    path = tmp_path / 'tracker.ckpt'
    torch.save({'state_dict': {f'model.{k}': v for k, v in model.state_dict().items()}}, path)
    return model, path, hashlib.sha256(path.read_bytes()).hexdigest()


def test_identity_refiner_returns_the_preconditioned_candidates():
    model = build_tracker(config(refiner={'identity': True, **SMALL}))
    rng = np.random.default_rng(2)
    for trial in range(20):
        n = 60
        codes = rng.integers(0, 4, (n, 3))
        codes[:20] = codes[0]
        codes[20:22] = codes[0] + np.array([0, 0, 1]) if codes[0][2] < 3 else codes[0]
        h = head(codes, rng.uniform(0.05, 0.95, n), np.where(rng.uniform(size=n) < 0.5, 0.97, 0.03))
        state = {'nb': refiner_blocks.neighbourhoods(model, h), 'outputs': []}
        mine = refiner_blocks.nms(
            refiner_blocks.proposals(model, state, refiner_blocks.DEFAULT_READOUT), n, refiner_blocks.DEFAULT_READOUT
        )
        theirs = litemu_blocks.token_assignment(
            TOKEN,
            h['signal_logit'].sigmoid().numpy(),
            h['token_logits'].numpy(),
            {**litemu_blocks.DEFAULT_READOUT['token'], **READOUT},
            h['charge_logit'].numpy(),
        )
        np.testing.assert_array_equal(mine, theirs, err_msg=f'trial {trial}')


def test_refiner_training_step_with_charge_features(tmp_path):
    _, path, sha = saved_tracker(tmp_path)
    model = build_tracker(
        config(
            refiner={
                'tracker_checkpoint': str(path),
                'tracker_checkpoint_sha256': sha,
                'member_signal_cut': 0.0,
                **SMALL,
            }
        )
    )
    assert model.blocks_ref.input.in_features == 64 + refiner_blocks.EXTRA_FEATURES + refiner_blocks.CHARGE_FEATURES
    inputs, targets = event(3)
    with torch.no_grad():  # every hit signal so that candidates exist
        model.blocks_le2['token'][-1].bias[0] = 10.0
    model.train()
    model(inputs)
    nb = model.ref_state['nb']
    assert nb['extra'].shape[-1] == refiner_blocks.EXTRA_FEATURES + refiner_blocks.CHARGE_FEATURES
    assert nb['centres'] > 0
    loss = total(model.loss({}, targets)[0])
    assert torch.isfinite(loss)
    loss.backward()
    assert all(p.grad is None for n, p in model.named_parameters() if not n.startswith('blocks_ref.'))
