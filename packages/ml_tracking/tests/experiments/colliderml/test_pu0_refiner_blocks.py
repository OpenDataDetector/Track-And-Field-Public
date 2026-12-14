"""CPU tests of the refiner arm (pu0/refiner_blocks.py): frozen tracker loading, neighbourhoods,
identity refiner == tracker tracks, matching and losses, NMS, the canonical writer path."""
import hashlib
import math

import numpy as np
import pytest
import torch
from ml_tracking.experiments.colliderml.pilot.train.lightning_fresh import build_tracker
from ml_tracking.experiments.colliderml.prediction_writer import CanonicalPredictionWriter
from ml_tracking.experiments.colliderml.pu0 import building_blocks, litemu_blocks, refiner_blocks
from test_pu0_building_blocks import event, total  # same directory (pytest prepend import mode)
from test_pu0_encoder_blocks_r3 import edgegeo_config
from tracking_core.schema import RunMeta, read_predictions

AXES = [{'name': 'qpt', 'edges': [-0.5, 0.0, 0.5]}, {'name': 'eta', 'edges': [-1.0, 0.0, 1.0]},
        {'name': 'phi', 'edges': [-math.pi / 2, 0.0, math.pi / 2], 'periodic': True}]
TOKEN = {'head': 'token', 'token': {'axes': AXES, 'joint': False, 'smoothing': 0.1},
         'readout': {'signal_cut': 0.5, 'grouping': 'exact', 'min_hits': 3}}
SMALL = {'dim': 16, 'heads': 2, 'hit_layers': 1, 'decoder_layers': 2, 'slots': 4}


def tracker_config(refiner=None, seed=42):
    blocks = {'graph_free': {'pattern': 'full'}, 'decoder_free': TOKEN}
    if refiner is not None:
        blocks['refiner'] = refiner
    cfg = edgegeo_config(blocks=blocks, seed=seed)
    cfg['maskformer'] = {'edge_features': False}
    return cfg


def saved_tracker(tmp_path, signal_bias=None, token_bias=None):
    """A token tracker checkpoint (Lightning layout). With biases: the head's last layer is zeroed and given
    these biases, so every hit has the same signal and token logits (deterministic centres)."""
    model = build_tracker(tracker_config(seed=7))
    if signal_bias is not None:
        last = model.blocks_le2['token'][-1]
        with torch.no_grad():
            last.weight.zero_()
            last.bias.copy_(torch.tensor([signal_bias, *token_bias]))
    path = tmp_path / 'tracker.ckpt'
    torch.save({'state_dict': {f'model.{k}': v for k, v in model.state_dict().items()}}, path)
    return model, path, hashlib.sha256(path.read_bytes()).hexdigest()


def refined(tmp_path, **options):
    tracker, path, sha = saved_tracker(tmp_path, *options.pop('biases', (None, None)))
    spec = {'tracker_checkpoint': str(path), 'tracker_checkpoint_sha256': sha, **SMALL, **options}
    return tracker, build_tracker(tracker_config(spec))


ONE_TOKEN = (5.0, [0, 0, 4, 0] + [0, 4, 0, 0] + [0, 0, 0, 4])  # every hit signal, token (2, 1, 3)


def test_tracker_weights_are_loaded_and_frozen(tmp_path):
    tracker, model = refined(tmp_path)
    reference = dict(tracker.named_parameters())
    for name, parameter in model.named_parameters():
        if name.startswith('blocks_ref.'):
            assert parameter.requires_grad
            continue
        assert not parameter.requires_grad, name
        torch.testing.assert_close(parameter, reference[name], rtol=0, atol=0)
    model.train()
    assert model.training and not model.encoder.training and not model.blocks_le2.training
    assert model.blocks_ref.training
    bad = {'tracker_checkpoint': str(tmp_path / 'tracker.ckpt'), 'tracker_checkpoint_sha256': '0' * 64}
    with pytest.raises(ValueError, match='sha256'):
        build_tracker(tracker_config(bad))
    with pytest.raises(ValueError, match='Unknown refiner keys'):
        build_tracker(tracker_config({'identity': True, 'gate': 0.3}))


def test_training_step_trains_only_the_refiner(tmp_path):
    inputs, targets = event(3)
    _, model = refined(tmp_path, biases=ONE_TOKEN)
    model.train()
    outputs = model(inputs)
    assert outputs == {'final': {}}
    nb = model.ref_state['nb']
    assert nb['centres'] == 1 and bool(nb['valid'].all())  # one token holds every hit
    losses = model.loss(outputs, targets)[0]
    assert set(losses) == {'layer_0', 'layer_1', 'final'}
    assert set(losses['final']['refiner']) == {'exist', 'assign', 'track', 'param'}
    loss = total(losses)
    assert torch.isfinite(loss) and loss > 0
    loss.backward()
    for name, parameter in model.named_parameters():
        if name.startswith('blocks_ref.'):
            continue
        assert parameter.grad is None, name
    grads = [p.grad for n, p in model.named_parameters() if n.startswith('blocks_ref.') and p.grad is not None]
    assert grads and all(torch.isfinite(g).all() for g in grads)


def test_loss_is_invariant_to_slot_order(tmp_path):
    inputs, targets = event(4)
    _, model = refined(tmp_path, biases=ONE_TOKEN)
    model.eval()
    with torch.no_grad():
        model(inputs)
        first = total(model.loss({}, targets)[0])
        outputs = model.ref_state['outputs']
        flip = [{'exist': o['exist'].flip(1), 'mask': o['mask'].flip(1), 'param': o['param'].flip(1)} for o in outputs]
        second = total(refiner_blocks.refiner_loss(model, {**model.ref_state, 'outputs': flip}, targets))
    torch.testing.assert_close(first, second)


def test_truth_objects_of_a_neighbourhood(tmp_path):
    inputs, targets = event(5)
    _, model = refined(tmp_path, biases=ONE_TOKEN, target_min_hits=3)
    model.eval()
    with torch.no_grad():
        model(inputs)
    masks, valid, params = refiner_blocks.neighbourhood_truth(model, model.ref_state['nb'], targets)
    # 3 targets of 6 hits, all in the one neighbourhood; 4 slots
    assert masks.shape[1] == 4 and valid[0].tolist() == [True, True, True, False]
    assert masks[0, :3].sum(-1).tolist() == [6.0, 6.0, 6.0]
    owner = litemu_blocks.hit_owner(targets)[model.ref_state['nb']['index'][0]]
    for t in range(3):
        assert len(set(owner[masks[0, t].bool()].tolist())) == 1
    assert params.shape == (1, 4, 4)


def synthetic(model, codes, signal):
    """Head outputs whose per-axis argmax gives `codes` [N, 3] (4 bins per axis) and the given signal."""
    codes = torch.as_tensor(codes)
    logits = torch.full((codes.shape[0], 12), -4.0)
    for axis in range(3):
        logits[torch.arange(codes.shape[0]), 4 * axis + codes[:, axis]] = 4.0
    signal = torch.as_tensor(signal, dtype=torch.float32)
    return {'signal_logit': torch.log(signal / (1 - signal)), 'token_logits': logits}


def identity_model():
    return build_tracker(tracker_config({'identity': True, **SMALL}))


def test_neighbourhoods_window_periodic_phi_and_member_cut():
    model = identity_model()
    codes = [(1, 1, 0)] * 3 + [(1, 1, 3)] * 2 + [(2, 2, 2)] * 2 + [(0, 1, 1)] + [(3, 3, 3)] + [(1, 1, 2)]
    signal = [0.9] * 5 + [0.9, 0.9] + [0.9] + [0.2] + [0.9]
    model.ref_spec = {**model.ref_spec, 'window': [1, 1, 1], 'central_window': [1, 1, 1], 'member_signal_cut': 0.1}
    nb = refiner_blocks.neighbourhoods(model, synthetic(model, codes, signal))
    assert nb['centres'] == 1 and nb['centre_codes'].tolist() == [[1, 1, 0]]
    members = sorted(nb['index'][0][nb['valid'][0]].tolist())
    # phi 3 wraps to the neighbour of phi 0; (2, 2, 2) and (1, 1, 2) are out of the phi window; (3, 3, 3) is out in
    # q/pT and eta; (0, 1, 1) is inside
    assert members == [0, 1, 2, 3, 4, 7]
    model.ref_spec = {**model.ref_spec, 'member_signal_cut': 0.95}
    assert refiner_blocks.neighbourhoods(model, synthetic(model, codes, signal))['valid'].sum() == 0


def test_central_window_applies_to_central_eta_bins():
    model = identity_model()
    model.ref_spec = {**model.ref_spec, 'window': [0, 0, 0], 'central_window': [0, 0, 1], 'central_eta': 1.0}
    model.ref_axes = refiner_blocks.axis_tables(AXES, model.ref_spec)
    # eta bins 1 and 2 lie inside |eta| <= 1, bins 0 and 3 do not
    assert model.ref_axes['central'][1].tolist() == [False, True, True, False]
    codes = [(1, 1, 1)] * 3 + [(1, 1, 2)] + [(1, 0, 1)] * 3 + [(1, 0, 2)]
    nb = refiner_blocks.neighbourhoods(model, synthetic(model, codes, [0.9] * 8))
    sizes = dict(zip(map(tuple, nb['centre_codes'].tolist()), nb['valid'].sum(-1).tolist(), strict=True))
    assert sizes == {(1, 1, 1): 4, (1, 0, 1): 3}


def test_identity_refiner_reproduces_the_token_tracks():
    model = identity_model()
    rng = np.random.default_rng(0)
    for trial in range(20):
        n = 60
        codes = rng.integers(0, 4, (n, 3))
        codes[: n // 2] = codes[0]  # one large track
        signal = rng.uniform(0.05, 0.95, n)
        head = synthetic(model, codes, signal)
        state = {'nb': refiner_blocks.neighbourhoods(model, head), 'outputs': []}
        mine = refiner_blocks.nms(refiner_blocks.proposals(model, state, refiner_blocks.DEFAULT_READOUT), n,
                                  refiner_blocks.DEFAULT_READOUT)
        theirs = litemu_blocks.token_assignment(TOKEN['token'], head['signal_logit'].sigmoid().numpy(),
                                                head['token_logits'].numpy(), {**litemu_blocks.DEFAULT_READOUT['token'],
                                                                               **TOKEN['readout']})
        np.testing.assert_array_equal(mine, theirs, err_msg=f'trial {trial}')


def write_and_read(outputs, inputs, targets, model, tmp_path, name):
    predictions = model.predict({'final': outputs['final']})
    # One row per hit in hit order (exclusive policy); the pseudo outputs are one-hot, so the shared policy writes the
    # same hit-track pairs in another row order.
    writer = CanonicalPredictionWriter(str(tmp_path / name), object_threshold=.3, mask_threshold=.5,
                                       assignment_policy='legacy')
    writer.add_batch({'final': {k: predictions['final'][k] for k in ('flow_valid', 'flow_sihit_assignment')}},
                     (inputs, targets))
    writer.write(RunMeta(run_id=name, implementation='test', config={}, wrote_at='2026-11-27T00:00:00+00:00'))
    return read_predictions(tmp_path / name)[0]


def test_identity_refiner_writes_the_tracker_predictions(tmp_path):
    inputs, targets = event(8)
    inputs = {**inputs, 'sihit_original_hit_id': torch.arange(inputs['sihit_valid'].shape[1])[None] + 1000}
    tracker, path, sha = saved_tracker(tmp_path, *ONE_TOKEN)
    model = build_tracker(tracker_config({'identity': True, **SMALL}))
    model.load_state_dict(tracker.state_dict(), strict=False)
    tracker.eval()
    model.eval()
    with torch.no_grad():
        ours = model(inputs)
        theirs = tracker(inputs)
    a = write_and_read(ours, inputs, targets, model, tmp_path, 'refiner')
    b = write_and_read(theirs, inputs, targets, tracker, tmp_path, 'tracker')
    np.testing.assert_array_equal(a['predicted_track_id'].to_numpy(), b['predicted_track_id'].to_numpy())
    assert (a['predicted_track_id'].to_numpy() >= 0).sum() == inputs['sihit_valid'].shape[1]


def test_eval_forward_writes_the_nms_readout(tmp_path):
    inputs, targets = event(9)
    inputs = {**inputs, 'sihit_original_hit_id': torch.arange(inputs['sihit_valid'].shape[1])[None] + 1000}
    _, model = refined(tmp_path, biases=ONE_TOKEN, readout={'exist_cut': 0.3, 'mask_cut': 0.4, 'min_hits': 3,
                                                             'keep_fraction': 0.5})
    model.eval()
    with torch.no_grad():
        outputs = model(inputs)
    expected = refiner_blocks.readout_assignment(model, model.ref_state, inputs, model.ref_spec['readout'])
    frame = write_and_read(outputs, inputs, targets, model, tmp_path, 'nms')
    np.testing.assert_array_equal(frame['predicted_track_id'].to_numpy(), expected)
    assert torch.isfinite(total(model.loss(outputs, targets)[0]))


def test_nms_each_hit_once_and_duplicates_dropped():
    readout = {'exist_cut': 0.5, 'mask_cut': 0.5, 'min_hits': 3, 'keep_fraction': 0.5, 'rank': 'exist'}
    found = [(0.9, np.array([0, 1, 2, 3])), (0.8, np.array([0, 1, 2, 3, 4])),  # duplicate: 1 of 5 hits free
             (0.7, np.array([3, 5, 6, 7])),  # 3 of 4 free: kept without hit 3
             (0.6, np.array([8, 9])),  # under min_hits
             (0.95, np.array([10, 11, 12]))]
    labels = refiner_blocks.nms(found, 14, readout)
    np.testing.assert_array_equal(labels, [1, 1, 1, 1, -1, 2, 2, 2, -1, -1, 0, 0, 0, -1])
    # rank by existence x size: the 5-hit proposal (0.8 x 5) goes first, the 4-hit duplicate is dropped
    labels = refiner_blocks.nms(found, 14, {**readout, 'rank': 'exist_x_hits'})
    np.testing.assert_array_equal(labels, [0, 0, 0, 0, 0, 2, 2, 2, -1, -1, 1, 1, 1, -1])
    with pytest.raises(ValueError, match='rank'):
        build_tracker(tracker_config({'identity': True, 'readout': {'rank': 'size'}}))


def test_absent_key_leaves_the_token_tracker_unchanged():
    model = build_tracker(tracker_config())
    assert not hasattr(model, 'blocks_ref')
    assert 'refiner' not in building_blocks.KNOWN
    with pytest.raises(ValueError, match='token head'):
        build_tracker({**edgegeo_config(blocks={'refiner': {'identity': True}})})
