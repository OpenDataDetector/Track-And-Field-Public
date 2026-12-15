"""CPU tests of the literature-emulation round-2 blocks: X1 decoder-free training path,
X2 clustering writers (OC and the oc_aux readout), X3 edge classification + connected components, X4 binned-token
head, and the canonical predictions every writer emits."""

import math

import numpy as np
import pytest
import torch
from ml_tracking.experiments.colliderml.pilot.train.lightning_fresh import build_tracker
from ml_tracking.experiments.colliderml.prediction_writer import CanonicalPredictionWriter
from ml_tracking.experiments.colliderml.pu0 import building_blocks, litemu_blocks
from ml_tracking.experiments.colliderml.pu0.blocks_r3 import oc_loss
from test_pu0_building_blocks import event, total  # same directory (pytest prepend import mode)
from test_pu0_encoder_blocks_r3 import edgegeo_config
from tracking_core.schema import RunMeta, read_predictions

OC = {
    'decoder_free': {
        'head': 'oc',
        'oc': {'dim': 4, 'q_min': 0.1, 'noise_weight': 1.0},
        'readout': {'t_beta': 0.5, 't_d': 0.5, 'min_hits': 3},
    }
}
EDGE = {
    'decoder_free': {
        'head': 'edge',
        'edge': {'hidden': 16, 'pos_weight': 3.0},
        'readout': {'cut': 0.5, 'junction': True, 'min_hits': 3},
    }
}
AXES = [
    {'name': 'qpt', 'edges': [-0.5, 0.0, 0.5]},
    {'name': 'eta', 'edges': [-1.0, 0.0, 1.0]},
    {'name': 'phi', 'edges': [-math.pi / 2, 0.0, math.pi / 2], 'periodic': True},
]
TOKEN = {
    'decoder_free': {
        'head': 'token',
        'token': {'axes': AXES, 'joint': False, 'smoothing': 0.1},
        'readout': {'signal_cut': 0.5, 'grouping': 'exact', 'min_hits': 3},
    }
}
JOINT = {
    'decoder_free': {
        'head': 'token',
        'token': {'axes': AXES, 'joint': True},
        'readout': {'signal_cut': 0.5, 'min_hits': 3},
    }
}
HEADS = {'oc': OC, 'edge': EDGE, 'token': TOKEN, 'joint': JOINT}


def built(blocks):
    return build_tracker(edgegeo_config(blocks=blocks))


def test_decoder_free_keeps_default_initial_weights_and_drops_the_decoder_layers():
    control = build_tracker(edgegeo_config())
    for name, blocks in HEADS.items():
        model = built(blocks)
        assert len(model.decoder.decoder_layers) == 0, name
        reference = dict(control.named_parameters())
        names = [n for n, _ in model.named_parameters() if not n.startswith('blocks_le2.')]
        assert names == [n for n in reference if not n.startswith('decoder.decoder_layers.')], name
        for n, p in model.named_parameters():
            if not n.startswith('blocks_le2.'):
                torch.testing.assert_close(p, reference[n], rtol=0, atol=0)
        assert set(dict(model.named_children())) >= {'blocks_le2'}


@pytest.mark.parametrize('name', sorted(HEADS))
def test_training_forward_has_only_the_encoder_objective_and_trains_the_encoder(name):
    inputs, targets = event(3)
    model = built(HEADS[name])
    model.train()
    outputs = model(inputs)
    assert outputs == {'final': {}}
    losses, matched = model.loss(outputs, targets)
    assert list(losses) == ['final'] and list(losses['final']) == [f'le2_{HEADS[name]["decoder_free"]["head"]}']
    assert matched is targets
    loss = total(losses)
    assert torch.isfinite(loss) and loss > 0
    loss.backward()
    named = dict(model.named_parameters())
    for prefix in ('encoder.layers.0.attn', 'encoder.layers.3.dense', 'blocks_le2.'):
        grads = [
            p.grad for n, p in named.items() if n.startswith(prefix) and '.fn.values.' not in n and '.fn.bias.' not in n
        ]
        assert grads and all(g is not None and torch.isfinite(g).all() for g in grads), prefix
    assert all(p.grad is None for n, p in named.items() if n.startswith('decoder.')), 'decoder gets no gradient'


def test_oc_objective_is_the_oc_aux_loss_at_weight_one():
    inputs, targets = event(4)
    model = built(OC)
    model.train()
    model(inputs)
    head = model.le2_state['head']
    value = total(model.loss({}, targets)[0])
    torch.testing.assert_close(value, oc_loss(head['beta_logit'], head['coords'], targets, 0.1, 1.0))
    out = model.blocks_le2['oc'](model.le2_state['encoder'].float())[0]
    torch.testing.assert_close(head['coords'], out[:, 1:])


def test_oc_assignment_recovers_separated_clusters_and_drops_small_ones():
    rng = np.random.default_rng(0)
    centres = np.array([[0, 0], [5, 0], [0, 5]], dtype=float)
    sizes = [6, 5, 2]
    coords = np.concatenate(
        [c + 0.05 * rng.standard_normal((n, 2)) for c, n in zip(centres, sizes, strict=False)]
        + [rng.uniform(10, 20, (4, 2))]
    )
    beta = np.concatenate([[0.9] + [0.2] * 5, [0.8] + [0.1] * 4, [0.7, 0.1], [0.05] * 4])
    labels = litemu_blocks.oc_assignment(beta, coords, 0.5, 0.5, 3)
    np.testing.assert_array_equal(labels, [0] * 6 + [1] * 5 + [-1] * 2 + [-1] * 4)
    # t_beta above every beta: nothing is reconstructed
    assert (litemu_blocks.oc_assignment(beta, coords, 0.95, 0.5, 3) == -1).all()


def test_relational_forward_copy_is_bitwise_the_encoder_and_keeps_the_edge_state():
    inputs, _ = event(5)
    control = build_tracker(edgegeo_config())
    model = built(EDGE)
    control.eval()
    model.eval()
    captured = {}
    for net, key in ((control, 'control'), (model, 'edge')):
        net.encoder.register_forward_hook(lambda m, a, o, key=key: captured.__setitem__(key, o))
        with torch.no_grad():
            net(inputs)
    torch.testing.assert_close(captured['edge'], captured['control'], rtol=0, atol=0)
    state = model.le2_state
    assert state['edge_state'].shape == (state['edge_index'].shape[1], model.encoder.edge_dim)
    head = state['head']
    assert (head['receiver'] != head['sender']).all()
    assert head['edge_logit'].shape == head['receiver'].shape


def test_edge_labels_are_same_target_pairs():
    inputs, targets = event(6)
    model = built(EDGE)
    model.train()
    model(inputs)
    head = model.le2_state['head']
    owner = litemu_blocks.hit_owner(targets)
    label = (owner[head['receiver']] >= 0) & (owner[head['receiver']] == owner[head['sender']])
    # the fixture's target chains are true edges, noise-to-target edges are not
    assert label.sum() > 0 and (~label).sum() > 0
    logit = head['edge_logit'].float()
    weight = torch.where(label, 3.0, 1.0)
    expected = torch.nn.functional.binary_cross_entropy_with_logits(logit, label.float(), weight=weight)
    torch.testing.assert_close(total(model.loss({}, targets)[0]), expected)


def test_edge_assignment_components_and_junction_removal():
    # chain 0-1-2-3 plus a branch 1-4 (weaker); separate chain 5-6-7; 8 isolated; radius increases with index
    receiver = np.array([0, 1, 2, 1, 5, 6, 1, 2, 3, 4, 6, 7])
    sender = np.array([1, 2, 3, 4, 6, 7, 0, 1, 2, 1, 5, 6])
    prob = np.array([0.9, 0.9, 0.9, 0.7, 0.8, 0.8, 0.9, 0.9, 0.9, 0.7, 0.8, 0.8])
    radius = np.arange(9, dtype=float)
    radius[4] = 2.5
    cc = litemu_blocks.edge_assignment(receiver, sender, prob, radius, 9, 0.5, False, 3)
    np.testing.assert_array_equal(cc, [0, 0, 0, 0, 0, 1, 1, 1, -1])
    junction = litemu_blocks.edge_assignment(receiver, sender, prob, radius, 9, 0.5, True, 3)
    np.testing.assert_array_equal(junction, [0, 0, 0, 0, -1, 1, 1, 1, -1])
    high = litemu_blocks.edge_assignment(receiver, sender, prob, radius, 9, 0.85, False, 3)
    np.testing.assert_array_equal(high, [0, 0, 0, 0, -1, -1, -1, -1, -1])


def test_token_bins_smoothing_and_losses():
    token = TOKEN['decoder_free']['token']
    parameters = torch.tensor([[0.7, 1.0, 0.0, 0.5, 0.0], [-0.7, -0.5, -0.866, -1.5, 0.0]])
    bins = litemu_blocks.token_bins(token, parameters)
    # qpt 0.7 -> bin 3, eta 0.5 -> bin 2, phi = atan2(1, 0) = pi/2 -> bin 3 (right-closed edges)
    np.testing.assert_array_equal(bins.numpy(), [[3, 2, 3], [0, 0, 0]])
    target = litemu_blocks.smoothed_targets(torch.tensor([0, 3]), 4, 0.1, True)
    torch.testing.assert_close(target.sum(-1), torch.ones(2))
    torch.testing.assert_close(target[0], torch.tensor([0.9, 0.05, 0.0, 0.05]))
    edge = litemu_blocks.smoothed_targets(torch.tensor([0]), 4, 0.1, False)
    torch.testing.assert_close(edge[0], torch.tensor([0.9, 0.1, 0.0, 0.0]))
    inputs, targets = event(7)
    for blocks in (TOKEN, JOINT):
        model = built(blocks)
        model.train()
        model(inputs)
        width = model.le2_state['head']['token_logits'].shape[-1]
        assert width == (64 if blocks is JOINT else 12)
        terms = model.loss({}, targets)[0]['final']['le2_token']
        assert set(terms) == {'signal_bce', 'token_ce'} and all(torch.isfinite(v) for v in terms.values())


def test_token_assignment_exact_joint_and_dbscan():
    token = TOKEN['decoder_free']['token']
    sizes = [4, 4, 4]
    codes = [(0, 1, 2)] * 4 + [(3, 3, 0)] * 3 + [(1, 1, 1)] * 2
    logits = np.full((10, 12), -5.0)
    for row, code in enumerate(codes):
        for axis, b in enumerate(code):
            logits[row, sum(sizes[:axis]) + b] = 5.0
    signal = np.array([0.9] * 9 + [0.1])
    readout = {'signal_cut': 0.5, 'grouping': 'exact', 'eps': 1.0, 'min_hits': 3}
    labels = litemu_blocks.token_assignment(token, signal, logits, readout)
    np.testing.assert_array_equal(labels, [0] * 4 + [1] * 3 + [-1] * 3)
    dbscan = litemu_blocks.token_assignment(token, signal, logits, {**readout, 'grouping': 'dbscan', 'eps': 0.5})
    np.testing.assert_array_equal(dbscan, labels)
    joint = np.full((10, 64), -5.0)
    for row, code in enumerate(codes):
        joint[row, (code[0] * 4 + code[1]) * 4 + code[2]] = 5.0
    labels = litemu_blocks.token_assignment({**token, 'joint': True}, signal, joint, readout)
    np.testing.assert_array_equal(labels, [0] * 4 + [1] * 3 + [-1] * 3)


def write_and_read(outputs, inputs, targets, model, tmp_path, name):
    predictions = model.predict({'final': outputs['final']})
    # One row per hit in hit order (exclusive policy); the pseudo outputs are one-hot, so the shared policy writes the
    # same hit-track pairs in another row order.
    writer = CanonicalPredictionWriter(
        str(tmp_path / name), object_threshold=0.3, mask_threshold=0.5, assignment_policy='legacy'
    )
    writer.add_batch(
        {'final': {k: predictions['final'][k] for k in ('flow_valid', 'flow_sihit_assignment')}}, (inputs, targets)
    )
    writer.write(RunMeta(run_id=name, implementation='test', config={}, wrote_at='2026-11-21T00:00:00+00:00'))
    return read_predictions(tmp_path / name)[0]


@pytest.mark.parametrize('name', sorted(HEADS))
def test_eval_forward_writes_the_readout_as_canonical_predictions(name, tmp_path):
    inputs, targets = event(8)
    inputs = {**inputs, 'sihit_original_hit_id': torch.arange(inputs['sihit_valid'].shape[1])[None] + 1000}
    model = built(HEADS[name])
    model.eval()
    with torch.no_grad():
        outputs = model(inputs)
    expected = litemu_blocks.readout_assignment(model, model.le2_state, inputs, model.le2_spec['readout'])
    frame = write_and_read(outputs, inputs, targets, model, tmp_path, name)
    assert frame['hit_id'].to_list() == list(range(1000, 1000 + len(expected)))
    np.testing.assert_array_equal(frame['predicted_track_id'].to_numpy(), expected)
    # validation loss is defined in eval mode too (in-loop validation calls model.loss on the eval outputs)
    assert torch.isfinite(total(model.loss(outputs, targets)[0]))


def test_pseudo_outputs_reproduce_any_assignment_through_the_writer(tmp_path):
    inputs, targets = event(9)
    hits = inputs['sihit_valid'].shape[1]
    model = built(OC)
    rng = np.random.default_rng(1)
    assignment = litemu_blocks.keep_large(rng.integers(-1, 6, hits), 3)
    frame = write_and_read(
        {'final': litemu_blocks.pseudo_outputs(assignment, 'cpu')}, inputs, targets, model, tmp_path, 'any'
    )
    np.testing.assert_array_equal(frame['predicted_track_id'].to_numpy(), assignment)
    empty = write_and_read(
        {'final': litemu_blocks.pseudo_outputs(np.full(hits, -1), 'cpu')}, inputs, targets, model, tmp_path, 'empty'
    )
    assert (empty['predicted_track_id'].to_numpy() == -1).all()


def test_install_oc_readout_on_an_oc_aux_model(tmp_path):
    inputs, targets = event(10)
    model = build_tracker(edgegeo_config(blocks={'oc_aux': {'weight': 1.0, 'dim': 4}}))
    model.eval()
    litemu_blocks.install_oc_readout(model, {'t_beta': 0.3, 't_d': 0.7})
    with torch.no_grad():
        outputs = model(inputs)
    with torch.no_grad():
        out = model.blocks_r3['oc_aux'](model.r3_state['encoder'].float())[0]
    expected = litemu_blocks.oc_assignment(out[:, 0].sigmoid().numpy(), out[:, 1:].numpy(), 0.3, 0.7, 3)
    frame = write_and_read(outputs, inputs, targets, model, tmp_path, 'ocaux')
    np.testing.assert_array_equal(frame['predicted_track_id'].to_numpy(), expected)
    with pytest.raises(ValueError, match='oc_aux block'):
        litemu_blocks.install_oc_readout(build_tracker(edgegeo_config()), {})


def test_validation_and_composition_errors():
    with pytest.raises(ValueError, match='head must be'):
        built({'decoder_free': {'head': 'mask'}})
    with pytest.raises(ValueError, match='Unknown decoder_free keys'):
        built({'decoder_free': {'head': 'oc', 'oc': {}, 'edge': {}}})
    with pytest.raises(ValueError, match='Unknown oc readout'):
        built({'decoder_free': {'head': 'oc', 'oc': {}, 'readout': {'cut': 1}}})
    with pytest.raises(ValueError, match='smoothing'):
        built({'decoder_free': {'head': 'token', 'token': {'axes': AXES, 'joint': True, 'smoothing': 0.1}}})
    with pytest.raises(ValueError, match='compose'):
        built({**OC, 'oc_aux': {'weight': 1.0}})
    with pytest.raises(ValueError, match='RelationalEncoder'):
        built({**EDGE, 'graph_free': {'pattern': 'knn', 'k': 4, 'every': 2}})
    assert litemu_blocks.needs_parameters(TOKEN) and not litemu_blocks.needs_parameters(OC)
    assert not litemu_blocks.needs_parameters(None)


def test_decoder_free_composes_with_graph_free_encoders():
    inputs, targets = event(11)
    for pattern in ({'pattern': 'full'}, {'pattern': 'knn', 'k': 4, 'every': 2}):
        cfg = edgegeo_config(blocks={**OC, 'graph_free': pattern})
        if pattern['pattern'] == 'full':
            cfg['maskformer'] = {'edge_features': False}
        model = build_tracker(cfg)
        model.train()
        loss = total(model.loss(model(inputs), targets)[0])
        assert torch.isfinite(loss)
        loss.backward()


def test_absent_key_leaves_building_blocks_unchanged():
    model = build_tracker(edgegeo_config())
    assert not hasattr(model, 'blocks_le2') and len(model.decoder.decoder_layers) == 2
    assert 'decoder_free' not in building_blocks.KNOWN
