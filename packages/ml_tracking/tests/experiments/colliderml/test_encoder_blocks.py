"""CPU tests for the plan's `blocks` dict (encoder_blocks: dynamic_knn) in build_tracker and load_model."""

import copy
from pathlib import Path

import pytest
import torch
from ml_tracking.experiments.colliderml import encoder_blocks, maskformer_options
from ml_tracking.experiments.colliderml.graph_attention import attention_edges
from ml_tracking.experiments.colliderml.graph_data import adapt_graph
from ml_tracking.experiments.colliderml.paper_model import build_model, encoder_mask_arguments
from ml_tracking.experiments.colliderml.pilot.infer import checkpoint as infer_checkpoint
from ml_tracking.experiments.colliderml.pilot.train.lightning_fresh import build_tracker
from ml_tracking.experiments.colliderml.pilot.train.loop import aggregate
from ml_tracking.experiments.colliderml.repair_model import configure_repair
from test_graph_pilot import example_graph  # same directory (pytest prepend import mode)

EDGEGEO_REPAIR = {
    'normalize_focal': True,
    'safe_reductions': True,
    'null_mask_weight': 5.0,
    'relational_encoder': {'variant': 'edge', 'edge_dim': 8, 'relative_geometry': True, 'persistent_edge_state': False},
}
DYN_KNN = {'dynamic_knn': {'k': 2, 'every': 2}}


def config(blocks=None, encoder_layers=4, repair=EDGEGEO_REPAIR):
    cfg = {
        'seed': 42,
        'mode': 'hybrid',
        'sparse_matching_costs': True,
        'encoder_mask': {'kind': 'graph', 'hops': 1},
        'cache_config': {'queries': 4},
        'dim': 32,
        'encoder_layers': encoder_layers,
        'decoder_layers': 2,
        'repair': repair,
    }
    if blocks is not None:
        cfg['blocks'] = blocks
    return cfg


def event():
    return adapt_graph(example_graph(), num_queries=4, truth_scope='acorn_training')


def pre_change_tracker(cfg):
    """build_tracker as it was before `blocks` existed (main at e2f8fc2)."""
    torch.manual_seed(cfg['seed'])
    model = build_model(
        mode=cfg['mode'],
        num_queries=cfg['cache_config']['queries'],
        dim=cfg['dim'],
        encoder_layers=cfg['encoder_layers'],
        decoder_layers=cfg['decoder_layers'],
        backend='flash',
        contiguous_decoder_masks=bool(cfg.get('contiguous_decoder_masks', False)),
        sparse_matching_costs=cfg.get('sparse_matching_costs', False),
        assignment_solver=cfg.get('assignment_solver', 'scipy'),
        **encoder_mask_arguments(cfg.get('encoder_mask'), cfg['mode']),
    )
    configure_repair(model, cfg['repair'])
    maskformer_options.apply(model, cfg.get('maskformer'))
    return model


def logits(model, inputs):
    model.eval()
    with torch.no_grad():
        out = model(inputs)['final']
    return out['flow_valid']['flow_logit'], out['flow_sihit_assignment']['flow_sihit_logit']


@pytest.mark.parametrize('blocks', [{'dynamic_kNN': {}}, {'dynamic_knn': {}, 'flex_headwin_typo': {}}, {'pfn': {}}])
def test_unknown_block_key_raises_and_lists_known_keys(blocks):
    with pytest.raises(ValueError, match=r"Unknown blocks keys .*known keys: \['dynamic_knn'\]"):
        build_tracker(config(blocks))


def test_pu0_encoder_blocks_build_through_the_pu0_package():
    # flex_headwin is a PU0 block (experiments/colliderml/pu0): it targets the FlexGeo encoder, dynamic_knn EdgeGeo
    with pytest.raises(ValueError, match='target different encoders'):
        build_tracker(config({'dynamic_knn': {}, 'flex_headwin': {}}))


def test_unknown_block_key_raises_in_checkpoint_loader(monkeypatch):
    cfg = {**config({'dynamic_knn': {'k': 2, 'every': 2}, 'typo': {}}), 'backend': 'torch'}
    monkeypatch.setattr(infer_checkpoint, 'read_checkpoint', lambda _: {'config': cfg, 'step': 1, 'weights': {}})
    with pytest.raises(ValueError, match='Unknown blocks keys'):
        infer_checkpoint.load_model(Path('synthetic.ckpt'), 'cpu')


def test_unknown_dynamic_knn_option_and_bad_values_raise():
    with pytest.raises(ValueError, match=r"Unknown blocks.dynamic_knn keys \['start'\]"):
        build_tracker(config({'dynamic_knn': {'k': 2, 'start': 1}}))
    with pytest.raises(ValueError, match='k >= 1'):
        build_tracker(config({'dynamic_knn': {'k': 0}}))
    with pytest.raises(ValueError, match='dynamic_knn needs the EdgeGeo'):
        build_tracker(
            config(
                DYN_KNN,
                repair={
                    **EDGEGEO_REPAIR,
                    'relational_encoder': {**EDGEGEO_REPAIR['relational_encoder'], 'persistent_edge_state': True},
                },
            )
        )
    with pytest.raises(ValueError, match='dynamic_knn needs the EdgeGeo'):
        build_tracker(config({'dynamic_knn': {'enabled': False}}, repair={'normalize_focal': True}))


@pytest.mark.parametrize('blocks', [None, {}, {'dynamic_knn': {'k': 2, 'every': 2, 'enabled': False}}])
def test_without_dynamic_knn_outputs_are_bitwise_the_pre_change_model(blocks):
    inputs, _ = event()
    reference = pre_change_tracker(config())
    model = build_tracker(config(blocks))
    assert 'forward' not in model.encoder.__dict__
    assert reference.state_dict().keys() == model.state_dict().keys()
    assert all(torch.equal(value, model.state_dict()[key]) for key, value in reference.state_dict().items())
    for a, b in zip(logits(reference, inputs), logits(model, inputs), strict=True):
        torch.testing.assert_close(a, b, rtol=0, atol=0)


def test_dynamic_knn_without_a_refresh_layer_is_the_default_forward():
    inputs, _ = event()
    control = build_tracker(config(encoder_layers=2))
    arm = build_tracker(config({'dynamic_knn': {'k': 2, 'every': 2}}, encoder_layers=2))  # refresh at 2: none
    assert 'forward' in arm.encoder.__dict__
    for a, b in zip(logits(control, inputs), logits(arm, inputs), strict=True):
        torch.testing.assert_close(a, b, rtol=0, atol=0)


def test_dynamic_knn_adds_no_parameters_and_unites_knn_from_layer_every():
    inputs, targets = event()
    control = build_tracker(config())
    arm = copy.deepcopy(build_tracker(config(DYN_KNN)))
    assert control.state_dict().keys() == arm.state_dict().keys()
    assert all(torch.equal(value, arm.state_dict()[key]) for key, value in control.state_dict().items())

    seen, block = [], arm.encoder.block

    def spy(index, x, state, edges, geometry=None):
        seen.append((index, edges.clone()))
        return block(index, x, state, edges, geometry=geometry)

    arm.encoder.block = spy
    arm.train()
    loss = aggregate(arm.loss(arm(inputs), targets)[0])
    assert torch.isfinite(loss)
    base = attention_edges(inputs['graph_edge_index'], inputs['sihit_x'].shape[1])
    assert [index for index, _ in seen] == [0, 1, 2, 3]
    assert torch.equal(seen[0][1], base) and torch.equal(seen[1][1], base)
    union = {tuple(edge) for edge in seen[2][1].T.tolist()}
    assert {tuple(edge) for edge in base.T.tolist()} < union
    assert torch.equal(seen[3][1], seen[2][1])
    hits = inputs['sihit_x'].shape[1]
    assert all(len({s for r, s in union if r == hit}) >= 3 for hit in range(hits))  # self + k = 2 neighbours
    loss.backward()
    grads = [p.grad for name, p in arm.named_parameters() if name.startswith('encoder.layers.0.')]
    assert grads and all(g is not None and torch.isfinite(g).all() for g in grads)
    arm.encoder.block = block
    assert not all(torch.equal(a, b) for a, b in zip(logits(control, inputs), logits(arm, inputs), strict=True))


def test_checkpoint_loader_applies_dynamic_knn(monkeypatch):
    inputs, _ = event()
    cfg = {**config(DYN_KNN), 'backend': 'torch', 'contiguous_decoder_masks': False}
    trained = build_tracker(cfg).eval()
    weights = {key: value.clone() for key, value in trained.state_dict().items()}
    monkeypatch.setattr(infer_checkpoint, 'read_checkpoint', lambda _: {'config': cfg, 'step': 7, 'weights': weights})
    loaded, loaded_config, step = infer_checkpoint.load_model(Path('synthetic.ckpt'), 'cpu', decoder_masks='as-trained')
    assert step == 7 and loaded_config['blocks'] == DYN_KNN and 'forward' in loaded.encoder.__dict__
    assert loaded.encoder_block_options == DYN_KNN
    for a, b in zip(logits(trained, inputs), logits(loaded, inputs), strict=True):
        torch.testing.assert_close(a, b, rtol=0, atol=0)


def test_apply_rejects_non_dict():
    with pytest.raises(ValueError, match='blocks must be a dict'):
        encoder_blocks.apply(build_tracker(config()), ['dynamic_knn'])
