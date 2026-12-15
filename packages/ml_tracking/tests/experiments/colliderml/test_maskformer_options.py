import pytest
import torch
from ml_tracking.experiments.colliderml import maskformer_options
from ml_tracking.experiments.colliderml.pilot.train.lightning_fresh import build_tracker

BASE = {
    'seed': 42,
    'mode': 'vanilla',
    'cache_config': {'queries': 16},
    'repair': {},
    'encoder_mask': None,
    'dim': 256,
    'encoder_layers': 2,
    'decoder_layers': 2,
}


def test_no_options_is_the_published_model():
    reference = build_tracker(BASE).state_dict()
    tracker = build_tracker({**BASE, 'maskformer': {}}).state_dict()
    assert reference.keys() == tracker.keys()
    assert all(torch.equal(reference[key], tracker[key]) for key in reference)


def test_unidirectional_decoder_drops_only_the_hit_side_update_and_keeps_shared_init():
    reference = build_tracker(BASE).state_dict()
    model = build_tracker({**BASE, 'maskformer': {'bidirectional_ca': False}})
    state = model.state_dict()
    removed = set(reference) - set(state)
    assert removed and all('.kv_ca.' in key or '.kv_dense.' in key for key in removed)
    assert all(torch.equal(reference[key], value) for key, value in state.items())
    assert not any(layer.bidirectional_ca for layer in model.decoder.decoder_layers)


def test_loss_weights_set_loss_and_matching_cost():
    model = build_tracker({**BASE, 'maskformer': {'loss_weights': {'mask_focal': 25}}})
    masks = [task for task in model.tasks if 'mask_focal' in task.losses]
    assert masks and all(task.losses['mask_focal'] == 25.0 == task.costs['mask_focal'] for task in masks)
    with pytest.raises(ValueError, match='No task has a loss'):
        maskformer_options.apply(model, {'loss_weights': {'nonexistent': 1.0}})
    with pytest.raises(ValueError, match='Unknown maskformer options'):
        maskformer_options.apply(model, {'dynamic_queries': True})
