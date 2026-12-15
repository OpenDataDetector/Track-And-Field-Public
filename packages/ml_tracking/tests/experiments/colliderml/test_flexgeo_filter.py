"""Graph-free FlexGeo hit filter: builds from the released config, matches the released state dict, runs on CPU.

The fixture lists the key and shape of every tensor in release asset hitfilter_flexgeo_pu200_step24000.pt
(artifacts-maskformer-pu200-v3). Set HEPML_FLEXGEO_FILTER to a local copy of that file to also load its weights.
"""

import json
import os
from pathlib import Path

import pytest
import torch
from ml_tracking.experiments.colliderml import geometric_flex
from ml_tracking.experiments.colliderml.geometric_flex import GeometricFlexEncoder
from ml_tracking.experiments.colliderml.graph_data import FEATURES
from ml_tracking.experiments.colliderml.paper_model import (
    FLEXGEO_FILTER,
    GraphAwareHitFilter,
    build_filter,
    filter_from_checkpoint,
)
from torch.nn.attention.flex_attention import flex_attention

FIXTURE = json.loads((Path(__file__).parent / 'data' / 'flexgeo_filter_state_dict.json').read_text())


@pytest.fixture(autouse=True)
def eager_flex(monkeypatch):
    monkeypatch.setattr(geometric_flex, 'compiled_flex', flex_attention)


def released_filter():
    return build_filter(window_size=FIXTURE['config']['window_size'], encoder=FIXTURE['config']['encoder'])


def test_flexgeo_filter_matches_the_released_state_dict_keys_and_shapes():
    model = released_filter()
    assert isinstance(model, GraphAwareHitFilter)
    assert isinstance(model.encoder, GeometricFlexEncoder)
    encoder = model.encoder
    assert (encoder.dphi, encoder.deta, encoder.bands, encoder.rotary) == (
        FLEXGEO_FILTER['dphi'],
        FLEXGEO_FILTER['deta'],
        FLEXGEO_FILTER['bands'],
        FLEXGEO_FILTER['rotary'],
    )
    shapes = {key: list(value.shape) for key, value in model.state_dict().items()}
    assert shapes == FIXTURE['state_dict']


def test_flexgeo_filter_round_trips_and_runs_without_a_graph():
    torch.manual_seed(0)
    model = released_filter().eval()
    restored = filter_from_checkpoint({'config': dict(FIXTURE['config']), 'model': model.state_dict()}).eval()
    generator = torch.Generator().manual_seed(0)
    hits = 40
    inputs = {f'sihit_{name}': torch.randn(1, hits, generator=generator) for name in FEATURES}
    inputs['sihit_r'] = inputs['sihit_r'].abs() + 0.5
    inputs['sihit_valid'] = torch.ones(1, hits, dtype=torch.bool)
    assert 'graph_edge_index' not in inputs
    with torch.no_grad():
        first = model(inputs)['final']['hit_filter']['sihit_logit']
        second = restored(inputs)['final']['hit_filter']['sihit_logit']
    assert first.shape == (1, hits)
    assert torch.isfinite(first).all()
    torch.testing.assert_close(first, second)


@pytest.mark.skipif(not os.environ.get('HEPML_FLEXGEO_FILTER'), reason='set HEPML_FLEXGEO_FILTER to the released .pt')
def test_released_flexgeo_filter_weights_load_strictly():
    state = torch.load(os.environ['HEPML_FLEXGEO_FILTER'], map_location='cpu', weights_only=False)
    assert state['config']['encoder'] == 'flexgeo'
    assert state['step'] == FIXTURE['source']['step']
    model = filter_from_checkpoint(state)
    assert isinstance(model.encoder, GeometricFlexEncoder)
