"""The PU0 configuration families (configs/pu0_ablation) in mltr-train and in load_model.

data/pu0_tiny_pins.json holds, per family, the initial parameter sha256 and the loss terms of one training forward of
the tiny tracker of pu0_tiny, computed with the training code of the released checkpoints (the private tree of the
family's code record, with pu0_tiny.py unchanged on its path).
"""

import hashlib
import json
from pathlib import Path

import pytest
import torch
from ml_tracking.experiments.colliderml import geometric_flex, graph_attention
from ml_tracking.experiments.colliderml.pilot.infer import checkpoint as infer_checkpoint
from ml_tracking.experiments.colliderml.pilot.train import lightning_fresh
from ml_tracking.experiments.colliderml.pu0 import build as pu0_build
from ml_tracking.experiments.colliderml.pu0 import refiner_blocks
from ml_tracking.experiments.colliderml.pu0.building_blocks import set_targets
from pu0_tiny import CONFIGS, FAMILIES, event, run_family, tiny_config  # same directory (pytest prepend import mode)
from torch.nn.attention.flex_attention import flex_attention

PINS = json.loads((Path(__file__).parent / 'data' / 'pu0_tiny_pins.json').read_text())


@pytest.fixture(autouse=True)
def eager_cpu(monkeypatch):
    torch._dynamo.reset()
    monkeypatch.setattr(geometric_flex, 'compiled_flex', flex_attention)
    # Eager CPU flex_attention inside activation checkpointing trips PyTorch's CPU device-state check.
    monkeypatch.setattr(graph_attention.CheckpointLayer, 'forward', lambda self, x, **kwargs: self.layer(x, **kwargs))


def test_every_family_has_a_pin():
    assert sorted(PINS) == sorted(FAMILIES)


@pytest.mark.parametrize('family', sorted(FAMILIES))
def test_tiny_family_equals_the_training_code_of_its_release(family, tmp_path):
    result = run_family(family, lightning_fresh.build_tracker, set_targets, tmp_path)
    pinned = PINS[family]
    assert result['sha256'] == pinned['sha256']
    if 'terms' in pinned:
        assert sorted(result['terms']) == sorted(pinned['terms'])
        for key, value in pinned['terms'].items():
            assert result['terms'][key] == pytest.approx(value, rel=1e-5, abs=1e-7), key


def test_refiner_accepts_the_plan_checkpoint_and_its_released_weights_export(tmp_path):
    plan = json.loads((CONFIGS / 'ref_c_lion08_60k_s1001.json').read_text())
    spec = plan['blocks']['refiner']
    accepted = refiner_blocks.accepted_sha256(spec)
    # The models/manifest.json member exported from the frozen tracker's checkpoint (source_sha256).
    assert spec['tracker_checkpoint_sha256'] in accepted and len(accepted) == 2
    other = tmp_path / 'other.ckpt'
    other.write_bytes(b'not the tracker')
    with pytest.raises(ValueError, match='neither'):
        refiner_blocks.resolve_tracker(spec, other, tmp_path)
    with pytest.raises(FileNotFoundError, match='--tracker-checkpoint'):
        refiner_blocks.resolve_tracker(spec, tmp_path / 'missing.ckpt', tmp_path)


def test_recorded_code_names_the_pu0_modules():
    plan = json.loads((CONFIGS / 'ahr_d_lion05_60k_s1001.json').read_text())
    names = set(lightning_fresh.training_code_sha256({**plan, 'cache_config': {'queries': 8}}))
    assert {
        'building_blocks.py',
        'blocks_r3.py',
        'encoder_blocks.py',
        'litemu_blocks.py',
        'refiner_blocks.py',
        'model_options.py',
        'param_sidecars.py',
    } <= names
    default = json.loads((CONFIGS / 'ab_default_eg_s1001.json').read_text())
    assert not pu0_build.is_pu0(default)
    assert not {'building_blocks.py', 'model_options.py'} & set(lightning_fresh.training_code_sha256(default))


@pytest.mark.parametrize('family', ['emu_tok', 'emu_ahr', 'hinge_eg', 'no_edge_features_eg', 'feat_d1nc_eg'])
def test_load_model_rebuilds_a_pu0_checkpoint_strictly(family, tmp_path):
    plan = json.loads((CONFIGS / f'{FAMILIES[family]}.json').read_text())
    config = tiny_config(plan)
    refiner = (config.get('blocks') or {}).get('refiner')
    if refiner:
        tracker = lightning_fresh.build_tracker(
            {**config, 'blocks': {k: v for k, v in config['blocks'].items() if k != 'refiner'}}
        )
        path = tmp_path / 'tracker.ckpt'
        torch.save({'state_dict': {f'model.{k}': v for k, v in tracker.state_dict().items()}}, path)
        refiner.update(
            tracker_checkpoint=str(path), tracker_checkpoint_sha256=hashlib.sha256(path.read_bytes()).hexdigest()
        )
    model = lightning_fresh.build_tracker(config)
    with torch.no_grad():
        for parameter in model.parameters():  # weights that differ from any initialisation
            parameter.add_(0.01 * torch.randn_like(parameter))
    ckpt = tmp_path / 'run.ckpt'
    torch.save(
        {
            'state_dict': {f'model.{k}': v for k, v in model.state_dict().items()},
            'pilot': {'config': {**config, 'backend': 'flash'}, 'step': 7},
        },
        ckpt,
    )
    loaded, _, step = infer_checkpoint.load_model(ckpt, 'cpu', decoder_masks='as-trained')
    assert step == 7
    for key, value in model.state_dict().items():
        assert torch.equal(loaded.state_dict()[key], value), key
    if family == 'feat_d1nc_eg':  # the widened input net needs the cluster columns of the sidecars
        first = [
            next(m for m in net.input_nets[0].net.modules() if isinstance(m, torch.nn.Linear))
            for net in (loaded, model)
        ]
        assert first[0].in_features == first[1].in_features == len(model.input_nets[0].fields)
        return
    inputs, _ = event(1)
    model.eval()
    with torch.no_grad():
        expected, out = model(inputs)['final'], loaded(inputs)['final']
    for task, values in expected.items():
        for key, value in values.items():
            if torch.is_tensor(value):
                assert torch.equal(out[task][key], value), (task, key)
