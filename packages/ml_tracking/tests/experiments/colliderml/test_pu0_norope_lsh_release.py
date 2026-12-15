"""The no-RoPE (checkpoint.maskformer.pu0.norope_fg) and LSH (checkpoint.maskformer.pu0.emu_lsh) PU0 bundles.

Each released plan (configs/pu0_ablation) builds a model with the tensors of its bundle's weights files (count and
bytes from the bundle's MANIFEST.json). When the bundle is available locally (MODEL_SEARCH_PATH or MODEL_CACHE, as
`python scripts/models.py fetch <id>` leaves it), the s1001 member has its manifest SHA-256, loads strictly with
pilot.infer.checkpoint.load_model and runs a CPU forward pass; without the bundle that test is skipped.
"""

import hashlib
import json
import os
import tarfile
from pathlib import Path

import pytest
import torch
from ml_tracking.experiments.colliderml import geometric_flex, graph_attention
from ml_tracking.experiments.colliderml.pilot.infer import checkpoint as infer_checkpoint
from ml_tracking.experiments.colliderml.pilot.train import lightning_fresh
from pu0_tiny import CONFIGS, event  # same directory (pytest prepend import mode)
from torch.nn.attention.flex_attention import flex_attention
from tracking_core.released_models import Manifest

ROOT = Path(__file__).resolve().parents[5]
MANIFEST = Manifest(ROOT / 'models/manifest.json', search=os.environ.get('MODEL_SEARCH_PATH', ''))
# bundle id -> (first run, state_dict tensors and bytes of each weights file, from the bundle's MANIFEST.json)
BUNDLES = {
    'checkpoint.maskformer.pu0.norope_fg': ('ab_norope_fg_s1001', 309, 85677064),
    'checkpoint.maskformer.pu0.emu_lsh': ('lsh_a_s1001', 315, 85975624),
}


@pytest.fixture(autouse=True)
def eager_cpu(monkeypatch):
    torch._dynamo.reset()
    monkeypatch.setattr(geometric_flex, 'compiled_flex', flex_attention)
    # Eager CPU flex_attention inside activation checkpointing trips PyTorch's CPU device-state check.
    monkeypatch.setattr(graph_attention.CheckpointLayer, 'forward', lambda self, x, **kwargs: self.layer(x, **kwargs))


def full_config(run):
    """The released plan with the keys mltr-train adds (cache queries, sizes, backend) and the SciPy solver."""
    plan = json.loads((CONFIGS / f'{run}.json').read_text())
    return {
        **plan,
        'cache_config': {'queries': 256},
        'dim': 256,
        'encoder_layers': 12,
        'decoder_layers': 8,
        'backend': 'flash',
        'assignment_solver': 'scipy',
    }


def test_manifest_records_name_the_released_runs():
    for name, (run, _, _) in BUNDLES.items():
        record = MANIFEST.artifacts[name]
        assert (
            record['kind'] == 'checkpoint-bundle'
            and record['filename'] == f'maskformer_pu0_{name.split(".")[-1]}_step060000.tar'
        )
        runs = [member['run'] for member in record['members']]
        assert runs[0] == run and all((CONFIGS / f'{r}.json').is_file() for r in runs)
        for member in record['members']:
            plan = json.loads((CONFIGS / f"{member['run']}.json").read_text())
            assert plan['name'] == member['run'] and plan['seed'] == member['seed']


@pytest.mark.parametrize('name', list(BUNDLES))
def test_released_plan_builds_the_bundle_model(name):
    pytest.importorskip('hepattn')
    run, tensors, size = BUNDLES[name]
    config = full_config(run)
    assert not lightning_fresh.unsupported_plan_keys(json.loads((CONFIGS / f'{run}.json').read_text()))
    model = lightning_fresh.build_tracker(config)
    state = model.state_dict()
    assert len(state) == tensors
    assert sum(v.numel() * v.element_size() for v in state.values()) == size
    if name.endswith('norope_fg'):
        assert model.encoder.rotary is False
    else:
        assert model.encoder.lsh_alpha.shape == (12, 8, 2, 3) and model.encoder.lsh_regions.shape == (3, 2, 8)


@pytest.mark.data
@pytest.mark.parametrize('name', list(BUNDLES))
def test_released_member_loads_strictly_and_runs_on_cpu(name, tmp_path):
    pytest.importorskip('hepattn')
    try:
        bundle = MANIFEST.resolve(name)
    except FileNotFoundError:
        pytest.skip(f'{name} not available locally (python scripts/models.py fetch {name})')
    record = MANIFEST.artifacts[name]['members'][0]
    with tarfile.open(bundle) as tar:
        data = tar.extractfile(record['member']).read()
    assert hashlib.sha256(data).hexdigest() == record['sha256'] and len(data) == record['size_bytes']
    member = tmp_path / record['member']
    member.write_bytes(data)
    model, config, step = infer_checkpoint.load_model(member, 'cpu', decoder_masks='as-trained')
    assert step == 60000 and config['name'] == record['run']
    inputs, _ = event(1)
    with torch.no_grad():
        final = model(inputs)['final']
    values = [
        v
        for task in final.values()
        if isinstance(task, dict)
        for v in task.values()
        if torch.is_tensor(v) and v.is_floating_point()
    ]
    assert values and all(torch.isfinite(v).all() for v in values)
