"""Exercise the streaming CLI without GPU allocation or checkpoint inference."""

import hashlib
import json
import sys
from contextlib import nullcontext

import pytest
import torch
from ml_tracking.experiments.colliderml.pilot.infer import attention_graphs as cli


@pytest.mark.parametrize('local', [False, True])
@pytest.mark.parametrize('bad_checkpoint', [False, True])
def test_streaming_filter_graph_and_shared_loader(tmp_path, monkeypatch, local, bad_checkpoint):
    checkpoint = tmp_path / 'tracker.pt'
    checkpoint.write_bytes(b'tracker')
    calibration = tmp_path / 'calibration'
    calibration.mkdir()
    filter_path = calibration / 'source_checkpoint.pt'
    filter_path.write_bytes(b'filter')
    calibration_path = calibration / 'calibration.json'
    calibration_path.write_text(
        json.dumps({'checkpoint_sha256': hashlib.sha256(b'filter').hexdigest(), 'threshold': 0.5})
    )
    if bad_checkpoint:
        filter_path.write_bytes(b'different filter')
    manifest = tmp_path / 'manifest.json'
    manifest.write_text(json.dumps({'splits': {'validation': [{'path': 'graph'}]}}))
    config = {'mode': 'hybrid', 'scope': 'complete_events', 'cache_config': {'filter_dir': '/original/filter/keep'}}
    loaded = []
    edges = torch.tensor([[0, 1], [1, 2]])
    inputs = {
        'sihit_valid': torch.ones(1, 3, dtype=torch.bool),
        'graph_edge_index': edges,
        'raw_hit_ids': torch.arange(3).unsqueeze(0),
    }

    class Tracker:
        def __call__(self, data):
            assert data['sihit_valid'].shape == (1, 2)
            return {'final': {}}

        def predict(self, outputs):
            return outputs

    def load_model(path, device, decoder_masks):
        loaded.append((path, device, decoder_masks))
        return Tracker(), config, 15000

    class Filter:
        def cuda(self):
            return self

        def eval(self):
            return self

        def __call__(self, data):
            assert torch.equal(data['graph_edge_index'], edges)
            assert 'raw_hit_ids' not in data
            return {'final': {'hit_filter': {'sihit_logit': torch.tensor([[1.0, -1.0, 1.0]])}}}

    def adapt(graph, keep_ids=None, **kwargs):
        if keep_ids is None:
            return inputs, {}
        assert keep_ids.tolist() == [0, 2]
        return {**inputs, 'sihit_valid': torch.ones(1, 2, dtype=torch.bool)}, {}

    written = []

    class Writer:
        def __init__(self, path, object_threshold, mask_threshold, policy):
            assert (object_threshold, mask_threshold, policy) == (
                0.2,
                0.5,
                'shared',
            )  # the defaults (paper PU200 values)
            assert path.endswith('event17')

        def add_batch(self, predictions, batch):
            pass

        def write(self, meta):
            written.append(meta)

    monkeypatch.setattr(cli, 'load_model', load_model, raising=False)
    monkeypatch.setattr(cli, 'filter_from_checkpoint', lambda state: Filter())
    monkeypatch.setattr(cli, 'require_flash_attention', lambda what: None)
    monkeypatch.setattr(cli, 'load_graph', lambda path: {'event_id': 17, 'hit_id': torch.arange(3)})
    monkeypatch.setattr(cli, 'adapt_graph', adapt)
    monkeypatch.setattr(cli, 'CanonicalPredictionWriter', Writer)
    monkeypatch.setattr(torch, 'load', lambda *args, **kwargs: {'config': {'window_size': 1024}})
    monkeypatch.setattr(torch.Tensor, 'cuda', lambda self: self)
    monkeypatch.setattr(torch, 'autocast', lambda *args, **kwargs: nullcontext())
    for name in ('synchronize', 'reset_peak_memory_stats'):
        monkeypatch.setattr(torch.cuda, name, lambda: None)
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: True)
    monkeypatch.setattr(torch.cuda, 'get_device_name', lambda: 'test-device')
    monkeypatch.setattr(torch.cuda, 'max_memory_allocated', lambda: 0)
    monkeypatch.delenv('PILOT_LOCAL_RECORD', raising=False)
    if local:
        monkeypatch.delenv('SLURM_JOB_ID', raising=False)
        record = tmp_path / 'allocation.json'
        record.write_text(json.dumps({'execution': 'local', 'state': 'running', 'id': 'local-test'}))
        monkeypatch.setenv('PILOT_LOCAL_RECORD', str(record))
    else:
        monkeypatch.setenv('SLURM_JOB_ID', '123')
    out = tmp_path / 'out'
    monkeypatch.setattr(
        sys,
        'argv',
        [
            'mltr-infer',
            '--checkpoint',
            str(checkpoint),
            '--manifest',
            str(manifest),
            '--calibration',
            str(calibration),
            '--events',
            '1',
            '--out',
            str(out),
        ],
    )
    if bad_checkpoint:
        with pytest.raises(ValueError, match='checkpoint checksum mismatch'):
            cli.main()
        assert not written and not out.exists()
        return
    cli.main()
    assert loaded == [(checkpoint, 'cuda', 'contiguous')]
    assert len(written) == 1
    result = json.loads((out / 'result.json').read_text())
    assert result['decoder_masks'] == 'contiguous'
    assert result['job_id'] == ('local-test' if local else '123')
    assert result['filter_threshold'] == 0.5
    assert result['filter_calibration_sha256'] == cli.digest(calibration_path)
    assert result['filter_checkpoint_sha256'] == cli.digest(filter_path)
    assert result['training_step'] == 15000
    assert result['events'][0]['retained_hits'] == 2
    assert {p.name for p in out.iterdir()} == {'progress.json', 'result.json'}
