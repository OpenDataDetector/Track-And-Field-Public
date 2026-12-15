"""Contiguous decoder attention masks: same outputs, honoured by the checkpoint loader and the training plan."""

import functools
import json
import sys

import pytest
import torch
from hepattn.models.attention import Attention
from ml_tracking.experiments.colliderml.graph_attention import contiguous_mask_sdpa
from ml_tracking.experiments.colliderml.native_attention import chunked_native_sdpa
from ml_tracking.experiments.colliderml.paper_model import build_model
from ml_tracking.experiments.colliderml.pilot.infer.checkpoint import decoder_mask_options, load_model
from test_paper_optimizations import fixture, flatten

TINY = dict(mode='vanilla', num_queries=4, dim=32, encoder_layers=2, decoder_layers=2, window_size=4, backend='torch')


def decoder_attention(model):
    return [
        module.attn
        for module in model.decoder.modules()
        if isinstance(module, Attention) and module.attn_type == 'torch'
    ]


def kind(function):
    if function is contiguous_mask_sdpa:
        return 'contiguous'
    if isinstance(function, functools.partial) and function.func is chunked_native_sdpa:
        return 'chunked'
    return 'default'


def test_contiguous_masks_change_no_parameter_and_match_the_default_outputs():
    torch.manual_seed(5)
    default = build_model(**TINY, contiguous_decoder_masks=False).eval()
    torch.manual_seed(5)
    contiguous = build_model(**TINY, contiguous_decoder_masks=True).eval()
    assert {kind(f) for f in decoder_attention(default)} == {'default'}
    assert {kind(f) for f in decoder_attention(contiguous)} == {'contiguous'}
    for (name, a), (other, b) in zip(default.state_dict().items(), contiguous.state_dict().items(), strict=True):
        assert name == other
        torch.testing.assert_close(a, b, rtol=0, atol=0)
    strides = []
    for module in contiguous.decoder.modules():
        if isinstance(module, Attention) and module.attn_type == 'torch':

            def recorded(q, k, v, attn_mask=None, **kwargs):
                if attn_mask is not None:
                    strides.append(attn_mask.stride(-1))
                return contiguous_mask_sdpa(q, k, v, attn_mask=attn_mask, **kwargs)

            module.attn = recorded
    inputs, targets = fixture()
    with torch.no_grad():
        a, b = flatten(default(inputs)), flatten(contiguous(inputs))
    assert any(stride != 1 for stride in strides), 'the fixture must exercise a transposed (non-contiguous) mask'
    assert a.keys() == b.keys()
    for name in a:  # fp32 on CPU: only the summation order inside SDPA may differ
        torch.testing.assert_close(a[name], b[name], rtol=1e-5, atol=1e-6)


def checkpoint(tmp_path, recorded):
    torch.manual_seed(7)
    model = build_model(
        **TINY,
        contiguous_decoder_masks=recorded.get('contiguous_decoder_masks', False),
        decoder_chunk_rows=recorded.get('decoder_chunk_rows', 0),
    )
    config = {
        'mode': 'vanilla',
        'dim': 32,
        'cache_config': {'queries': 4},
        'encoder_layers': 2,
        'decoder_layers': 2,
        'backend': 'torch',
        'encoder_mask': {'kind': 'window', 'size': 4},
        **recorded,
    }
    path = tmp_path / 'checkpoint.pt'
    torch.save({'config': config, 'model': model.state_dict(), 'step': 3}, path)
    return model.eval(), path


@pytest.mark.parametrize(
    'recorded, as_trained',
    [
        ({'contiguous_decoder_masks': False}, 'default'),
        ({'contiguous_decoder_masks': False, 'decoder_chunk_rows': 2}, 'chunked'),
        ({'contiguous_decoder_masks': True}, 'contiguous'),
        ({}, 'contiguous'),
    ],
)
def test_load_model_defaults_to_contiguous_and_keeps_the_recorded_choice_on_request(tmp_path, recorded, as_trained):
    model, path = checkpoint(tmp_path, recorded)
    fast, config, step = load_model(path, 'cpu')
    trained, _, _ = load_model(path, 'cpu', decoder_masks='as-trained')
    assert step == 3 and config.get('contiguous_decoder_masks') == recorded.get('contiguous_decoder_masks')
    assert {kind(f) for f in decoder_attention(fast)} == {'contiguous'}
    assert {kind(f) for f in decoder_attention(trained)} == {as_trained}
    inputs, _ = fixture()
    with torch.no_grad():
        reference, a, b = flatten(model(inputs)), flatten(fast(inputs)), flatten(trained(inputs))
    for name in reference:
        torch.testing.assert_close(a[name], reference[name], rtol=1e-5, atol=1e-6)
        torch.testing.assert_close(b[name], reference[name], rtol=1e-5, atol=1e-6)


def test_unknown_decoder_masks_option_is_refused():
    with pytest.raises(ValueError, match='decoder_masks'):
        decoder_mask_options({}, 'native')


def test_lightning_fresh_reads_contiguous_decoder_masks_from_the_plan(tmp_path, monkeypatch):
    from ml_tracking.experiments.colliderml.pilot.train import lightning_fresh

    class Built(Exception):
        pass

    seen = []
    build = lightning_fresh.build_tracker

    def capture(config):
        seen.append(config)
        raise Built

    index = tmp_path / 'index.json'
    index.write_text(
        json.dumps(
            {
                'scope': 'complete_events',
                'config': {'queries': 4},
                'splits': {'train': [{'path': 'event.pt'}], 'validation': []},
            }
        )
    )
    monkeypatch.setattr(lightning_fresh, 'build_tracker', capture)
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: True)
    monkeypatch.setattr(torch, 'set_num_threads', lambda threads: None)
    monkeypatch.setenv('SLURM_JOB_ID', '123')
    plan = {'name': 'p', 'cache': str(index), 'events': 1, 'steps': 10, 'seed': 42, 'mode': 'vanilla', 'repair': {}}
    for extra, expected in (
        ({}, False),
        ({'contiguous_decoder_masks': True}, True),
        ({'contiguous_decoder_masks': False}, False),
    ):
        path = tmp_path / f'plan-{expected}-{len(extra)}.json'
        path.write_text(json.dumps({**plan, **extra}))
        monkeypatch.setattr(sys, 'argv', ['mltr-train', '--config', str(path), '--out', str(tmp_path / path.stem)])
        with pytest.raises(Built):
            lightning_fresh.main()
        assert seen[-1]['contiguous_decoder_masks'] is expected
    base = {
        'seed': 42,
        'mode': 'vanilla',
        'cache_config': {'queries': 4},
        'repair': {},
        'encoder_mask': None,
        'dim': 32,
        'encoder_layers': 1,
        'decoder_layers': 1,
    }
    default = build(base)
    assert {kind(f) for f in decoder_attention(default)} == {'default'}
    switched = build({**base, 'contiguous_decoder_masks': True})
    assert {kind(f) for f in decoder_attention(switched)} == {'contiguous'}
    for (name, a), (other, b) in zip(default.state_dict().items(), switched.state_dict().items(), strict=True):
        assert name == other
        torch.testing.assert_close(a, b, rtol=0, atol=0)
