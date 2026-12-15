"""CPU tests for protocol-mapped parameter initialisation (`mapped_init`), including arm F5 `dec4`."""

import pytest
import torch
from lion_pytorch import Lion
from ml_tracking.experiments.colliderml.pilot.train.lightning_fresh import build_tracker
from ml_tracking.experiments.colliderml.pilot.train.loop import aggregate
from ml_tracking.experiments.colliderml.pilot.train.optimizer import parameter_groups
from ml_tracking.experiments.colliderml.pu0 import mapped_init


def build_optimizer(model, config):
    """Lion over the plan's parameter groups, as PilotTracker.configure_optimizers builds it."""
    return Lion(parameter_groups(model, config.get('optimizer')), lr=1e-5, weight_decay=1e-5)


EDGEGEO_DEFAULT = {
    'seed': 1001,
    'mode': 'hybrid',
    'dim': 256,
    'encoder_layers': 12,
    'decoder_layers': 8,
    'cache_config': {'queries': 256},
    'sparse_matching_costs': True,
    'assignment_solver': 'lap1015_late',
    'encoder_mask': {'kind': 'graph', 'hops': 1},
    'repair': {
        'chunked_mask_loss': 64,
        'normalize_focal': True,
        'null_mask_weight': 5.0,
        'parallel_matching': 9,
        'relational_encoder': {
            'edge_dim': 32,
            'persistent_edge_state': False,
            'relative_geometry': True,
            'variant': 'edge',
        },
        'safe_reductions': True,
    },
    'optimizer': {'weight_decay': 1.0, 'decay': 'blocks'},
}


@pytest.mark.parametrize('seed', [42, 1001])
def test_dec4_mapped_init_matches_default_on_every_shared_tensor(seed):
    default_cfg = {**EDGEGEO_DEFAULT, 'seed': seed}

    # Baseline check: without mapped_init, plain rebuild shifts 93 of 357 shared parameters.
    default_model = build_tracker(default_cfg)
    default_post_rng = torch.get_rng_state().clone()

    plain_dec4 = build_tracker({**default_cfg, 'decoder_layers': 4})
    plain_report = mapped_init.verify_shared_tensors_equal(default_model, plain_dec4)
    assert plain_report['shared_parameter_count'] == 357
    assert len(plain_report['unequal_parameters']) == 93
    assert not plain_report['all_shared_bitwise_equal']
    del plain_dec4

    # Protocol mapped_init: every shared parameter and state_dict entry must be bitwise equal.
    dec4_cfg = {
        **default_cfg,
        'decoder_layers': 4,
        'mapped_init': {'kind': 'canonical_default'},
    }
    dec4_model = build_tracker(dec4_cfg)
    dec4_post_rng = torch.get_rng_state().clone()

    report = mapped_init.verify_shared_tensors_equal(default_model, dec4_model)
    assert report['default_parameter_count'] == 445
    assert report['arm_parameter_count'] == 357
    assert report['shared_parameter_count'] == 357
    assert report['arm_only_parameters'] == []
    assert len(report['default_only_parameters']) == 88
    assert all(
        name.startswith(tuple(f'decoder.decoder_layers.{idx}.' for idx in range(4, 8)))
        for name in report['default_only_parameters']
    )
    assert report['unequal_parameters'] == []
    assert report['unequal_buffers'] == []
    assert report['all_shared_bitwise_equal']

    # Also verify full state_dict (including tasks.* parameter aliases) and shared Parameter identity.
    default_sd = default_model.state_dict()
    dec4_sd = dec4_model.state_dict()
    assert len(default_sd) == 453 and len(dec4_sd) == 365
    assert set(dec4_sd) < set(default_sd)
    assert all(torch.equal(default_sd[key], value) for key, value in dec4_sd.items())
    for task_a, task_b in zip(dec4_model.tasks, dec4_model.decoder.tasks, strict=True):
        assert task_a is task_b
        for param_a, param_b in zip(task_a.parameters(), task_b.parameters(), strict=True):
            assert param_a is param_b

    # Post-build RNG state matches the 8-layer default so downstream hooks see identical RNG.
    assert torch.equal(default_post_rng, dec4_post_rng)

    # Explicit parameter map and provenance metadata are recorded on the model.
    assert len(dec4_model.parameter_map) == 357
    assert all(k == v for k, v in dec4_model.parameter_map.items())
    assert dec4_model.omitted_canonical_parameters == report['default_only_parameters']
    prov = dec4_model.mapped_init_provenance
    assert prov['kind'] == 'canonical_default'
    assert prov['canonical_decoder_layers'] == 8 and prov['target_decoder_layers'] == 4
    assert prov['mapped_parameter_count'] == 357 and prov['omitted_parameter_count'] == 88
    assert prov['canonical_initial_parameter_sha256'] == mapped_init.parameter_sha256(default_model)


def test_stored_canonical_init_file_matches_in_memory_and_validates_metadata(tmp_path):
    tiny_default = {
        **EDGEGEO_DEFAULT,
        'seed': 1002,
        'dim': 64,
        'encoder_layers': 3,
        'decoder_layers': 4,
        'cache_config': {'queries': 16},
        'assignment_solver': 'scipy',
        'repair': {
            **EDGEGEO_DEFAULT['repair'],
            'parallel_matching': 1,
            'relational_encoder': {**EDGEGEO_DEFAULT['repair']['relational_encoder'], 'edge_dim': 8},
        },
    }
    store_path = tmp_path / 'canonical_s1002.pt'
    saved = mapped_init.save_canonical_init(
        tiny_default, store_path, canonical_encoder_layers=3, canonical_decoder_layers=4
    )
    assert len(saved['file_sha256']) == 64

    ref_model = build_tracker(tiny_default)
    in_mem = build_tracker(
        {
            **tiny_default,
            'decoder_layers': 2,
            'mapped_init': {'kind': 'canonical_default', 'canonical_encoder_layers': 3, 'canonical_decoder_layers': 4},
        }
    )
    from_file = build_tracker(
        {
            **tiny_default,
            'decoder_layers': 2,
            'mapped_init': {
                'kind': 'canonical_default',
                'canonical_encoder_layers': 3,
                'canonical_decoder_layers': 4,
                'canonical_state_path': str(store_path),
            },
        }
    )
    assert mapped_init.verify_shared_tensors_equal(ref_model, from_file)['all_shared_bitwise_equal']
    assert all(torch.equal(a, b) for a, b in zip(in_mem.parameters(), from_file.parameters(), strict=True))
    assert from_file.mapped_init_provenance['canonical_file_sha256'] == saved['file_sha256']

    with pytest.raises(ValueError, match='seed'):
        build_tracker(
            {
                **tiny_default,
                'seed': 9999,
                'decoder_layers': 2,
                'mapped_init': {
                    'kind': 'canonical_default',
                    'canonical_encoder_layers': 3,
                    'canonical_decoder_layers': 4,
                    'canonical_state_path': str(store_path),
                },
            }
        )


def test_mapped_init_composes_with_post_base_blocks():
    base = {
        **EDGEGEO_DEFAULT,
        'seed': 77,
        'dim': 64,
        'encoder_layers': 2,
        'decoder_layers': 4,
        'cache_config': {'queries': 16},
        'assignment_solver': 'scipy',
        'repair': {
            **EDGEGEO_DEFAULT['repair'],
            'parallel_matching': 1,
            'relational_encoder': {**EDGEGEO_DEFAULT['repair']['relational_encoder'], 'edge_dim': 8},
        },
        'blocks': {'infonce': {'weight': 0.1, 'dim': 16, 'tau': 0.1, 'negatives': 8}},
    }
    ref = build_tracker(base)
    arm = build_tracker(
        {
            **base,
            'decoder_layers': 2,
            'mapped_init': {'kind': 'canonical_default', 'canonical_encoder_layers': 2, 'canonical_decoder_layers': 4},
        }
    )
    report = mapped_init.verify_shared_tensors_equal(ref, arm)
    assert report['all_shared_bitwise_equal']
    assert any(name.startswith('blocks.infonce.') for name in arm.state_dict())


def test_default_plan_without_mapped_init_is_unchanged():
    from ml_tracking.experiments.colliderml.paper_model import build_model, encoder_mask_arguments
    from ml_tracking.experiments.colliderml.repair_model import configure_repair

    cfg = {**EDGEGEO_DEFAULT, 'seed': 1001}
    torch.manual_seed(cfg['seed'])
    ref = build_model(
        mode=cfg['mode'],
        num_queries=cfg['cache_config']['queries'],
        dim=cfg['dim'],
        encoder_layers=cfg['encoder_layers'],
        decoder_layers=cfg['decoder_layers'],
        backend='flash',
        contiguous_decoder_masks=False,
        sparse_matching_costs=cfg['sparse_matching_costs'],
        assignment_solver=cfg['assignment_solver'],
        **encoder_mask_arguments(cfg['encoder_mask'], cfg['mode']),
    )
    configure_repair(ref, cfg['repair'])
    ref_rng = torch.get_rng_state().clone()

    built = build_tracker(cfg)
    built_rng = torch.get_rng_state().clone()
    assert not hasattr(built, 'mapped_init_provenance')
    assert torch.equal(ref_rng, built_rng)
    assert all(torch.equal(a, b) for a, b in zip(ref.parameters(), built.parameters(), strict=True))


def test_mapped_init_validation_rejects_bad_options():
    base = {
        'seed': 42,
        'mode': 'vanilla',
        'cache_config': {'queries': 16},
        'repair': {},
        'encoder_mask': None,
        'dim': 64,
        'encoder_layers': 2,
        'decoder_layers': 2,
    }
    for bad in (
        'canonical_default',
        {'kind': 'wrong'},
        {'kind': 'canonical_default', 'unknown': 1},
        {'kind': 'canonical_default', 'canonical_decoder_layers': 1},
        {'kind': 'canonical_default', 'canonical_state_path': '   '},
    ):
        with pytest.raises(ValueError):
            build_tracker({**base, 'mapped_init': bad})


def test_dec4_cpu_forward_prefix_equivalence_and_update():
    cfg8 = {
        **EDGEGEO_DEFAULT,
        'seed': 1001,
        'dim': 64,
        'encoder_layers': 2,
        'decoder_layers': 4,
        'cache_config': {'queries': 16},
        'assignment_solver': 'scipy',
        'repair': {
            **EDGEGEO_DEFAULT['repair'],
            'parallel_matching': 1,
            'relational_encoder': {**EDGEGEO_DEFAULT['repair']['relational_encoder'], 'edge_dim': 8},
        },
    }
    cfg_half = {
        **cfg8,
        'decoder_layers': 2,
        'mapped_init': {'kind': 'canonical_default', 'canonical_encoder_layers': 2, 'canonical_decoder_layers': 4},
    }
    full_model = build_tracker(cfg8).train()
    half_model = build_tracker(cfg_half).train()

    hits, particles, queries = 24, 5, 16
    gen = torch.Generator().manual_seed(123)
    inputs = {f'sihit_{name}': torch.randn(1, hits, generator=gen) for name in ('x', 'y', 'z', 'eta', 'u', 'v', 's')}
    inputs.update(
        sihit_r=torch.rand(1, hits, generator=gen) * 500.0 + 20.0,
        sihit_phi=torch.rand(1, hits, generator=gen) * 6.0 - 3.0,
        sihit_valid=torch.ones(1, hits, dtype=torch.bool),
        graph_edge_index=torch.randint(0, hits, (2, 60), generator=gen),
    )
    with torch.no_grad():
        out_full = full_model(inputs)
        out_half = half_model(inputs)

    # Layer_0..layer_1 outputs match identically, and half_model's final mask logits (after 2 decoder layers)
    # match full_model's layer_2 mask logits (after decoder layer 1).
    for layer_key, ref_key in (('layer_0', 'layer_0'), ('layer_1', 'layer_1'), ('final', 'layer_2')):
        assert 'flow_sihit_assignment' in out_half[layer_key] and 'flow_sihit_assignment' in out_full[ref_key]
        for task_name in set(out_half[layer_key]) & set(out_full[ref_key]):
            val_half, val_full = out_half[layer_key][task_name], out_full[ref_key][task_name]
            if isinstance(val_half, dict):
                for tensor_key, value in val_half.items():
                    assert torch.equal(value, val_full[tensor_key])
            else:
                assert torch.equal(val_half, val_full)

    # Run a full training loss + backward + Lion optimizer step on CPU.
    half_model.train()
    owner = torch.randint(0, particles, (hits,), generator=gen)
    masks = torch.zeros(1, queries, hits, dtype=torch.bool)
    masks[0, owner, torch.arange(hits)] = True
    valid = torch.zeros(1, queries, dtype=torch.bool)
    valid[0, :particles] = True
    targets = {
        'particle_valid': valid,
        'particle_sihit_valid': masks,
        'sihit_valid': inputs['sihit_valid'],
    }
    optimizer = build_optimizer(half_model, cfg_half)
    groups = parameter_groups(half_model, cfg_half['optimizer'])
    assert [g['weight_decay'] for g in groups] == [1.0, 0.0]

    outputs = half_model(inputs)
    assert set(outputs) == {'layer_0', 'layer_1', 'final'}
    losses, _ = half_model.loss(outputs, targets)
    total = aggregate(losses)
    assert torch.isfinite(total)
    before = [p.detach().clone() for p in half_model.parameters()]
    total.backward()
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in half_model.parameters())
    optimizer.step()
    assert any(not torch.equal(old, new) for old, new in zip(before, half_model.parameters(), strict=True))
