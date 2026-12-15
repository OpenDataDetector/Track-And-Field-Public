"""CPU checks of the curriculum stage trainer, its plan writer and the backward-transfer level list."""

import copy
import json
from pathlib import Path

import pytest
import torch
from lion_pytorch import Lion
from ml_tracking.experiments.colliderml.paper_model import build_model, encoder_mask_arguments
from ml_tracking.experiments.colliderml.pilot.score.backward_transfer import plan_levels
from ml_tracking.experiments.colliderml.pilot.train.curriculum import (
    curriculum_scheduler,
    stage_initialization,
    validate_plan,
)
from ml_tracking.experiments.colliderml.pilot.train.curriculum_plans import write_chain
from ml_tracking.experiments.colliderml.pilot.train.schedule import paper_scheduler
from ml_tracking.experiments.colliderml.repair_model import configure_repair

TINY = {'dim': 16, 'encoder_layers': 1, 'decoder_layers': 1, 'backend': 'torch'}
REPAIR = {'normalize_focal': True, 'safe_reductions': True, 'null_mask_weight': 5.0}


def curriculum_plan(**overrides):
    plan = {
        'name': 'chain_pu5',
        'mode': 'vanilla',
        'cache': 'pu5/cache.json',
        'events': 4,
        'steps': 20,
        'seed': 42,
        'curriculum': {
            'initialize_from': 'pu0/checkpoint.pt',
            'lr_peak_scale': 0.33,
            'warmup_pct': 0.1,
            'stage_index': 1,
            'earlier_levels': [{'level': 'pu0', 'cache': 'pu0/cache.json', 'raw_validation': 'pu0/raw'}],
        },
    }
    plan['curriculum'].update(overrides.pop('curriculum', {}))
    plan.update(overrides)
    return plan


def test_plan_validation_errors():
    assert validate_plan(curriculum_plan())['stage_index'] == 1
    with pytest.raises(ValueError, match='mltr-train-fresh'):
        validate_plan({'name': 'fresh', 'mode': 'vanilla'})
    with pytest.raises(ValueError, match='inside the curriculum block'):
        validate_plan(curriculum_plan(initialize_from='elsewhere.pt'))
    for bad in [
        {'lr_peak_scale': 0},
        {'lr_peak_scale': 1.5},
        {'warmup_pct': 0},
        {'warmup_pct': 1},
        {'stage_index': 0},
        {'stage_index': '1'},
        {'earlier_levels': [{'level': 'pu0'}]},
    ]:
        with pytest.raises(ValueError):
            validate_plan(curriculum_plan(curriculum=bad))
    incomplete = curriculum_plan()
    del incomplete['curriculum']['initialize_from']
    with pytest.raises(ValueError, match='requires'):
        validate_plan(incomplete)


def trajectory(scheduler, optimizer, steps):
    values = []
    for _ in range(steps):
        values.append(optimizer.param_groups[0]['lr'])
        optimizer.step()
        scheduler.step()
    return values


def test_schedule_scales_peak_and_moves_warmup():
    steps = 200
    model = torch.nn.Linear(2, 1)
    paper, paper_config = paper_scheduler(Lion(model.parameters(), lr=1e-5), steps, 'tracking')
    optimizer = Lion(model.parameters(), lr=1e-5)
    scaled, config = curriculum_scheduler(optimizer, steps, 'tracking', 0.33, 0.1)
    assert config['max'] == pytest.approx(float(paper_config['max']) * 0.33)
    assert config['initial'] == pytest.approx(float(paper_config['initial']) * 0.33)
    assert config['end'] == pytest.approx(float(paper_config['end']) * 0.33)
    assert config['pct_start'] == 0.1 and config['paper']['pct_start'] == float(paper_config['pct_start'])
    reference = trajectory(paper, paper.optimizer, steps)
    values = trajectory(scaled, optimizer, steps)
    assert values[0] == pytest.approx(reference[0] * 0.33)
    assert max(values) == pytest.approx(float(paper_config['max']) * 0.33, rel=1e-3)
    assert max(reference) == pytest.approx(float(paper_config['max']), rel=1e-3)
    assert values.index(max(values)) == pytest.approx(0.1 * steps, abs=1)
    assert reference.index(max(reference)) == pytest.approx(float(paper_config['pct_start']) * steps, abs=1)
    assert values[-1] == pytest.approx(reference[-1] * 0.33, rel=1e-3)
    assert max(values) / values[0] == pytest.approx(max(reference) / reference[0], rel=1e-3)


def stage_config(queries, **overrides):
    config = {
        'mode': 'vanilla',
        **TINY,
        'truth_scope': 'standard',
        'scope': 'complete_events',
        'seed': 42,
        'cache': f'q{queries}/cache.json',
        'cache_config': {'queries': queries, 'target_vertices': 1 if queries == 8 else 6},
        'contiguous_decoder_masks': False,
        'repair': REPAIR,
        'steps': 12,
        'name': f'stage-q{queries}',
        'pileup_collisions': 0 if queries == 8 else 5,
        'plan_sha256': 'a' * 64,
        'encoder_mask': None,
    }
    config.update(overrides)
    return config


def tiny_model(queries, encoder_mask=None, seed=42):
    torch.manual_seed(seed)
    model = build_model(mode='vanilla', num_queries=queries, **TINY, **encoder_mask_arguments(encoder_mask, 'vanilla'))
    configure_repair(model, REPAIR)
    return model


def source_checkpoint(tmp_path, step=12, **overrides):
    source = tiny_model(8)
    with torch.no_grad():
        for parameter in source.parameters():
            parameter.add_(torch.randn_like(parameter))
    path = tmp_path / 'pu0' / 'checkpoint.pt'
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            'model': source.state_dict(),
            'step': step,
            'config': stage_config(8, **overrides),
            'optimizer': {},
            'scheduler': {},
            'rng': None,
        },
        path,
    )
    return source, path


def test_initialization_expands_queries_and_records_provenance(tmp_path):
    source, checkpoint = source_checkpoint(tmp_path)
    target = tiny_model(16, seed=7)
    fresh_rows = target.decoder.initial_queries.detach().clone()
    plan = curriculum_plan(curriculum={'initialize_from': str(checkpoint)})
    config = stage_config(16)
    fields = stage_initialization(target, plan, config, plan['curriculum'])
    provenance = fields['initialization']
    assert provenance['kind'] == 'weights_only' and len(provenance['sha256']) == 64
    assert fields['source_checkpoint_sha256'] == provenance['sha256']
    assert fields['stage_index'] == 1 and fields['source_total_updates'] == 12
    assert fields['source_name'] == 'stage-q8' and fields['source_pileup_collisions'] == 0
    assert provenance['query_expansion'] == {
        'parameter': 'decoder.initial_queries',
        'source_queries': 8,
        'target_queries': 16,
        'policy': 'preserve learned prefix; retain freshly seeded additional rows',
        'target_seed': 42,
        'prediction_equivalence': False,
    }
    assert (
        provenance['source_step'] == 12
        and provenance['source_target_vertices'] == 1
        and provenance['target_vertices'] == 6
    )
    assert torch.equal(target.decoder.initial_queries[:8], source.decoder.initial_queries)
    assert torch.equal(target.decoder.initial_queries[8:], fresh_rows[8:])
    for key, value in source.state_dict().items():
        if key != 'decoder.initial_queries':
            assert torch.equal(value, target.state_dict()[key]), key
    assert json.dumps(fields)  # config.json must be serialisable


def test_initialization_refusals_leave_target_untouched(tmp_path):
    _, checkpoint = source_checkpoint(tmp_path)
    target = tiny_model(16, seed=7)
    before = copy.deepcopy(target.state_dict())
    plan = curriculum_plan(curriculum={'initialize_from': str(checkpoint)})
    for overrides, message in [
        ({'encoder_mask': {'kind': 'window', 'size': 64}}, 'encoder_mask'),
        ({'mode': 'hybrid'}, 'mode'),
    ]:
        with pytest.raises(ValueError, match=message):
            stage_initialization(target, plan, stage_config(16, **overrides), plan['curriculum'])
    with pytest.raises(ValueError, match='stage_index'):
        stage_initialization(target, plan, stage_config(16), {**plan['curriculum'], 'stage_index': 2})
    assert all(torch.equal(value, target.state_dict()[key]) for key, value in before.items())
    _, incomplete = source_checkpoint(tmp_path / 'partial', step=5)
    with pytest.raises(ValueError, match='completed previous stage'):
        stage_initialization(target, plan, stage_config(16), {**plan['curriculum'], 'initialize_from': str(incomplete)})
    with pytest.raises(ValueError, match='does not exist'):
        stage_initialization(
            target, plan, stage_config(16), {**plan['curriculum'], 'initialize_from': str(tmp_path / 'missing.pt')}
        )
    assert all(torch.equal(value, target.state_dict()[key]) for key, value in before.items())


def test_masked_source_matches_masked_target(tmp_path):
    mask = {'kind': 'window', 'size': 64}
    _, checkpoint = source_checkpoint(tmp_path, encoder_mask=mask)
    target = tiny_model(16, mask, seed=7)
    plan = curriculum_plan(curriculum={'initialize_from': str(checkpoint)})
    fields = stage_initialization(target, plan, stage_config(16, encoder_mask=mask), plan['curriculum'])
    assert fields['stage_index'] == 1
    with pytest.raises(ValueError, match='encoder_mask'):
        stage_initialization(tiny_model(16, seed=7), plan, stage_config(16), plan['curriculum'])


def fake_level(tmp_path, level, queries, vertices, validation_ids):
    root = tmp_path / level
    root.mkdir()
    (root / 'manifest.json').write_text(
        json.dumps({'raw_validation': str(root / 'raw/validation'), 'target_vertices': vertices})
    )
    cache = {
        'scope': 'complete_events',
        'config': {
            'manifest': str(root / 'manifest.json'),
            'queries': queries,
            'target_vertices': vertices,
            'filter_dir': str(root / 'filter/keep'),
            'train_events': 4,
            'validation_events': len(validation_ids),
        },
        'splits': {
            'train': [{'event_id': 100 + i, 'path': str(root / f'train-{i}.pt')} for i in range(4)],
            'validation': [{'event_id': i, 'path': str(root / f'validation-{i}.pt')} for i in validation_ids],
        },
    }
    (root / 'cache.json').write_text(json.dumps(cache))
    from ml_tracking.experiments.colliderml.pilot.train.curriculum_plans import level_record

    return level_record(level, root / 'cache.json')


def test_plan_writer_produces_a_consistent_chain(tmp_path):
    ids = [3, 1, 2]
    levels = [
        fake_level(tmp_path, 'pu0', 8, 1, ids),
        fake_level(tmp_path, 'pu5', 16, 6, ids),
        fake_level(tmp_path, 'pu10', 16, 11, ids),
    ]
    root = tmp_path / 'runs'
    mask = {'kind': 'window', 'size': 512}
    chain_path, written = write_chain(root, 'window512_s42', levels, 'vanilla', mask, 42, 10000, 30000, 0.33, 0.1)
    chain = json.loads(chain_path.read_text())
    assert chain_path == root / 'window512_s42' / 'chain.json'
    assert [stage['level'] for stage in chain['stages']] == ['pu0', 'pu5', 'pu10']
    assert all(Path(item).parent == root / 'plans' for item in written)
    first = json.loads(Path(chain['stages'][0]['plan']).read_text())
    assert 'curriculum' not in first and first['steps'] == 30000 and first['level'] == 'pu0'
    assert first['encoder_mask'] == mask and first['seed'] == 42 and first['mode'] == 'vanilla'
    assert first['calibration'] == str(tmp_path / 'pu0/filter') and first['pileup_collisions'] == 0
    assert chain['stages'][0]['kind'] == 'fresh' and chain['stages'][0]['out'] == str(root / 'window512_s42' / 'pu0')
    for index, stage in enumerate(chain['stages'][1:], start=1):
        plan = json.loads(Path(stage['plan']).read_text())
        curriculum = validate_plan(plan)
        previous = chain['stages'][index - 1]
        assert curriculum['initialize_from'] == str(Path(previous['out']) / 'checkpoint.pt')
        assert curriculum['stage_index'] == index and stage['kind'] == 'curriculum'
        assert curriculum['lr_peak_scale'] == 0.33 and curriculum['warmup_pct'] == 0.1
        assert [item['level'] for item in curriculum['earlier_levels']] == [s['level'] for s in chain['stages'][:index]]
        assert plan['steps'] == 10000 and plan['cache'] == levels[index]['cache']
        assert [item['level'] for item in plan_levels(plan)] == [s['level'] for s in chain['stages'][: index + 1]]
        assert {key: plan[key] for key in ('mode', 'encoder_mask', 'seed', 'repair')} == {
            key: first[key] for key in ('mode', 'encoder_mask', 'seed', 'repair')
        }
    assert plan_levels(first) == [
        {'level': 'pu0', 'cache': levels[0]['cache'], 'raw_validation': levels[0]['raw_validation']}
    ]
    controls = chain['controls']
    assert controls['pu0']['fresh30k']['plan'] == chain['stages'][0]['plan'] and controls['pu0']['fresh30k'].get('note')
    for level in ('pu0', 'pu5', 'pu10'):
        for label, steps in (('fresh10k', 10000), ('fresh30k', 30000)):
            control = json.loads(Path(controls[level][label]['plan']).read_text())
            assert 'curriculum' not in control and control['steps'] == steps and control['level'] == level
    assert controls['pu5']['fresh10k']['out'] == str(root / 'window512_s42' / 'controls' / 'pu5_fresh10k')
    assert chain['validation_event_ids'] == ids
    # Idempotent rerun, refusal on changed content, extension by a further level.
    write_chain(root, 'window512_s42', levels, 'vanilla', mask, 42, 10000, 30000, 0.33, 0.1)
    with pytest.raises(ValueError, match='immutable'):
        write_chain(root, 'window512_s42', levels, 'vanilla', mask, 42, 10000, 30000, 0.5, 0.1)
    with pytest.raises(ValueError, match='different stages'):
        write_chain(root, 'window512_s42', levels[:2], 'vanilla', mask, 42, 10000, 30000, 0.33, 0.1)
    extended = levels + [fake_level(tmp_path, 'pu20', 32, 21, ids)]
    write_chain(root, 'window512_s42', extended, 'vanilla', mask, 42, 10000, 30000, 0.33, 0.1)
    longer = json.loads(chain_path.read_text())
    assert longer['stages'][:3] == chain['stages'] and longer['stages'][3]['level'] == 'pu20'
    assert json.loads(Path(longer['stages'][3]['plan']).read_text())['curriculum']['initialize_from'] == str(
        root / 'window512_s42' / 'pu10' / 'checkpoint.pt'
    )


def test_plan_writer_refuses_mismatched_levels(tmp_path):
    pu0 = fake_level(tmp_path, 'pu0', 8, 1, [1, 2, 3])
    with pytest.raises(ValueError, match='event ids differ'):
        write_chain(
            tmp_path / 'runs',
            'c',
            [pu0, fake_level(tmp_path, 'pu5', 16, 6, [1, 2, 4])],
            'vanilla',
            None,
            42,
            10,
            30,
            0.33,
            0.1,
        )
    with pytest.raises(ValueError, match='shrink'):
        write_chain(
            tmp_path / 'runs',
            'c',
            [pu0, fake_level(tmp_path, 'pu5s', 4, 6, [1, 2, 3])],
            'vanilla',
            None,
            42,
            10,
            30,
            0.33,
            0.1,
        )
    with pytest.raises(ValueError, match='two levels'):
        write_chain(tmp_path / 'runs', 'c', [pu0], 'vanilla', None, 42, 10, 30, 0.33, 0.1)


def external_checkpoint(tmp_path, level, mode='vanilla', encoder_mask=None, step=30000, **overrides):
    path = tmp_path / 'external' / 'checkpoint.pt'
    path.parent.mkdir(parents=True, exist_ok=True)
    config = {
        'name': 'window512_s42',
        'mode': mode,
        'encoder_mask': encoder_mask,
        'steps': 30000,
        'seed': 42,
        'cache': level['cache'],
        'cache_config': {'queries': level['queries']},
        'plan_sha256': 'b' * 64,
        'repair': REPAIR,
    }
    config.update(overrides)
    torch.save({'model': {}, 'step': step, 'config': config}, path)
    return path


def test_plan_writer_reuses_an_external_first_stage(tmp_path):
    ids = [3, 1, 2]
    mask = {'kind': 'window', 'size': 512}
    levels = [fake_level(tmp_path, 'pu0', 8, 1, ids), fake_level(tmp_path, 'pu5', 16, 6, ids)]
    checkpoint = external_checkpoint(tmp_path, levels[0], encoder_mask=mask)
    root = tmp_path / 'runs'
    chain_path, written = write_chain(
        root, 'window512_s42', levels, 'vanilla', mask, 42, 10000, 30000, 0.33, 0.1, first_stage_checkpoint=checkpoint
    )
    chain = json.loads(chain_path.read_text())
    first, second = chain['stages']
    assert first['kind'] == 'external' and first['plan'] is None and first['out'] == str(checkpoint.parent)
    assert first['external']['checkpoint'] == str(checkpoint) and len(first['external']['sha256']) == 64
    assert first['external']['step'] == 30000 and first['external']['source_name'] == 'window512_s42'
    assert chain['first_stage_checkpoint'] == first['external']
    assert not any(Path(item).name == 'window512_s42_pu0.json' for item in written)
    plan = json.loads(Path(second['plan']).read_text())
    assert validate_plan(plan)['initialize_from'] == str(checkpoint) and plan['curriculum']['stage_index'] == 1
    assert chain['controls']['pu0']['fresh30k']['plan'] is None and chain['controls']['pu0']['fresh30k']['out'] == str(
        checkpoint.parent
    )
    assert json.loads(Path(chain['controls']['pu0']['fresh10k']['plan']).read_text())['steps'] == 10000


def test_external_first_stage_refusals(tmp_path):
    ids = [3, 1, 2]
    levels = [fake_level(tmp_path, 'pu0', 8, 1, ids), fake_level(tmp_path, 'pu5', 16, 6, ids)]
    arguments = (tmp_path / 'runs', 'c', levels, 'vanilla', None, 42, 10000, 30000, 0.33, 0.1)
    for name, kwargs, message in [
        ('incomplete', {'step': 20000}, 'declared endpoint'),
        ('mask', {'encoder_mask': {'kind': 'window', 'size': 64}}, 'mode/encoder_mask'),
        ('mode', {'mode': 'hybrid'}, 'mode/encoder_mask'),
        ('stage', {'stage_index': 1}, 'stage 0'),
        ('cache', {'cache': 'elsewhere/cache.json'}, 'different cache'),
        ('queries', {'cache_config': {'queries': 4}}, 'different cache'),
    ]:
        checkpoint = external_checkpoint(tmp_path / name, levels[0], **kwargs)
        with pytest.raises(ValueError, match=message):
            write_chain(*arguments, first_stage_checkpoint=checkpoint)
    with pytest.raises(ValueError, match='does not exist'):
        write_chain(*arguments, first_stage_checkpoint=tmp_path / 'missing.pt')
