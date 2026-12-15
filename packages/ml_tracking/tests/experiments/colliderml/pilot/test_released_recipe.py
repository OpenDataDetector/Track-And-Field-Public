"""The training recipe of the released PU200 checkpoints in mltr-train.

The pinned numbers were computed with the training code that produced the released checkpoints (the private
training trees named in the plans' code records) on the same inputs: parameter groups, the LR of every update listed,
the spike-guard decisions on the synthetic norm sequence below, and the pT-weighted mask loss and its gradient.
"""

import json
import math
from pathlib import Path

import lightning as L
import pytest
import torch
from ml_tracking.experiments.colliderml import target_weights
from ml_tracking.experiments.colliderml.pilot.train import lightning_fresh, restart, spike_guard
from ml_tracking.experiments.colliderml.pilot.train.optimizer import block_of, parameter_groups

CONFIGS = Path(__file__).resolve().parents[6] / 'configs'
RELEASED = sorted((CONFIGS / 'maskformer').glob('*.json'))


def plan(name):
    return json.loads((CONFIGS / 'maskformer' / f'{name}.json').read_text())


def test_check_plan_accepts_every_released_pu200_plan_and_still_refuses_unknown_keys():
    # the 23 released trackers, the restart parent hsc_fg_pu200_bg2_s42, and the first stage of the four runs that
    # were continued from their own checkpoint with contiguous decoder masks
    stage1 = sorted((CONFIGS / 'maskformer' / 'stage1').glob('*.json'))
    assert len(RELEASED) == 24 and len(stage1) == 4
    for path in RELEASED + stage1:
        lightning_fresh.check_plan(json.loads(path.read_text()))
    base = plan('pl_va_pu200_w2048_ft_published')
    assert lightning_fresh.unsupported_plan_keys({**base, 'typo_steps': 5}) == ['typo_steps']
    assert lightning_fresh.unsupported_plan_keys(
        {**base, 'spike_guard': {**base['spike_guard'], 'val_gate': True}}
    ) == ['spike_guard.val_gate']
    assert lightning_fresh.unsupported_plan_keys({**base, 'optimizer': {'weight_decay': 1.0, 'decay': 'layers'}}) == [
        "optimizer.decay='layers'"
    ]
    assert lightning_fresh.unsupported_plan_keys({**base, 'optimizer': {'kind': 'adamw'}}) == ["optimizer.kind='adamw'"]
    assert lightning_fresh.unsupported_plan_keys({**base, 'blocks': {'graph_freee': {}}}) == ['blocks.graph_freee']
    assert lightning_fresh.unsupported_plan_keys({**base, 'blocks': {'graph_free': {'radius': 1}}}) == [
        'blocks.graph_free.radius'
    ]
    assert lightning_fresh.unsupported_plan_keys({**base, 'switches': {'recall_cost': {'weight': 0.2}}})[0].startswith(
        'switches ('
    )
    assert lightning_fresh.unsupported_plan_keys({**base, 'dim': 128}) == ['dim=128 (this trainer uses 256)']
    with pytest.raises(ValueError, match='does not apply these plan keys: typo_steps'):
        lightning_fresh.check_plan({**base, 'typo_steps': 5})


def test_pu0_ablation_plans_are_accepted_except_the_dynamic_query_runs():
    pu0 = sorted((CONFIGS / 'pu0_ablation').glob('*.json'))
    assert len(pu0) == 284
    refused = {}
    for path in pu0:
        unsupported = lightning_fresh.unsupported_plan_keys(json.loads(path.read_text()))
        if unsupported:
            refused[path.stem] = unsupported
    # The dynamic-query emulations (hepattn 1df05cc, mode vanilla_dq) are not ported.
    assert sorted(refused) == [f'le1_v62606_s{s}' for s in (1001, 1002, 1003)] + [
        f'le3_v6_t0.1_q256_lr05_s{s}' for s in (1001, 1002, 1003, 1004, 1005)
    ]
    assert all(keys == ['dynamic_queries', 'losses', "mode='vanilla_dq'"] for keys in refused.values()), refused


def build(name):
    """The plan's tracker with 32 queries and the SciPy solver (the parameters do not depend on either)."""
    pytest.importorskip('hepattn')
    config = plan(name)
    config = {
        **config,
        'cache_config': {**config['cache_config'], 'queries': 32},
        'switches': None,
        'hit_features': None,
        'assignment_solver': 'scipy',
    }
    return lightning_fresh.build_tracker(config), config


@pytest.mark.parametrize(
    'name, decayed, others',
    [
        ('pl_va_pu200_w2048_ft_published', 128, 173),
        ('pl_fg_pu200_bg2_s42', 128, 173),
        ('pl_eg_pu200_bg2_s42', 128, 317),
        ('pl_eg_pu200_dynknn_s42', 128, 317),
    ],
)
def test_weight_decay_goes_to_the_block_weight_matrices_only(name, decayed, others):
    model, config = build(name)
    groups = parameter_groups(model, config['optimizer'])
    assert [(len(g['params']), g['weight_decay']) for g in groups] == [(decayed, 1.0), (others, 0.0)]
    names = {id(p): n for n, p in model.named_parameters()}
    for parameter in groups[0]['params']:
        assert parameter.ndim == 2 and block_of(names[id(parameter)]) in {
            'enc_dense',
            'enc_attn',
            'dec_dense',
            'dec_attn',
        }
    undecayed = [names[id(p)] for p in groups[1]['params']]
    assert not any(
        n.startswith('input_nets.') or n.startswith('decoder.initial_queries')
        for n in [names[id(p)] for p in groups[0]['params']]
    )
    assert any(n.endswith('bias') for n in undecayed)
    if 'eg' in name:  # the EdgeGeo attention's values / edge-bias projections are not decayed
        assert any('.attn.fn.values.' in n for n in undecayed) and any('.attn.fn.bias.' in n for n in undecayed)
    # without the key: one group, weight decay 1e-5 (train.fresh)
    assert [g['weight_decay'] for g in parameter_groups(model, None)] == [1e-5]


# LR of the released training code at these update indices (WSD in absolute updates, end_factor 0, lr_scale 2;
# restart_warmup {start 63000, steps 1000} for the window-4096 edge-filter fine-tune).
PINNED_LR = {
    'pl_va_pu200_w4096_ft_edgefilter_rw': {
        0: 2e-05,
        1: 2.0053333333333333e-05,
        750: 6.0000000000000015e-05,
        1499: 9.994666666666668e-05,
        1500: 0.0001,
        62999: 0.0001,
        63000: 1.0000000000000001e-07,
        63001: 2.0000000000000002e-07,
        63500: 5.0100000000000005e-05,
        63999: 0.0001,
        64000: 0.0001,
        78000: 0.0001,
        78001: 9.998333333333334e-05,
        81000: 5.0000000000000016e-05,
        83999: 1.6666666666676107e-08,
        84000: 1.3552527156068805e-20,
    },
    'pl_eg_pu200_bg2_s42_br15k25k': {
        0: 2e-05,
        15000: 0.0001,
        15001: 9.999000000000001e-05,
        20000: 5e-05,
        24999: 1.0000000000008375e-08,
        25000: 0.0,
    },
    'pl_eg_pu200_bg2_s42': {
        1499: 9.994666666666668e-05,
        63000: 0.0001,
        63001: 9.998333333333334e-05,
        66000: 5.0000000000000016e-05,
        68999: 1.6666666666676107e-08,
        69000: 1.3552527156068805e-20,
    },
}


@pytest.mark.parametrize('name', sorted(PINNED_LR))
def test_lr_of_every_listed_update_equals_the_released_training(name):
    optimizer = torch.optim.SGD([torch.nn.Parameter(torch.zeros(1))], lr=1.0)
    scheduler, _ = lightning_fresh.schedule_for(optimizer, plan(name))
    wanted, seen = PINNED_LR[name], {}
    for step in range(max(wanted) + 1):
        if step in wanted:
            seen[step] = optimizer.param_groups[0]['lr']
        optimizer.step()
        scheduler.step()
    assert seen == wanted  # exact: same arithmetic as the released training


def synthetic_norms():
    generator = torch.Generator().manual_seed(7)
    norms = (5 + torch.rand(400, generator=generator)).tolist()
    norms += [5e4 + i for i in range(30)]
    norms += (5 + torch.rand(100, generator=generator)).tolist()
    norms += (400 + 50 * torch.rand(220, generator=generator)).tolist()
    norms += [float('nan'), float('inf')] + (420 + torch.rand(50, generator=generator)).tolist()
    norms += [1e9 * (1 + i % 7) for i in range(260)]
    return norms


def test_spike_guard_decisions_on_a_synthetic_norm_sequence_equal_the_released_training():
    guard = spike_guard.SpikeGuard(
        factor=20.0,
        window=500,
        min_history=100,
        max_consecutive=50,
        adopt_ceiling=100.0,
        rollback_after=200,
        rollback_fraction=0.5,
        rollback_window=200,
    )
    decisions = []
    for norm in synthetic_norms():
        spike = guard.is_spike(norm)
        guard.record(norm, applied=not spike and math.isfinite(norm))
        decisions.append((spike, guard.rollback_due()))
    spikes = [index for index, (spike, _) in enumerate(decisions) if spike]
    # the burst at 400 is skipped, the new scale at 530 is adopted after 50 skips, the 1e9 run is never adopted
    assert spikes == list(range(400, 430)) + list(range(530, 580)) + list(range(802, 1062))
    assert next(index for index, (_, due) in enumerate(decisions) if due) == 899
    assert (guard.adoptions, guard.refused_adoptions, guard.consecutive_skips) == (1, 210, 260)
    assert guard.trouble_length() == 260 and guard.median() == pytest.approx(420.7801055908203)
    restored = spike_guard.SpikeGuard(factor=20.0, window=500, min_history=100, max_consecutive=50, rollback_window=200)
    restored.restore(json.loads(json.dumps(guard.state())))  # what a checkpoint keeps
    assert restored.state() == {**guard.state(), 'adopt_ceiling': 0.0, 'rollback_after': 0}


def test_rollback_targets_ring_and_momentum_reset(tmp_path):
    rollbacks = spike_guard.Rollbacks(
        tmp_path,
        {
            'rollback_after': 200,
            'rollback_every': 500,
            'rollback_margin': 500,
            'rollback_reshuffle': True,
            'rollback_momentum_reset': True,
        },
    )
    (tmp_path / 'checkpoints' / 'ring').mkdir(parents=True)
    for step in (1000, 1500, 2000):
        (tmp_path / 'checkpoints' / 'ring' / f'step-{step:06d}.ckpt').write_bytes(b'')
    (tmp_path / 'checkpoints' / 'step-000500.ckpt').write_bytes(b'')
    assert rollbacks.choose({'streak_start': 2400})[0] == 1500  # newest at least 500 before the trouble
    parent = tmp_path / 'parent.ckpt'
    parent.write_bytes(b'')
    with (tmp_path / 'rollbacks.jsonl').open('w') as stream:
        for step in (1500, 1000, 500):
            stream.write(json.dumps({'target_step': step, 'outcome': 'rollback', 'step': 2600}) + '\n')
    assert rollbacks.choose({'streak_start': 2400}, {'checkpoint': str(parent), 'step': 0}) == (0, parent)
    assert rollbacks.salt() == 3 and rollbacks.replay() == {'index': 3, 'until': 2600, 'from': 500}
    state = {'optimizer_states': [{'state': {0: {'exp_avg': torch.ones(2)}}, 'param_groups': []}]}
    assert (
        rollbacks.reset_momentum(state, 500, True) == 1
        and not state['optimizer_states'][0]['state'][0]['exp_avg'].any()
    )
    assert rollbacks.reset_momentum(state, 500, True) == 0  # once per rollback


def test_pt_weights_and_weighted_mask_loss_equal_the_released_training():
    weights = target_weights.target_weights({'kind': 'pt', 'scale': 2.0, 'cap': 5.0}, [0.5, 3.0, 12.0, 7.5], 4, 6)
    assert weights.tolist() == [
        [0.35555556416511536, 0.5333333611488342, 1.7777777910232544, 1.3333333730697632, 0.0, 0.0]
    ]
    torch.manual_seed(3)
    logits = (torch.randn(1, 6, 9) * 3).requires_grad_(True)
    truth = torch.rand(1, 6, 9) > 0.6
    object_valid = torch.tensor([[True, True, True, True, False, False]])
    hit_valid = torch.tensor([[True] * 8 + [False]])
    losses = target_weights.weighted_mask_losses(logits, truth, object_valid, hit_valid, weights, 5.0, 2)
    (losses['mask_dice'] + losses['mask_focal']).backward()
    assert float(losses['mask_dice']) == pytest.approx(0.5013154149055481, abs=1e-7)
    assert float(losses['mask_focal']) == pytest.approx(4.40507698059082, abs=1e-6)
    assert logits.grad.flatten()[:5].tolist() == pytest.approx(
        [
            -0.007535266224294901,
            -0.002889422932639718,
            0.0005147760384716094,
            0.022930901497602463,
            -0.0013897480675950646,
        ],
        abs=1e-8,
    )
    # unit weights give the audited (unweighted) means
    from ml_tracking.experiments.colliderml.audited_losses import chunked_mask_losses

    unit = target_weights.weighted_mask_losses(logits, truth, object_valid, hit_valid, object_valid.float(), 5.0, 2)
    audited = chunked_mask_losses(logits, truth, object_valid, hit_valid, 5.0, 2)
    assert float(unit['mask_focal']) == pytest.approx(float(audited['mask_focal']), rel=1e-6)


def test_pt_sidecar_lookup_by_particle_id(tmp_path):
    from ml_tracking.experiments.colliderml.pilot.data.pt_sidecars import event_pt, lookup_pt

    side = {'event_id': 7, 'particle_id': torch.tensor([3, 5, 9, 11]), 'pt': torch.tensor([1.0, 2.0, 3.0, 4.0])}
    torch.save(side, tmp_path / 'event7.pt')
    targets = {
        'event_id': torch.tensor([7]),
        'particle_id': torch.tensor([[9, 3, 0]]),
        'particle_valid': torch.tensor([[True, True, False]]),
    }
    assert event_pt(tmp_path, targets).tolist() == [3.0, 1.0]
    with pytest.raises(ValueError, match='lacks cached targets'):
        lookup_pt(side, torch.tensor([4]))


def test_every_restart_resolves_to_a_parent_run_and_update():
    table = json.loads((CONFIGS / 'restart_parents.json').read_text())['parents']
    with_restart = {
        p.stem: json.loads(p.read_text()) for p in RELEASED if json.loads(p.read_text()).get('restart_from')
    }
    # The table lists the plans that started from another run. hsc_fg_pu200_bg2_s42 started from random weights
    # (configs/maskformer/stage1) and its record names its own checkpoint, which the user trains: no table entry.
    own = 'hsc_fg_pu200_bg2_s42'
    assert sorted(table) == sorted(set(with_restart) - {own}) and len(table) == 19
    for name, released in with_restart.items():
        parent = restart.expected_parent(released)
        record = released['restart_from']
        if name == own:
            assert (parent['run'], parent['step'], parent['asset']) == (own, record['step'], None)
            first = json.loads((CONFIGS / 'maskformer' / 'stage1' / f'{own}.json').read_text())
            assert restart.expected_parent(first) is None and restart.differing_keys(first, released) == []
            assert restart.same_lr_until(lightning_fresh.schedule_for, first, released, record['step'])
        elif record['run'] != name:  # started from another run's checkpoint: the record itself
            assert (parent['run'], parent['step'], parent['checkpoint_sha256']) == (
                record['run'],
                record['step'],
                record['checkpoint_sha256'],
            )
        else:  # continued from its own checkpoint: the run started earlier, from another run
            assert parent['continued_at']['step'] == record['step'] and parent['run'] != name
            assert parent['step'] < record['step']
        if released.get('restart_warmup'):
            assert released['restart_warmup']['start'] == parent['step']
    assert restart.expected_parent({'name': 'other', 'restart_from': {'run': 'a', 'step': 5}})['run'] == 'a'
    assert restart.expected_parent({'name': 'other'}) is None


def test_restart_keeps_the_recipe_except_what_the_notes_free():
    parent = plan('pl_va_pu200_bg2_s42_w2048')
    child = plan('pl_va_pu200_w4096_ft_published')  # window 2048 -> 4096, contiguous masks
    assert restart.differing_keys(parent, child) == []
    assert restart.differing_keys(parent, {**child, 'restart_window_change': None}) == ['encoder_mask']
    assert restart.differing_keys(parent, {**child, 'lr_scale': 3.0}) == ['lr_scale']
    assert restart.same_lr_until(lightning_fresh.schedule_for, parent, child, 63000)
    assert not restart.same_lr_until(lightning_fresh.schedule_for, parent, {**child, 'lr_scale': 3.0}, 10)
    # the 69000-update parent decays from 63000; its 84000-update continuations agree up to 63000, not after
    assert not restart.same_lr_until(lightning_fresh.schedule_for, parent, child, 63001)
    flex = plan('pl_fg_pu200_bg2_s42')
    clusters = plan('pl_fg_pu200_ft_clusterfeat')
    assert restart.differing_keys(flex, clusters) == []  # hit_features freed by restart_input_change
    with pytest.raises(ValueError, match='restart_input_change'):
        restart.differing_keys(clusters, clusters)


def stage1(name):
    return json.loads((CONFIGS / 'maskformer' / 'stage1' / f'{name}.json').read_text())


def saved_checkpoint(path, config, step):
    """A file with what parent_record reads from a Lightning checkpoint of mltr-train: the saved plan and update."""
    torch.save({'pilot': {'config': config, 'step': step}}, path)
    return path


@pytest.mark.parametrize(
    'name, switch',
    [
        ('pl_fg_pu200_ext84k', 71000),
        ('pl_va_pu200_w4096_ft_published', 65500),
        ('pl_va_pu200_w4096_ft_edgefilter_rw', 65500),
    ],
)
def test_a_continued_run_accepts_its_own_stage1_checkpoint_of_the_switch_update(tmp_path, name, switch):
    """Two-stage route of the runs continued from their own checkpoint: the stage-1 plan runs from the earlier parent
    to the switch update, and the released plan continues from that checkpoint. The released parent stays accepted."""
    final, first = plan(name), stage1(name)
    accepted = restart.accepted_parents(final)
    earlier = restart.expected_parent(first)
    assert [(a['run'], a['step']) for a in accepted] == [(earlier['run'], earlier['step']), (name, switch)]
    assert [(a['run'], a['step']) for a in restart.accepted_parents(first)] == [(earlier['run'], earlier['step'])]
    own = saved_checkpoint(tmp_path / 'own.ckpt', first, switch)
    record = restart.parent_record(own, accepted, final, lightning_fresh.schedule_for)
    assert (record['run'], record['step'], record['released_checkpoint']) == (name, switch, False)
    assert record['released_checkpoint_sha256'] == final['restart_from']['checkpoint_sha256']
    refusals = {
        'the plan starts from': saved_checkpoint(tmp_path / 'early.ckpt', first, switch - 500),
        'its run started from': saved_checkpoint(
            tmp_path / 'other.ckpt', {**first, 'restart_from': {**first['restart_from'], 'step': 15000}}, switch
        ),
        'trained with other': saved_checkpoint(tmp_path / 'scale.ckpt', {**first, 'lr_scale': 3.0}, switch),
    }
    for message, path in refusals.items():
        with pytest.raises(ValueError, match=message):
            restart.parent_record(path, accepted, final, lightning_fresh.schedule_for)
    with pytest.raises(ValueError, match='the plan starts from'):  # the stage-1 plan itself starts from the parent
        restart.parent_record(own, restart.accepted_parents(first), first, lightning_fresh.schedule_for)


def test_a_continued_run_still_accepts_the_earlier_parent(tmp_path):
    final = plan('pl_fg_pu200_ext84k')
    parent = saved_checkpoint(tmp_path / 'parent.ckpt', plan('pl_fg_pu200_bg2_s42'), 63000)
    record = restart.parent_record(parent, restart.accepted_parents(final), final, lightning_fresh.schedule_for)
    assert (record['run'], record['step']) == ('pl_fg_pu200_bg2_s42', 63000)


class Net(torch.nn.Module):
    def __init__(self, adapter=False):
        super().__init__()
        self.encoder = torch.nn.Linear(2, 2)
        self.input_nets = torch.nn.ModuleList([torch.nn.Module()])
        if adapter:
            self.input_nets[0].cluster_adapter = torch.nn.Linear(2, 2)


class Holder(torch.nn.Module):
    def __init__(self, net):
        super().__init__()
        self.model = net


def test_new_cluster_adapter_parameters_join_a_parent_checkpoint_without_momentum():
    old = Holder(Net())
    optimizer = torch.optim.SGD(old.model.parameters(), lr=1, momentum=0.9)
    old.model.encoder.weight.sum().backward()
    optimizer.step()
    checkpoint = {
        'state_dict': old.state_dict(),
        'optimizer_states': [optimizer.state_dict()],
        'pilot': {'step': 63000},
    }
    new = Holder(Net(adapter=True))
    groups = [{'params': list(new.model.parameters())}]
    config = {'restart_input_change': 'note', 'restart_from': {'step': 63000}}
    added = restart.add_new_parameters(checkpoint, new, config, groups)
    assert added == ['model.input_nets.0.cluster_adapter.weight', 'model.input_nets.0.cluster_adapter.bias']
    new.load_state_dict(checkpoint['state_dict'], strict=True)
    state = checkpoint['optimizer_states'][0]
    assert state['param_groups'][0]['params'] == [0, 1, 2, 3] and set(state['state']) == {0}
    with pytest.raises(ValueError, match='only the cluster adapter'):
        restart.add_new_parameters({**checkpoint, 'state_dict': {}}, new, config, groups)


def test_hit_feature_adapter_starts_at_zero_and_keeps_the_global_rng():
    from ml_tracking.experiments.colliderml.pilot.train.hit_features import SETS, ClusterAdapter

    torch.manual_seed(1)
    before = torch.get_rng_state()
    adapter = ClusterAdapter(SETS['D1nocharge'], 256, 64, 42)
    assert torch.equal(before, torch.get_rng_state())
    inputs = {f'sihit_{name}': torch.randn(1, 5) for name in SETS['D1nocharge']}
    assert adapter(inputs, 'sihit').abs().max() == 0 and adapter.mlp[0].weight.shape == (64, 15)


def test_restart_warmup_ramps_the_lr_from_the_restart_update():
    optimizer = torch.optim.SGD([torch.nn.Parameter(torch.zeros(1))], lr=1.0)
    config = {
        'steps': 100,
        'lr_scale': 2.0,
        'schedule_wsd': {'warmup_steps': 10, 'decay_start': 90, 'end_factor': 0},
        'restart_warmup': {'start': 50, 'steps': 4},
    }
    scheduler, info = lightning_fresh.schedule_for(optimizer, config)
    assert info['restart_warmup'] == {'start': 50, 'steps': 4}
    lrs = []
    for _ in range(56):
        lrs.append(optimizer.param_groups[0]['lr'])
        optimizer.step()
        scheduler.step()
    assert lrs[49] == pytest.approx(1e-4) and lrs[50:55] == pytest.approx([2.5e-5, 5e-5, 7.5e-5, 1e-4, 1e-4])


class Events(torch.utils.data.Dataset):
    def __len__(self):
        return 20

    def __getitem__(self, item):
        return {'x': torch.tensor([float(item + 1)])}, {'event_id': torch.tensor([item])}


class Toy(torch.nn.Module):
    """One weight; the loss of update i is (w x)^2, non-finite at the events in `bad`."""

    def __init__(self, bad=()):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.tensor([0.5]))
        self.tasks, self.bad = [], set(bad)

    def forward(self, inputs):
        return {'final': {'value': self.weight * inputs['x'], 'event': int(inputs['x'][0]) - 1}}

    def loss(self, outputs, targets):
        loss = (outputs['final']['value'] ** 2).sum()
        if outputs['final']['event'] in self.bad:
            loss = loss * float('nan')
        return {'final': {'toy': {'loss': loss}}}, targets


class CpuTracker(lightning_fresh.PilotTracker):
    def transfer_batch_to_device(self, batch, device, dataloader_idx):
        return batch


def test_a_non_finite_update_is_skipped_and_recorded(tmp_path):
    import time

    from ml_tracking.experiments.colliderml.pilot.train.schedule import event_index

    bad = event_index(3, 20, 42)  # the event of update 4
    tracker = CpuTracker(
        Toy(bad=[bad]), {'name': 'toy', 'steps': 6, 'plan_sha256': 'p', 'training_code_sha256': {}}, out=tmp_path
    )
    records = lightning_fresh.PilotRecords(tmp_path, keep_every=0, max_wall_seconds=1e9, started=time.monotonic())
    weights = []

    class Watch(L.Callback):
        def on_train_batch_end(self, trainer, module, outputs, batch, batch_idx):
            weights.append(module.model.weight.item())

    holder = []
    loader = torch.utils.data.DataLoader(
        Events(),
        batch_size=None,
        collate_fn=lightning_fresh.identity,
        sampler=lightning_fresh.EventOrder(6, 20, 42, 1, 0, lambda: holder[0].global_step),
    )
    trainer = L.Trainer(
        accelerator='cpu',
        devices=1,
        max_steps=6,
        max_epochs=-1,
        logger=False,
        callbacks=[records, Watch()],
        enable_checkpointing=False,
        enable_progress_bar=False,
        enable_model_summary=False,
        num_sanity_val_steps=0,
        limit_val_batches=0,
        default_root_dir=tmp_path,
    )
    holder.append(trainer)
    trainer.fit(tracker, loader)
    assert weights[3] == weights[2] and weights[4] != weights[3]  # update 4 left the weight unchanged
    rows = [json.loads(line) for line in (tmp_path / 'updates.jsonl').read_text().splitlines()]
    assert [row['skipped_updates'] for row in rows] == [0, 0, 0, 1, 1, 1]
    assert rows[3]['loss'] is None and rows[5]['applied_updates'] == 5
    skip = json.loads((tmp_path / 'metrics.jsonl').read_text().splitlines()[0])
    assert skip['skipped_update'] and skip['reasons'] == ['loss', 'gradient_norm']
