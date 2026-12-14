import json

import lightning as L
import pytest
import torch
from lion_pytorch import Lion
from ml_tracking.experiments.colliderml.pilot.train.lightning_fresh import EventOrder, PilotTracker, identity
from ml_tracking.experiments.colliderml.pilot.train.schedule import event_index, paper_scheduler
from torch.utils.data import DataLoader, Dataset


class Events(Dataset):
    def __len__(self):
        return 20

    def __getitem__(self, item):
        return {'x': torch.tensor([float(item + 1)])}, {'event_id': torch.tensor([item])}


class Toy(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.tensor([0.5]))
        self.tasks = []
        self.seen = []

    def forward(self, inputs):
        self.seen.append(int(inputs['x'][0]) - 1)
        return {'final': {'value': self.weight * inputs['x']}}

    def loss(self, outputs, targets):
        return {'final': {'toy': {'loss': (outputs['final']['value'] ** 2).sum()}}}, targets

    def predict(self, outputs):
        return {'final': {}}  # no silicon-hit head: validation logs losses only


class CpuTracker(PilotTracker):
    def transfer_batch_to_device(self, batch, device, dataloader_idx):
        return batch


def config(**extra):
    return {'name': 'toy', 'steps': 12, 'plan_sha256': 'plan', 'training_code_sha256': {'a': '1'}, **extra}


def fit(model, steps, start, ckpt_path=None, root=None):
    holder = []
    loader = DataLoader(Events(), batch_size=None, collate_fn=identity,
                        sampler=EventOrder(12, 20, 42, 1, 0, lambda: holder[0].global_step))
    trainer = L.Trainer(accelerator='cpu', devices=1, max_steps=steps, max_epochs=-1, logger=False,
                        enable_checkpointing=False, enable_progress_bar=False, enable_model_summary=False,
                        num_sanity_val_steps=0, limit_val_batches=0, default_root_dir=root)
    holder.append(trainer)
    trainer.fit(model, loader, ckpt_path=ckpt_path)
    return trainer


def test_event_order_is_the_fresh_order_and_resumes_at_the_restored_step():
    world = 4
    for rank in range(world):
        order = EventOrder(30, 25, 42, world, rank, lambda: 7)
        assert len(order) == 30
        assert list(order) == [event_index(step * world + rank, 25, 42) for step in range(7, 30)]


def test_optimiser_schedule_clipping_and_resume_match_the_fresh_recipe(tmp_path):
    torch.manual_seed(0)
    tracker = CpuTracker(Toy(), config())
    trainer = fit(tracker, 12, 0, root=tmp_path)
    assert tracker.model.seen == [event_index(step, 20, 42) for step in range(12)]
    optimizer, scheduler = trainer.optimizers[0], trainer.lr_scheduler_configs[0].scheduler
    assert isinstance(optimizer, Lion) and optimizer.defaults['weight_decay'] == 1e-5
    reference = torch.optim.SGD([torch.nn.Parameter(torch.zeros(1))], lr=1e-5)
    reference_scheduler, _ = paper_scheduler(reference, 12, 'tracking')
    for _ in range(12):
        reference.step()
        reference_scheduler.step()
    assert scheduler.get_last_lr() == pytest.approx(reference_scheduler.get_last_lr())
    assert tracker.gradient_norm is not None  # configure_gradient_clipping ran (clip at 0.1)

    # Pause after 5 updates, checkpoint, resume: the remaining updates see the remaining events.
    torch.manual_seed(0)
    first = CpuTracker(Toy(), config())
    paused = fit(first, 5, 0, root=tmp_path)
    paused.save_checkpoint(tmp_path / 'last.ckpt')
    second = CpuTracker(Toy(), config())
    fit(second, 12, 5, ckpt_path=tmp_path / 'last.ckpt', root=tmp_path)
    assert first.model.seen + second.model.seen == tracker.model.seen
    assert second.model.weight.item() == pytest.approx(tracker.model.weight.item())
    assert torch.load(tmp_path / 'last.ckpt', weights_only=False)['pilot']['step'] == 5


def test_resume_refuses_a_changed_plan_or_training_code(tmp_path):
    tracker = CpuTracker(Toy(), config())
    trainer = fit(tracker, 2, 0, root=tmp_path)
    trainer.save_checkpoint(tmp_path / 'last.ckpt')
    for changed in (config(plan_sha256='other'), config(training_code_sha256={'a': '2'})):
        with pytest.raises(ValueError, match='Resume cannot|Training implementation'):
            fit(CpuTracker(Toy(), changed), 4, 2, ckpt_path=tmp_path / 'last.ckpt', root=tmp_path)


def test_wsd_branch_continues_the_stable_run_on_the_decay_schedule(tmp_path):
    stable_config = config(steps=20, schedule_wsd={'warmup_fraction': 0.1, 'decay_fraction': 0})
    torch.manual_seed(0)
    stable = CpuTracker(Toy(), stable_config)
    holder = []
    loader = DataLoader(Events(), batch_size=None, collate_fn=identity,
                        sampler=EventOrder(20, 20, 42, 1, 0, lambda: holder[0].global_step))
    trainer = L.Trainer(accelerator='cpu', devices=1, max_steps=6, max_epochs=-1, logger=False,
                        enable_checkpointing=False, enable_progress_bar=False, enable_model_summary=False,
                        num_sanity_val_steps=0, limit_val_batches=0, default_root_dir=tmp_path)
    holder.append(trainer)
    trainer.fit(stable, loader)
    trainer.save_checkpoint(tmp_path / 'step-6.ckpt')
    weight = stable.model.weight.item()
    momentum = trainer.optimizers[0].state[stable.model.weight]['exp_avg'].clone()

    branch_config = config(steps=10, schedule_wsd={'warmup_fraction': 0.1, 'decay_fraction': 0},
                           branch_source={'checkpoint': str(tmp_path / 'step-6.ckpt'), 'step': 6, 'warmup_steps': 2})
    branch = CpuTracker(Toy(), branch_config)
    assert branch.offset == 6
    seen_weights, lrs, logged, momenta = [], [], [], []

    class Watch(L.Callback):
        def on_train_batch_start(self, trainer, module, batch, batch_idx):
            seen_weights.append(module.model.weight.item())
            lrs.append(trainer.optimizers[0].param_groups[0]['lr'])
            state = trainer.optimizers[0].state[module.model.weight]
            momenta.append(state['exp_avg'].clone() if 'exp_avg' in state else None)

        def on_train_batch_end(self, trainer, module, outputs, batch, batch_idx):
            logged.append(module.last_lr)

    holder = []
    loader = DataLoader(Events(), batch_size=None, collate_fn=identity,
                        sampler=EventOrder(10, 20, 42, 1, 0, lambda: holder[0].global_step + 6))
    trainer = L.Trainer(accelerator='cpu', devices=1, max_steps=4, max_epochs=-1, logger=False, callbacks=[Watch()],
                        enable_checkpointing=False, enable_progress_bar=False, enable_model_summary=False,
                        num_sanity_val_steps=0, limit_val_batches=0, default_root_dir=tmp_path)
    holder.append(trainer)
    trainer.fit(branch, loader)
    assert seen_weights[0] == pytest.approx(weight)  # starts from the stable weights
    assert branch.model.seen == [event_index(step, 20, 42) for step in range(6, 10)]
    reference = torch.optim.SGD([torch.nn.Parameter(torch.zeros(1))], lr=1)
    from ml_tracking.experiments.colliderml.pilot.train.schedule import wsd_scheduler
    reference_scheduler, _ = wsd_scheduler(reference, 10, 'tracking', warmup_steps=2, decay_start=6)
    expected = []
    for step in range(10):
        if step >= 6:
            expected.append(reference.param_groups[0]['lr'])
        reference.step()
        reference_scheduler.step()
    assert lrs == pytest.approx(expected)  # max, then linear decay to end over updates 6..10
    assert logged == pytest.approx(expected)  # the recorded LR is the stepped optimizer's
    assert momenta[0] is not None and torch.equal(momenta[0], momentum)  # Lion state continues from the stable run
    assert branch.step == 10


def test_hyperparameters_hold_the_plan_not_the_network():
    tracker = CpuTracker(Toy(), config())
    assert set(tracker.hparams) == {'config', 'tracking_validation'}
    json.dumps(dict(tracker.hparams))


def records_trainer(tracker, records, steps, root, validation=None, validate_every=None):
    holder = []
    loader = DataLoader(Events(), batch_size=None, collate_fn=identity,
                        sampler=EventOrder(steps, 20, 42, 1, 0, lambda: holder[0].global_step))
    trainer = L.Trainer(accelerator='cpu', devices=1, max_steps=steps, max_epochs=-1, logger=False, callbacks=[records],
                        enable_checkpointing=False, enable_progress_bar=False, enable_model_summary=False,
                        num_sanity_val_steps=0, default_root_dir=root, check_val_every_n_epoch=None,
                        val_check_interval=validate_every or steps, limit_val_batches=None if validation else 0)
    holder.append(trainer)
    trainer.fit(tracker, loader, validation)
    return trainer


def test_records_write_metrics_checkpoints_and_pause(tmp_path):
    import time

    from ml_tracking.experiments.colliderml.pilot.train.lightning_fresh import PilotRecords
    tracker = CpuTracker(Toy(), config(steps=150))
    records = PilotRecords(tmp_path, keep_every=100, max_wall_seconds=1e9, started=time.monotonic(), validate_every=50)
    records_trainer(tracker, records, 150, tmp_path)
    rows = [json.loads(line) for line in (tmp_path / 'metrics.jsonl').read_text().splitlines()]
    assert [row['step'] for row in rows] == [50, 100, 150]
    assert set(rows[0]) == {'step', 'loss', 'gradient_norm_before_clip', 'lr', 'event_id', 'step_seconds',
                            'elapsed_seconds_this_allocation'}
    assert rows[0]['event_id'] == event_index(49, 20, 42)
    assert sorted(p.name for p in (tmp_path / 'checkpoints').iterdir()) == ['last.ckpt', 'step-000100.ckpt']
    assert torch.load(tmp_path / 'checkpoints' / 'last.ckpt', weights_only=False)['pilot']['step'] == 150
    assert not records.paused and tracker.last_terms == {'toy_loss': pytest.approx(tracker.last_terms['toy_loss'])}

    paused_dir = tmp_path / 'paused'
    paused_dir.mkdir()
    paused = PilotRecords(paused_dir, keep_every=0, max_wall_seconds=-1, started=time.monotonic())
    trainer = records_trainer(CpuTracker(Toy(), config(steps=150)), paused, 150, paused_dir)
    assert paused.paused and trainer.global_step == 1
    assert torch.load(paused_dir / 'checkpoints' / 'last.ckpt', weights_only=False)['pilot']['step'] == 1


def test_validation_rounds_append_validation_jsonl(tmp_path):
    import time

    from ml_tracking.experiments.colliderml.pilot.train.lightning_fresh import PilotRecords
    tracker = CpuTracker(Toy(), config(steps=60), out=tmp_path)
    records = PilotRecords(tmp_path, keep_every=0, max_wall_seconds=1e9, started=time.monotonic(), validate_every=30)
    validation = DataLoader([Events()[i] for i in range(2)], batch_size=None, collate_fn=identity)
    records_trainer(tracker, records, 60, tmp_path, validation, validate_every=30)
    rows = [json.loads(line) for line in (tmp_path / 'validation.jsonl').read_text().splitlines()]
    assert [row['step'] for row in rows] == [30, 60]
    assert all('val/loss' in row and not any(key.startswith('pilot/') for key in row) for row in rows)


def test_checkpoint_contents_read_both_formats_and_discovery_finds_both(tmp_path):
    from ml_tracking.experiments.colliderml.checkpoint_format import contents
    from ml_tracking.experiments.colliderml.pilot.infer.checkpoint import checkpoint_of
    from ml_tracking.experiments.colliderml.pilot.score.mask_ladder import discover_arms
    weights = {'layer.weight': torch.ones(2)}
    fresh = {'config': {'name': 'a'}, 'step': 30, 'model': weights}
    lightning = {'pilot': {'config': {'name': 'b'}, 'step': 40, 'rng': None},
                 'state_dict': {f'model.{k}': v for k, v in weights.items()}}
    assert contents(fresh) == ({'name': 'a'}, 30, weights)
    config_b, step_b, weights_b = contents(lightning)
    assert (config_b, step_b, list(weights_b)) == ({'name': 'b'}, 40, ['layer.weight'])
    (tmp_path / 'a').mkdir()
    torch.save(fresh, tmp_path / 'a' / 'checkpoint.pt')
    (tmp_path / 'b' / 'checkpoints').mkdir(parents=True)
    torch.save(lightning, tmp_path / 'b' / 'checkpoints' / 'last.ckpt')
    (tmp_path / 'plans').mkdir()
    assert checkpoint_of(tmp_path / 'b') == tmp_path / 'b' / 'checkpoints' / 'last.ckpt'
    assert checkpoint_of(tmp_path / 'plans') is None
    assert discover_arms([tmp_path]) == [tmp_path / 'a', tmp_path / 'b']
    assert discover_arms([tmp_path / 'b']) == [tmp_path / 'b']



def test_build_tracker_defaults_reproduce_build_fresh_and_depths_are_plan_keys():
    from ml_tracking.experiments.colliderml.pilot.train.fresh import build_fresh
    from ml_tracking.experiments.colliderml.pilot.train.lightning_fresh import build_tracker
    base = {'seed': 42, 'mode': 'vanilla', 'cache_config': {'queries': 16}, 'repair': {}, 'encoder_mask': None}
    reference = build_fresh(base).state_dict()
    tracker = build_tracker({**base, 'dim': 256, 'encoder_layers': 12, 'decoder_layers': 8}).state_dict()
    assert reference.keys() == tracker.keys()
    assert all(torch.equal(reference[key], tracker[key]) for key in reference)
    shallow = build_tracker({**base, 'dim': 256, 'encoder_layers': 6, 'decoder_layers': 4})
    assert len(shallow.encoder.layers) == 6 and len(shallow.decoder.decoder_layers) == 4


def test_plan_keys_that_the_trainer_does_not_apply_are_named():
    from ml_tracking.experiments.colliderml.pilot.train.lightning_fresh import check_plan, unsupported_plan_keys
    plan = {'name': 'p', 'cache': 'index.json', 'events': 1, 'steps': 10, 'seed': 42, 'mode': 'vanilla', 'repair': {},
            'schedule_wsd': {'warmup_fraction': 0.1, 'decay_fraction': 0.2}, 'lr_scale': 2.0}
    assert unsupported_plan_keys(plan) == []
    check_plan(plan)
    # a run's saved config.json is a valid plan: the trainer rewrites these keys, and notes change nothing
    saved = {**plan, 'dim': 256, 'backend': 'flash', 'plan_sha256': 'x', 'schedule_config': {}, 'filter_dir': 'd',
             'restart_data_change': 'note'}
    assert unsupported_plan_keys(saved) == []
    assert unsupported_plan_keys({**plan, 'optimizer': {'weight_decay': 1.0, 'decay': 'blocks'}}) == ['optimizer']
    assert unsupported_plan_keys({**plan, 'typo_steps': 5}) == ['typo_steps']
    assert unsupported_plan_keys({**plan, 'dim': 128}) == ['dim=128 (this trainer uses 256)']
    absolute = {**plan, 'schedule_wsd': {'warmup_steps': 1500, 'decay_start': 78000, 'end_factor': 0.0}}
    assert unsupported_plan_keys(absolute) == ['schedule_wsd.decay_start', 'schedule_wsd.end_factor',
                                               'schedule_wsd.warmup_steps']
    with pytest.raises(ValueError, match='does not apply these plan keys: spike_guard, switches'):
        check_plan({**plan, 'switches': {'target_weights': {'kind': 'pt'}}, 'spike_guard': {'factor': 20.0}})


def test_released_run_plans_are_refused_before_anything_is_built(tmp_path, monkeypatch):
    """The released PU200 and PU0 run configs were trained with private code; mltr-train must not train them with
    another optimizer, schedule and loss weighting without saying so."""
    import sys
    from pathlib import Path

    from ml_tracking.experiments.colliderml.pilot.train import lightning_fresh
    configs = Path(__file__).resolve().parents[6] / 'configs'
    released = sorted(configs.glob('maskformer/*.json')) + sorted(configs.glob('pu0_ablation/*.json'))
    assert len(released) > 200
    for path in released:
        unsupported = lightning_fresh.unsupported_plan_keys(json.loads(path.read_text()))
        assert {'optimizer', 'spike_guard', 'schedule_wsd.decay_start'} <= set(unsupported), path.name
    plan = configs / 'maskformer/pl_eg_pu200_ext84k.json'
    assert {'switches', 'pt_sidecars', 'restart_from'} <= set(lightning_fresh.unsupported_plan_keys(
        json.loads(plan.read_text())))
    monkeypatch.setattr(sys, 'argv', ['mltr-train', '--config', str(plan), '--out', str(tmp_path / 'run')])
    with pytest.raises(ValueError, match='does not apply these plan keys'):
        lightning_fresh.main()
    assert not (tmp_path / 'run').exists()
