"""Warmup-stable-decay schedule and decay branches."""

import pytest
import torch
from ml_tracking.experiments.colliderml.pilot.train.schedule import wsd_scheduler


def curve(total, **kwargs):
    optimizer = torch.optim.SGD([torch.nn.Parameter(torch.zeros(1))], lr=1.0)
    scheduler, config = wsd_scheduler(optimizer, total, 'tracking', **kwargs)
    values = []
    for _ in range(total):
        values.append(optimizer.param_groups[0]['lr'])
        optimizer.step()
        scheduler.step()
    values.append(optimizer.param_groups[0]['lr'])
    return values, config


def test_warmup_stable_decay_shape():
    values, config = curve(1000, warmup_fraction=0.02, decay_fraction=0.2)
    assert values[0] == pytest.approx(config['initial'])
    assert values[20] == pytest.approx(config['max']) and values[500] == pytest.approx(config['max'])
    assert values[800] == pytest.approx(config['max'])
    assert values[1000] == pytest.approx(config['end'])
    assert all(a >= b for a, b in zip(values[800:], values[801:], strict=False))


def test_stable_run_and_branch():
    stable, config = curve(1000, warmup_fraction=0.02, decay_fraction=0.0)
    assert stable[-1] == pytest.approx(config['max'])
    branch, _ = curve(1300, warmup_steps=config['warmup_steps'], decay_start=600)
    assert branch[:600] == pytest.approx(stable[:600])  # identical up to the branch point
    assert branch[600] == pytest.approx(config['max']) and branch[1300] == pytest.approx(config['end'])


def test_lr_scale_scales_whole_curve():
    base, config = curve(100, warmup_fraction=0.1, decay_fraction=0.5)
    scaled, config2 = curve(100, warmup_fraction=0.1, decay_fraction=0.5, scale=2.0)
    assert scaled == pytest.approx([2 * v for v in base])
    assert config2['max'] == pytest.approx(2 * config['max'])
