"""Check scheduler continuation and matched data order across restarts."""

import pytest
import torch
from lion_pytorch import Lion
from ml_tracking.experiments.colliderml.pilot.train.schedule import event_index, paper_scheduler


def test_paper_schedule_resume():
    model = torch.nn.Linear(2, 1)
    opt = Lion(model.parameters(), lr=1e-5)
    schedule, config = paper_scheduler(opt, 100, "filtering")
    assert opt.param_groups[0]["lr"] == pytest.approx(float(config["initial"]))
    for _ in range(37):
        opt.step()
        schedule.step()
    saved_opt, saved_schedule = opt.state_dict(), schedule.state_dict()
    other = Lion(model.parameters(), lr=1e-5)
    resumed, _ = paper_scheduler(other, 100, "filtering")
    other.load_state_dict(saved_opt)
    resumed.load_state_dict(saved_schedule)
    for _ in range(37, 100):
        assert opt.param_groups[0]["lr"] == other.param_groups[0]["lr"]
        assert opt.param_groups[0]["betas"] == other.param_groups[0]["betas"]
        opt.step()
        other.step()
        schedule.step()
        resumed.step()


def test_epoch_order_contains_each_event_once():
    order = [event_index(step, 8, 42) for step in range(24)]
    for epoch in range(3):
        assert sorted(order[epoch * 8 : (epoch + 1) * 8]) == list(range(8))
    assert order[:8] != order[8:16]
    assert order[11:] == [event_index(step, 8, 42) for step in range(11, 24)]
