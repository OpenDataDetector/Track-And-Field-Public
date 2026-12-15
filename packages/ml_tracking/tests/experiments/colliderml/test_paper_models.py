"""ml_tracking.models builds every paper tracker from its released run plan, and a small copy of each runs on CPU."""

import json

import pytest
import torch
from ml_tracking.models import PAPER_PLANS, RELEASED_PLANS, build_tracker, read_plan
from test_paper_optimizations import fixture  # same directory (pytest prepend import mode)


def small(plan):
    """The plan with the depth and number of queries of a toy model. The width is kept: the rotary encoding of RopeMF
    fixes the head width, and the attention pattern is that of the plan."""
    plan = json.loads(json.dumps(plan))
    plan.update(encoder_layers=2, decoder_layers=2)
    plan["cache_config"]["queries"] = 4
    return plan


def test_paper_plans_are_released_plans():
    for name in PAPER_PLANS.values():
        assert (RELEASED_PLANS / f"{name}.json").is_file(), name
        assert read_plan(name) == read_plan(str(RELEASED_PLANS / f"{name}.json"))


@pytest.mark.parametrize("model", list(PAPER_PLANS))
def test_small_paper_tracker_runs_on_cpu(model):
    torch.manual_seed(0)
    tracker = build_tracker(small(read_plan(PAPER_PLANS[model])), backend="torch").eval()
    inputs, _ = fixture()
    with torch.no_grad():
        outputs = tracker(inputs)
    tensors = flatten(outputs)
    assert tensors and all(torch.isfinite(t).all() for t in tensors)


def flatten(value):
    if isinstance(value, torch.Tensor):
        return [value] if value.is_floating_point() else []
    if isinstance(value, dict):
        return [t for item in value.values() for t in flatten(item)]
    return []
