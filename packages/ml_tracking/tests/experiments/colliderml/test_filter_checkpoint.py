"""Filter inference must restore its trained receptive field as well as weights."""

import torch
from ml_tracking.experiments.colliderml.paper_model import build_filter, filter_from_checkpoint


def test_filter_checkpoint_preserves_window_and_state():
    model = build_filter(window_size=4096)
    checkpoint = {"model": model.state_dict(), "config": {"window_size": 4096}}
    restored = filter_from_checkpoint(checkpoint)
    assert restored.encoder.window_size == 4096
    assert restored.state_dict().keys() == model.state_dict().keys()
    for key, value in model.state_dict().items():
        torch.testing.assert_close(restored.state_dict()[key], value, rtol=0, atol=0)


def test_legacy_filter_checkpoint_uses_original_window():
    model = build_filter()
    restored = filter_from_checkpoint({"model": model.state_dict(), "config": {}})
    assert restored.encoder.window_size == 1024
