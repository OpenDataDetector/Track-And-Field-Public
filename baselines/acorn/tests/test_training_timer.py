"""The measured interval includes the gap between batches after warmup."""
import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest


def test_timer_includes_wait_for_first_measured_batch(monkeypatch):
    pytest.importorskip('acorn.stages.edge_classifier.models.interaction_gnn')
    path = Path(__file__).resolve().parents[1] / 'scripts/time_training.py'
    spec = importlib.util.spec_from_file_location('time_training', path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    now = [0.0]
    monkeypatch.setattr(mod.time, 'perf_counter', lambda: now[0])
    monkeypatch.setattr(mod.torch.cuda, 'synchronize', lambda: None)
    monkeypatch.setattr(mod.torch.cuda, 'reset_peak_memory_stats', lambda: None)
    monkeypatch.setattr(mod.torch.cuda, 'max_memory_allocated', lambda: 4096)
    timer = mod.TrainingTimer({'optimizer_states': [{}], 'lr_schedulers': [{}]})
    model = mod.torch.nn.Identity()
    for step in range(1, 321):
        now[0] += 2 if step <= 20 else 1
        if step == 21:
            now[0] += 5  # delayed delivery of the first measured batch
        timer.on_train_batch_end(SimpleNamespace(global_step=step), model, None, None, step - 1)
    assert timer.seconds == 305
    assert timer.peak == 4096
