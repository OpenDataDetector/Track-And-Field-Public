import json

import pytest
from ml_tracking.experiments.colliderml.pilot.train.node import resume_decision, visible_devices


def test_four_gpu_workers_require_distinct_allocated_devices():
    assert visible_devices('0,1,2,3') == ['0', '1', '2', '3']
    for value in ('', '0,1', '0,1,1,3', '0,1,,3'):
        with pytest.raises(ValueError):
            visible_devices(value)


def test_resume_requires_clean_pause_and_exact_horizon(tmp_path):
    assert resume_decision(tmp_path, 0, 80000) == 'fresh'
    (tmp_path / 'checkpoint.pt').touch()
    with pytest.raises(ValueError):
        resume_decision(tmp_path, 0, 80000)
    status = {'state': 'paused', 'step': 37000, 'total_steps': 80000}
    (tmp_path / 'training_state.json').write_text(json.dumps(status))
    assert resume_decision(tmp_path, 1, 80000) == 'resume'
    with pytest.raises(ValueError):
        resume_decision(tmp_path, 1, 90000)
    status.update(state='complete', step=80000)
    (tmp_path / 'training_state.json').write_text(json.dumps(status))
    assert resume_decision(tmp_path, 2, 80000) == 'complete'
    status.update(step=79999)
    (tmp_path / 'training_state.json').write_text(json.dumps(status))
    with pytest.raises(ValueError):
        resume_decision(tmp_path, 2, 80000)
