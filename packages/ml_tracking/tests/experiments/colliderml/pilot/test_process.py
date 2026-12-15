from pathlib import Path

import pytest
from ml_tracking.experiments.colliderml.pilot.process import process_matches


@pytest.mark.parametrize('argument,expected', [('/run/this', True), ('/run/other', False)])
def test_process_identity_requires_the_same_run(monkeypatch, argument, expected):
    monkeypatch.setattr(
        Path,
        'read_bytes',
        lambda path: b'python\0-m\0ml_tracking.experiments.colliderml.pilot.chains.train_chain\0--out\0/run/this\0',
    )
    assert process_matches(123, 'chains.train_chain', argument) is expected
    assert process_matches(123, 'chains.curriculum_chain', argument) is False
