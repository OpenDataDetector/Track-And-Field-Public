import json

import pytest
from ml_tracking.experiments.colliderml.pilot.execution import execution_id


def test_cluster_execution_keeps_slurm_identity(monkeypatch):
    monkeypatch.setenv("SLURM_JOB_ID", "123")
    monkeypatch.setenv("PILOT_LOCAL_RECORD", "/nonexistent/local-record.json")
    assert execution_id() == "123"


def test_local_execution_requires_a_live_record(tmp_path, monkeypatch):
    monkeypatch.delenv("SLURM_JOB_ID", raising=False)
    monkeypatch.delenv("PILOT_LOCAL_RECORD", raising=False)
    with pytest.raises(ValueError, match="recorded"):
        execution_id()
    record = tmp_path / "allocation.json"
    monkeypatch.setenv("PILOT_LOCAL_RECORD", str(record))
    record.write_text(json.dumps({"state": "running", "execution": "local", "id": "local-test"}))
    assert execution_id() == "local-test"
    record.write_text(json.dumps({"state": "complete", "execution": "local", "id": "local-test"}))
    with pytest.raises(ValueError, match="running"):
        execution_id()
