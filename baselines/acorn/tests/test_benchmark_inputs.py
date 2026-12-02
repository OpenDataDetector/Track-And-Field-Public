import gzip
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).parents[1]))
from adapter.benchmark_inputs import config_metadata, digest, load_graph, select_events


def test_manifest_cohort_validation():
    with pytest.raises(ValueError, match='fewer'):
        select_events({'splits': {'test': []}}, 'test', 1)
    with pytest.raises(ValueError, match='duplicate'):
        select_events({'splits': {'test': [{'event_id': 1}] * 2}}, 'test', 2)


def test_checkpoint_infinite_cut_metadata_is_explicit_and_json_safe():
    import json

    result = config_metadata({'cuts': [-float('inf'), 1., float('inf')]})
    assert result == {'cuts': ['-inf', 1., 'inf']}
    json.dumps(result, allow_nan=False)


def test_graph_identity_and_checksum(tmp_path):
    path = tmp_path / 'event.pyg.gz'
    with gzip.open(path, 'wb') as stream:
        torch.save({'event_id': 35, 'hit_x': torch.ones(2)}, stream)
    entry = {'path': str(path), 'event_id': 35, 'graph_sha256': digest(path)}
    assert int(load_graph(entry, tmp_path).event_id) == 35
    with pytest.raises(ValueError, match='IDs disagree'):
        load_graph({**entry, 'event_id': 36}, tmp_path)
    with pytest.raises(ValueError, match='checksum'):
        load_graph({**entry, 'graph_sha256': 'wrong'}, tmp_path)
