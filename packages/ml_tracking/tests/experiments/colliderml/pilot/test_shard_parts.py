import json
from argparse import Namespace

import pytest
from ml_tracking.experiments.colliderml.pilot.data.shard_parts import merge, part_ranges


def test_part_ranges_cover_exactly():
    ranges = part_ranges(0, 10, 3)
    assert ranges == [(0, 4), (4, 8), (8, 10)]
    assert part_ranges(5, 6, 4) == [(5, 6)]


def write_part(level, split, indices, plan=None):
    directory = level / f'{split}-parts' / f'part-{indices[0]:05d}-{indices[-1] + 1:05d}'
    directory.mkdir(parents=True)
    events = [{'source_index': i, 'event_id': 100 + i, 'path': f'/x/{i}.pt'} for i in reversed(indices)]
    plan = plan or {'split': split, 'target_vertices': 1000, 'start': indices[0], 'stop': indices[-1] + 1}
    (directory / 'ready.json').write_text(json.dumps({'plan': plan, 'events': events}))


def test_merge_orders_and_checks_coverage(tmp_path):
    write_part(tmp_path, 'train', [0, 1, 2])
    write_part(tmp_path, 'train', [3, 4])
    merge(Namespace(level=tmp_path, split='train', count=5))
    ready = json.loads((tmp_path / 'train' / 'ready.json').read_text())
    assert [row['source_index'] for row in ready['events']] == [0, 1, 2, 3, 4]
    assert ready['plan']['start'] == 0 and ready['plan']['stop'] == 5 and len(ready['plan']['parts']) == 2


def test_merge_refuses_gaps_and_duplicates(tmp_path):
    write_part(tmp_path, 'train', [0, 1])
    write_part(tmp_path, 'train', [3])
    with pytest.raises(ValueError, match='missing'):
        merge(Namespace(level=tmp_path, split='train', count=4))
    write_part(tmp_path, 'train', [1, 2])
    with pytest.raises(ValueError):
        merge(Namespace(level=tmp_path, split='train', count=4))
