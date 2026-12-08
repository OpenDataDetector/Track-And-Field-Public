"""Compare the c078 labels of this scan with Ben's handover GNN predictions (chunk-0000-0125, first 100 events)."""
import json
import sys

import numpy as np
import polars as pl

sys.path.insert(0, '$SCRATCH/scratch/sprint_1204/calib_rescore/scripts')
import task  # noqa: E402
from tracking_core.schema import read_predictions  # noqa: E402

m = json.load(open('$SCRATCH/scratch/sprint_1202/numbers/chunks/paper/chunk-0000-0125/event_map.json'))
ids = [int(m['position_to_event_id'][k]) for k in sorted(m['position_to_event_id'], key=int)][:100]
ben, _ = read_predictions('$SCRATCH/scratch/sprint_1202/numbers/split/acorn/paper/chunk-0000-0125')
diff = []
for e in ids:
    ours = task.gnn_frame(e, 'acorn2424-c078').sort('hit_id')
    theirs = ben.filter(pl.col('event_id') == e).sort('hit_id')
    same_hits = ours.height == theirs.height and np.array_equal(ours['hit_id'].to_numpy(), theirs['hit_id'].to_numpy())
    if not same_hits:
        diff.append((e, 'hits', ours.height, theirs.height))
        continue
    a, b = ours['predicted_track_id'].to_numpy(), theirs['predicted_track_id'].to_numpy()
    # compare partitions: relabel by first occurrence
    def canon(x):
        _, first, inv = np.unique(x, return_index=True, return_inverse=True)
        return first[inv]
    if not np.array_equal(canon(a), canon(b)) or not np.array_equal(a < 0, b < 0):
        diff.append((e, 'labels', int((canon(a) != canon(b)).sum())))
print(len(ids), 'events;', len(diff), 'differ:', diff[:10])
