"""PU200 calibration scan with SHARED hit assignment, GPU half (2026-11-26).

Same inference path as ../remaining84k/scan_infer.py (run's code copy, build_tracker, strict state_dict, model.eval,
bf16 autocast, the paper-1000 filtered caches, first 400 paper events). Instead of the exclusive winner per hit it
stores, per event, the object probability of every query and every (query, hit) pair with object probability >= 0.01
and mask probability >= 0.3 (the smallest object and mask thresholds of the 9 x 5 grid). The shared rule of
prediction_writer.shared_assignments (main, PR #64) at any grid point (o, m) is then "pairs with object prob >= o and
mask prob >= m", plus one -1 row per raw hit on no track (scan_task_shared.py). All comparisons are float32, as in
torch. Every event is checked in-script against the dense shared rule at (0.2, 0.5) and (0.01, 0.3).

  python scan_infer_shared.py <tag> <run dir> <step> <cache name or cache.json>
Output: W/infer/<tag>/events/<event id>.npz (hit_ids, raw_ids, object_probs, pair_query, pair_hit, pair_prob) and
W/infer/<tag>/inference.json, W = $SCRATCH/calib84k_shared.
"""
import os
import hashlib
import json
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import torch

R = Path(os.path.expandvars('$RUN_ROOT'))
W = Path(os.path.expandvars('$SCRATCH/calib84k_shared'))
CACHES = {'edge': R / 'reports/pu200-final-1000/caches/edge/cache.json',
          'flex055': R / 'reports/pu200-final-1000/caches/flex055/cache.json',
          'published': R / 'reports/pu200-final-1000/caches/published/cache.json'}
PAPER_IDS = R / 'runs/highpt-sprint/data/paper_event_ids.json'
MIN_OBJECT, MIN_MASK = 0.01, 0.3
N_EVENTS = 400
CPU_TEST = __import__('os').environ.get('SCAN_CPU_TEST') == '1'  # one event on the CPU, output under W/test


def sha256(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as stream:
        for block in iter(lambda: stream.read(1 << 24), b''):
            digest.update(block)
    return digest.hexdigest()


def dense_shared(object_probs, mask_probs, o, m):
    """prediction_writer.shared_assignments of main (PR #64), verbatim logic."""
    valid = torch.nonzero(object_probs >= o, as_tuple=False).flatten()
    values = mask_probs[valid]
    local_query, hit_index = torch.nonzero(values >= m, as_tuple=True)
    return hit_index, valid[local_query].to(torch.int64), values[local_query, hit_index].to(torch.float32)


def sparse_shared(object_probs, query, hit, prob, o, m):
    keep = (object_probs[query] >= np.float32(o)) & (prob >= np.float32(m))
    return hit[keep], query[keep], prob[keep]


def check(event_objects, event_masks, arrays, o, m):
    h, q, s = dense_shared(event_objects, event_masks, o, m)
    dense = np.stack([q.numpy(), h.numpy()], 1)
    hs, qs, ss = sparse_shared(arrays['object_probs'], arrays['pair_query'], arrays['pair_hit'], arrays['pair_prob'],
                               o, m)
    sparse = np.stack([qs, hs], 1).astype(np.int64)
    a, b = np.lexsort(dense.T[::-1]), np.lexsort(sparse.T[::-1])
    assert np.array_equal(dense[a], sparse[b]) and np.array_equal(s.numpy()[a], ss[b]), (o, m)
    return len(dense)


@torch.no_grad()
def main():
    from ml_tracking.experiments.colliderml.pilot.highpt.infer import check_new_cut_graphs, load_event
    from ml_tracking.experiments.colliderml.pilot.train.lightning_fresh import build_tracker
    from ml_tracking.experiments.colliderml.pilot.train.loop import move
    from ml_tracking.experiments.colliderml.prediction_writer import CanonicalPredictionWriter

    tag, run_dir, step, which = sys.argv[1], Path(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
    cell = W / ('test' if CPU_TEST else 'infer') / tag
    record_path = cell / 'inference.json'
    if record_path.exists():
        print('skip', record_path, flush=True)
        return
    (cell / 'events').mkdir(parents=True, exist_ok=True)
    config_path = run_dir / 'config.json'
    checkpoint = run_dir / 'checkpoints' / f'step-{step:06d}.ckpt'
    config = json.loads(config_path.read_text())
    cache = CACHES.get(which, Path(which))
    cache_record = json.loads(cache.read_text())
    check_new_cut_graphs(cache_record, splits=('validation',))
    entries = cache_record['splits']['validation'][:N_EVENTS]
    cache_ids = [int(e['event_id']) for e in entries]
    paper = [int(i) for i in json.loads(PAPER_IDS.read_text())['event_ids']]
    assert cache_ids == paper[:N_EVENTS], 'cache order is not the paper order'
    model = build_tracker(config)
    state = torch.load(checkpoint, map_location='cpu', weights_only=False)
    weights = {k.removeprefix('model.'): v for k, v in state['state_dict'].items() if k.startswith('model.')}
    model.load_state_dict(weights, strict=True)
    model = (model if CPU_TEST else model.cuda()).eval()
    assert not config.get('hit_features'), 'cluster-feature runs are not part of the scan'
    device = next(model.parameters()).device
    if not CPU_TEST:
        torch.cuda.reset_peak_memory_stats()
    started = time.monotonic()
    event_ids, pairs_checked = [], 0
    for entry in (entries[:1] if CPU_TEST else entries):
        inputs, targets = load_event(entry['path'])
        event_id = int(targets['event_id'].reshape(-1)[0])
        event_ids.append(event_id)
        out = cell / 'events' / f'{event_id}.npz'
        if out.exists():
            continue
        inputs, targets = move((inputs, targets), device)
        with torch.autocast('cpu' if CPU_TEST else 'cuda', dtype=torch.bfloat16):
            outputs = model(inputs)
        predictions = model.predict({'final': outputs['final']})
        final = {key: predictions['final'][key] for key in ('flow_valid', 'flow_sihit_assignment')}
        object_probs, mask_probs = CanonicalPredictionWriter._find_probabilities(final)
        n_hits = int(inputs['sihit_valid'][0].sum().item())
        # exactly the tensors CanonicalPredictionWriter.add_batch passes to shared_assignments
        event_masks = mask_probs[0].detach().float().cpu()[:, :n_hits]
        event_objects = object_probs[0].detach().float().cpu()
        hit_index, query, prob = dense_shared(event_objects, event_masks, MIN_OBJECT, MIN_MASK)
        arrays = {'hit_ids': inputs['sihit_original_hit_id'][0, :n_hits].detach().cpu().long().numpy(),
                  'raw_ids': inputs['raw_hit_ids'][0].detach().cpu().long().numpy(),
                  'object_probs': event_objects.numpy().astype(np.float32),
                  'pair_query': query.numpy().astype(np.int32), 'pair_hit': hit_index.numpy().astype(np.int32),
                  'pair_prob': prob.numpy().astype(np.float32)}
        for o, m in ((0.2, 0.5), (0.01, 0.3), (0.9, 0.7)):
            pairs_checked += check(event_objects, event_masks, arrays, o, m)
        tmp = out.with_suffix('.tmp.npz')
        np.savez(tmp, **arrays)
        tmp.rename(out)
        del outputs, predictions, final, inputs, targets, object_probs, mask_probs, event_masks
    if CPU_TEST:
        print('CPU test ok', event_ids, pairs_checked, flush=True)
        return
    assert event_ids == cache_ids
    record = {'tag': tag, 'run_dir': str(run_dir), 'cache_name': which, 'event_ids': event_ids,
              'checkpoint': str(checkpoint), 'checkpoint_sha256': sha256(checkpoint), 'config': str(config_path),
              'config_sha256': sha256(config_path),
              'checkpoint_step': int(state['pilot']['step']) if 'pilot' in state else None,
              'cache': str(cache), 'filter_dir': cache_record['config'].get('filter_dir'),
              'stored_pairs': {'object_prob_min': MIN_OBJECT, 'mask_prob_min': MIN_MASK},
              'assignment_policy': 'shared', 'pairs_checked_against_dense_rule': pairs_checked,
              'precision': 'bf16 autocast', 'seconds_total': time.monotonic() - started,
              'peak_memory_gb': torch.cuda.max_memory_allocated() / 1e9, 'gpu': torch.cuda.get_device_name(),
              'code': str(Path(sys.modules['ml_tracking'].__file__).parents[3]),
              'wrote_at': datetime.now(UTC).isoformat()}
    record_path.write_text(json.dumps(record, indent=2) + '\n')
    print(json.dumps({k: record[k] for k in ('tag', 'checkpoint_step', 'seconds_total', 'peak_memory_gb')}), flush=True)


if __name__ == '__main__':
    main()
