"""Calibration scan re-score with the current evaluator (2026-12-04).

One task = one (source, point, cohort, chunk). Source is either a shared-scan tag (calib84k_shared/infer/<tag>, the
per-event (hit, query, prob) pairs of the 2026-11-26 shared scan) or a paper predictions dir (sprint_1202 split, Ben's
handover at the chosen point). Shared predictions are built exactly as calib84k_shared's scan_task_shared.event_frame
(= CanonicalPredictionWriter shared rows). Evaluation: mltr-evaluate (pilot.score.prediction_run) of the rescore repo
(origin/main 3f93b2f6, envs/eval485, pyacts 48.5.0), settings of sprint_1204/ckf_calib/run.sh (the CKF reference of
results/calibration): direct mode on paper1000_raw_chunks, working points, technical selection, >= 7 measurements,
chi2 100, <= 2 holes/outliers; inclusive: truth pT >= 1, fitted pT >= 0.9 GeV, first 100 events of chunk 0; high pT:
truth and fitted pT >= 10 GeV, chunks 0-2 (125 events) + first 25 of chunk 3 = the first 400 paper events.
Counts are read with tracking_core.summary.rates (technical) for proto, proto@tight, kf, kf@tight.

  python task.py <name> <source> <object threshold> <mask threshold> <cohort> <chunk index>
<source>: tag:<TAG> or dir:<predictions root with chunk-XXXX-YYYY subdirs>
Output: OUT/counts/<name>/<cohort>/o<obj>_m<mask>_c<chunk>.json
"""
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import polars as pl
from tracking_core import summary
from tracking_core.schema import RunMeta, read_predictions, write_predictions

OUT = Path(os.path.expandvars('$SCRATCH/scratch/sprint_1204/calib_rescore'))
SCAN = Path(os.path.expandvars('$SCRATCH/calib84k_shared/infer'))
R = '$RUN_ROOT'
M = Path(os.path.expandvars('$SCRATCH/scratch/sprint_1202/rescore/repo'))
NUM = Path(os.path.expandvars('$SCRATCH/scratch/sprint_1202/numbers/chunks/paper'))
RAWC = Path(os.path.expandvars('$SCRATCH/newgraphs/paper1000_raw_chunks'))
PY = f'{R}/envs/eval485/bin/python'
CHUNKS = ('chunk-0000-0125', 'chunk-0125-0250', 'chunk-0250-0375', 'chunk-0375-0500')
COHORTS = {'inclusive': ('1', '.9', {0: 100}), 'highpt': ('10', '10', {0: 125, 1: 125, 2: 125, 3: 25})}
THREADS = os.environ.get('SCAN_THREADS', '32')


def event_frame(event_id, data, o, mask):
    """calib84k_shared scan_task_shared.event_frame, unchanged."""
    o = np.float32(o)
    query, hit, prob = data['pair_query'], data['pair_hit'], data['pair_prob']
    keep = (data['object_probs'][query] >= o) & (prob >= np.float32(mask))
    hit_ids, raw_ids = data['hit_ids'], data['raw_ids']
    assert len(np.unique(raw_ids)) == len(raw_ids) and np.isin(hit_ids, raw_ids).all()
    on_track = hit_ids[hit[keep]].astype(np.uint64)
    raw_u = raw_ids.astype(np.uint64)
    free = raw_u[~np.isin(raw_u, on_track)]
    n = len(on_track) + len(free)
    return pl.DataFrame({'event_id': pl.Series(np.full(n, event_id, dtype=np.uint64)),
                         'hit_id': pl.Series(np.concatenate([on_track, free])),
                         'predicted_track_id': pl.Series(np.concatenate([query[keep].astype(np.int64),
                                                                         np.full(len(free), -1, dtype=np.int64)])),
                         'score': pl.Series(np.concatenate([prob[keep].astype(np.float32),
                                                            np.full(len(free), np.nan, dtype=np.float32)]))})


LEVEL = Path(os.path.expandvars('$DATA_ROOT/prepared/pu200-newcuts-paper1000-v1'))
REMAP = None


def gnn_remap():
    """runs/gnn-pu200-paper/scripts/combine_gnn.py: events whose graph misses raw hits map hit ids with the inverse
    of the level's source_hit_ids; every other event keeps the graph hit id."""
    remap = {}
    for f in sorted((LEVEL / 'validation-parts').glob('*/events.jsonl')):
        for line in f.read_text().splitlines():
            r = json.loads(line)
            if r['hits'] != r['raw_source_hits']:
                remap[int(r['event_id'])] = Path(r['path']).parent / 'source_hit_ids.npy'
    return remap


def gnn_frame(event_id, point):
    """Canonical rows of one event (adapter/convert.graphs_to_predictions: every graph hit, score NaN)."""
    global REMAP
    with np.load(OUT / 'gnn_labels' / point / f'{event_id}.npz') as data:
        hit, label = data['hit_id'].astype(np.int64), data['label'].astype(np.int64)
    if REMAP is None:
        REMAP = gnn_remap()
    if event_id in REMAP:
        source = np.load(REMAP[event_id]).astype(np.int64)
        inv = np.full(int(source.max()) + 1, -1, dtype=np.int64)
        inv[source] = np.arange(len(source))
        hit = inv[hit]
        assert (hit >= 0).all(), event_id
    return pl.DataFrame({'event_id': pl.Series(np.full(len(hit), event_id, dtype=np.uint64)),
                         'hit_id': pl.Series(hit.astype(np.uint64)), 'predicted_track_id': pl.Series(label),
                         'score': pl.Series(np.full(len(hit), np.nan, dtype=np.float32))})


def main():
    name, source, obj, mask, cohort, chunk = sys.argv[1:7]
    chunk = int(chunk)
    pt, reco, sizes = COHORTS[cohort]
    nev = sizes[chunk]
    key = f'o{obj}_m{mask}_c{chunk}'
    out = OUT / 'counts' / name / cohort / f'{key}.json'
    if out.exists():
        print('skip', out)
        return
    cdir = CHUNKS[chunk]
    emap = NUM / cdir / 'event_map.json'
    m = json.loads(emap.read_text())['position_to_event_id']
    ids = [int(m[k]) for k in sorted(m, key=int)][:nev]
    work = OUT / 'work' / name / cohort / key
    shutil.rmtree(work, ignore_errors=True)
    pred = work / 'pred'
    if source.startswith('tag:'):
        tag = source[4:]
        frames = []
        for event_id in ids:
            with np.load(SCAN / tag / 'events' / f'{event_id}.npz') as data:
                frames.append(event_frame(event_id, data, float(obj), float(mask)))
        meta = RunMeta(run_id=f'{tag}:{key}', implementation='ml_tracking:calib84k_shared_scan',
                       config={'object_threshold': float(obj), 'mask_threshold': float(mask),
                               'assignment_policy': 'shared', 'source': str(SCAN / tag)}, wrote_at='rescore-20261204')
        write_predictions(pl.concat(frames), pred, meta)
        src_record = str(SCAN / tag)
    elif source.startswith('gnn:'):
        point = source[4:]
        frames = [gnn_frame(event_id, point) for event_id in ids]
        meta = RunMeta(run_id=f'{point}:{key}', implementation='baselines:acorn:calibration_scan',
                       config={'point': point, 'labels': str(OUT / 'gnn_labels' / point),
                               'scores': '$SCRATCH/gnn-pu200-paper/infer/paper/cc0.5',
                               'builder_script': str(OUT / 'scripts/gnn_build.py')}, wrote_at='rescore-20261204')
        write_predictions(pl.concat(frames), pred, meta)
        src_record = str(OUT / 'gnn_labels' / point)
    else:
        root = Path(source[4:]) / cdir
        frame, meta = read_predictions(root)
        part = frame.filter(pl.col('event_id').is_in(ids))
        assert part['event_id'].n_unique() == len(ids), (root, part['event_id'].n_unique())
        write_predictions(part, pred, meta)
        src_record = str(root)
    ev = work / 'eval'
    cmd = [PY, '-m', 'ml_tracking.experiments.colliderml.pilot.score.prediction_run', '--predictions', str(pred),
           '--samples', 'input', '--hits-dir', str(RAWC / cdir / 'hits'), '--particles-dir',
           str(RAWC / cdir / 'particles'), '--event-map', str(emap), '--events', str(nev), '--repo', str(M),
           '--out', str(ev), '--split-role', 'diagnostic', '--working-points', '--selections', 'technical',
           '--pt-min-gev', pt, '--min-measurements', '7', '--chi2-cut', '100', '--reco-pt-min-gev', reco,
           '--max-holes', '2', '--max-outliers', '2', '--num-threads', THREADS]
    env = dict(os.environ, OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', PYTHONUNBUFFERED='1',
               PYTHONPATH=f'{M}/packages/tracking_core/src:{M}/packages/ml_tracking/src',
               MPLCONFIGDIR='$SCRATCH/mplcache')
    work.mkdir(parents=True, exist_ok=True)
    with open(work / 'eval.log', 'w') as log:
        code = subprocess.run(cmd, env=env, stdout=log, stderr=subprocess.STDOUT, cwd='/tmp').returncode
    if code != 0:
        raise SystemExit(f'prediction_run failed ({code}): {work}/eval.log')
    s = summary.load(ev)
    assert [int(e) for e in s['events']] == ids
    counts = {'name': name, 'source': src_record, 'object_threshold': obj, 'mask_threshold': mask,
              'cohort': cohort, 'chunk': cdir, 'events': ids, 'pt_min_gev': float(pt), 'reco_pt_min_gev': float(reco),
              'prototracks': s['track_stats']['input']['prototracks']}
    for level in ('proto', 'proto@tight', 'kf', 'kf@tight'):
        r = summary.rates(s, level, selection='technical')
        for metric in ('efficiency', 'fake_rate'):
            counts[f'{level}/{metric}'] = [int(r[metric]['accepted']), int(r[metric]['total'])]
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(counts) + '\n')
    shutil.rmtree(work, ignore_errors=True)
    print('done', out, flush=True)


if __name__ == '__main__':
    main()
