"""Condense the high-pT appendix scoring into paper/results/highpt/.

Port of reports/highpt-appendix/heldout/scripts/combined_compare.py (pilot run root). Reads, on NERSC, the shared-hit
ACTS evaluations of every 125-event chunk of the 1,000 diagnostic PU200 events and of the four held-out test sets
(b1 to b4, 8,883 events), and the inference receipts of the scored predictions. Writes per-group counters and the
per-bin technical tight histogram of every model, the pooled per-bin counts, the event IDs of each group, a
description of every model with its checkpoint sha256, and SHA256SUMS. No inference or evaluation is run.

Groups: every evaluation chunk (about 125 events) is one group. A short remainder chunk (under 60 events) joins the
previous group of its set, by summing counters, so the 9,883 events give 79 groups. The published CKF tracks are the
ACTS 'reference' sample of the same chunks; every other model is the 'input' sample.

    python paper/collect_highpt.py [--paper-root P1] [--heldout-root P2] [--output DIR] [--workers N]
"""

import argparse
import csv
import gc
import hashlib
import json
import multiprocessing
import os
from pathlib import Path

import numpy as np

P1 = Path(os.path.expandvars('$SCRATCH/study-scoring-1000'))
P2 = Path(os.path.expandvars('$SCRATCH/highpt-heldout'))
OUTPUT = Path(__file__).resolve().parent / 'results/highpt'
SETS = {
    'paper': 'pu200-newcuts-paper1000-v1',
    'b1': 'pu200-newcuts-test10k-b1-v1',
    'b2': 'pu200-newcuts-test10k-b2-v1',
    'b3': 'pu200-newcuts-test10k-b3-v1',
    'b4': 'pu200-newcuts-test10k-b4-v1',
}
# label -> description. Checkpoint identity comes from the inference receipts.
MODELS = {
    'CKF': 'published CKF tracks of the ColliderML release (ACTS reference sample)',
    'GNN': 'Acorn GNN-128 at update 2,424,000 with FastWalkthrough at (0.075, 0.2, 0.6)',
    'EG_ext84k': 'EdgeGeo paper run, 84,000 updates',
    'EG_69k': 'EdgeGeo without the kNN, 69,000 updates from scratch (decay 63,000 to 69,000)',
    'EG_dynknn_69k': 'EdgeGeo + dynamic kNN, 69,000 updates from scratch (decay 63,000 to 69,000)',
    'EG_dynknn_ft84k': 'EdgeGeo + dynamic kNN, 84,000 updates (the kNN run restarted at 63,000 like the EdgeGeo paper '
    'run, decay 78,000 to 84,000)',
    'EG_dynknn_cf_ft84k': 'EdgeGeo + dynamic kNN + cluster features, fine-tune of the kNN run from 63,000 to 84,000 '
    'updates with the cluster features added',
    'EG_br25k': 'EdgeGeo, branch decayed from 15,000 to 25,000 updates',
    'EG_dynknn_br25k': 'EdgeGeo + dynamic kNN, branch decayed from 15,000 to 25,000 updates',
    'FG_ext84k': 'FlexGeo paper run, 84,000 updates',
    'FG_cf_84k': 'FlexGeo + cluster features, fine-tune 63,000 to 84,000 updates',
    'OVC_ext_84k': 'FlexGeo + hard-scatter overlay, 84,000 updates',
}
SELECTIONS = ('technical', 'physics_hs')
HIST = 'trackeff_vs_LogPt'
RECEIPT_KEYS = (
    'run_dir',
    'checkpoint',
    'checkpoint_sha256',
    'checkpoint_step',
    'config_sha256',
    'object_threshold',
    'mask_threshold',
    'assignment_policy',
    'precision',
    'code',
)
GNN_CUTS = {'builder': 'fastwalk', 'score_cut_cc': 0.075, 'score_cut_walk': {'min': 0.2, 'add': 0.6}}


def chunk_root(label, event_set, p1, p2):
    if label == 'CKF':
        return p2 / 'chunks' / f'CKF_{event_set}'
    if label == 'GNN':
        return p2 / 'chunks' / f'GNN_{event_set}_shared'
    if event_set == 'paper':
        return p1 / 'chunks' / f'{label}_shared'
    return p2 / 'chunks' / f'{label}_{event_set}_shared'


def chunk_dirs(label, event_set, p1, p2):
    root = chunk_root(label, event_set, p1, p2)
    dirs = sorted(d for d in root.glob('chunk-*') if d.is_dir())
    missing = [d.name for d in dirs if not (d / 'summary.json').exists()]
    if not dirs or missing:
        raise ValueError(f'{label} {event_set}: no complete evaluation under {root} (missing {missing})')
    return dirs


def receipt(label, event_set, p1, p2):
    """Inference receipt of the scored predictions (None for the CKF reference)."""
    if label == 'CKF':
        return None
    if label == 'GNN' or event_set != 'paper':
        path = p2 / 'infer_sh' / f'{label}_{event_set}' / 'inference.json'
    else:
        path = p1 / 'infer_sh' / label / 'inference.json'
    return path, json.loads(path.read_text())


def identity_of(label, r):
    """Identity of the scored predictions and the events they cover, from a receipt; checks the stated settings."""
    if label == 'GNN':
        meta = json.loads((Path(r['predictions']) / 'meta.json').read_text())
        timing = json.loads((Path(meta['config']['scores_from']) / 'timing.json').read_text())
        cuts = {k: meta['config'][k] for k in GNN_CUTS}
        if cuts != GNN_CUTS:
            raise ValueError(f'GNN {r["tag"]}: track-building cuts {cuts}')
        this = {
            'implementation': meta['implementation'],
            **cuts,
            'checkpoint_sha256': timing['config']['checkpoint_sha256'],
        }
        return this, {int(e['event_id']) for e in timing['events']}
    this = {k: r[k] for k in RECEIPT_KEYS}
    # the scored (shared) predictions: their own meta.json must state the thresholds, the shared assignment and the
    # receipt's checkpoint
    meta = json.loads((Path(r['predictions']['shared']) / 'meta.json').read_text())['config']
    if (
        (this['object_threshold'], this['mask_threshold']) != (0.2, 0.5)
        or (meta['object_threshold'], meta['mask_threshold']) != (0.2, 0.5)
        or 'shared hits allowed' not in this['assignment_policy']['shared']
        or 'shared hits allowed' not in meta['assignment_policy']
        or meta['checkpoint'] != this['checkpoint']
    ):
        raise ValueError(f'{r["tag"]}: thresholds, shared assignment or checkpoint differ from the stated settings')
    return this, set(r['event_ids'])


def counts(eval_dir, sample):
    """Counters and the technical tight histogram of one chunk evaluation (as combined_compare.counts)."""
    from tracking_core import summary

    s = summary.load(eval_dir)
    out = {'events': [int(e) for e in s['events']]}
    for sel in SELECTIONS:
        r = summary.rates(s, 'proto@tight', sample=sample, selection=sel)
        out[f'{sel}_tight'] = [float(r['efficiency']['accepted']), float(r['efficiency']['total'])]
    r = summary.rates(s, 'proto', sample=sample, selection='technical')
    out['vl_fake'] = [float(r['fake_rate']['accepted']), float(r['fake_rate']['total'])]
    bundle = summary.load_bundle(eval_dir)
    levels = bundle['hists'][sample]
    h = levels[summary._resolve(levels, 'proto@tight', 'technical')][HIST]
    out['edges'] = np.asarray(h['total'].axes[0].edges, dtype=float).tolist()
    out['accepted'] = np.asarray(h['accepted'].values(flow=True), dtype=float)[1:-1].tolist()
    out['total'] = np.asarray(h['total'].values(flow=True), dtype=float)[1:-1].tolist()
    del bundle
    gc.collect()
    return out


def as_int(values, what):
    ints = [int(round(v)) for v in values]
    if any(abs(i - v) > 1e-9 for i, v in zip(ints, values, strict=True)):
        raise ValueError(f'{what}: non-integer counts')
    return ints


def merge(groups):
    """Chunks of one model and set -> groups; a remainder chunk under 60 events joins the previous group."""
    out = []
    for name, c in groups:
        if len(c['events']) < 60 and out:
            prev_name, prev = out[-1]
            if c['edges'] != prev['edges']:
                raise ValueError(f'{name}: histogram edges differ from {prev_name}')
            merged = {'events': prev['events'] + c['events'], 'edges': prev['edges']}
            for k in ('technical_tight', 'physics_hs_tight', 'vl_fake', 'accepted', 'total'):
                merged[k] = list(np.add(prev[k], c[k]))
            out[-1] = (f'{prev_name}+{name.split("/")[-1]}', merged)
        else:
            out.append((name, c))
    return out


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--paper-root', type=Path, default=P1)
    parser.add_argument('--heldout-root', type=Path, default=P2)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    parser.add_argument('--workers', type=int, default=32)
    args = parser.parse_args()
    p1, p2 = args.paper_root, args.heldout_root
    jobs, models, inferred = [], {}, {}
    for label, description in MODELS.items():
        ident = None
        receipts = []
        for event_set in SETS:
            got = receipt(label, event_set, p1, p2)
            if got is not None:
                path, r = got
                this, inferred[label, event_set] = identity_of(label, r)
                if ident is None:
                    ident = this
                elif this != ident:
                    raise ValueError(f'{label} {event_set}: receipt differs from the other sets ({path})')
                receipts.append(str(path))
            for d in chunk_dirs(label, event_set, p1, p2):
                jobs.append((label, event_set, d))
        models[label] = {
            'description': description,
            'sample': 'reference' if label == 'CKF' else 'input',
            **({'inference': ident, 'receipts': receipts} if ident else {}),
        }
    with multiprocessing.Pool(args.workers) as pool:
        results = pool.starmap(counts, [(d, models[label]['sample']) for label, _, d in jobs], chunksize=1)
    by_label = {}
    for (label, event_set, d), c in zip(jobs, results, strict=True):
        if label != 'CKF' and not set(c['events']) <= inferred[label, event_set]:
            raise ValueError(f'{label} {event_set} {d.name}: scored events outside the inference receipt')
        c = {
            'events': c['events'],
            'technical_tight': c['technical_tight'],
            'physics_hs_tight': c['physics_hs_tight'],
            'vl_fake': c['vl_fake'],
            'edges': c['edges'],
            'accepted': c['accepted'],
            'total': c['total'],
        }
        by_label.setdefault(label, {}).setdefault(event_set, []).append((f'{event_set}/{d.name}', c))
    groups = {label: [g for event_set in SETS for g in merge(by_label[label][event_set])] for label in MODELS}
    reference = groups['CKF']
    names = [n for n, _ in reference]
    edges = reference[0][1]['edges']
    for label, g in groups.items():
        if [n for n, _ in g] != names:
            raise ValueError(f'{label}: groups differ from the CKF groups')
        for (n, c), (_, r) in zip(g, reference, strict=True):
            if c['events'] != r['events']:
                raise ValueError(f'{label} {n}: events differ from the CKF group')
            if c['edges'] != edges:
                raise ValueError(f'{label} {n}: histogram edges differ')
            if c['total'] != r['total'] or c['technical_tight'][1] != r['technical_tight'][1]:
                raise ValueError(f'{label} {n}: technical targets differ from the CKF group')
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    with open(out / 'group-counts.csv', 'w', newline='') as stream:
        w = csv.writer(stream, lineterminator='\n')
        w.writerow(
            [
                'model',
                'group',
                'events',
                'technical_tight_accepted',
                'technical_tight_total',
                'physics_hs_tight_accepted',
                'physics_hs_tight_total',
                'vl_fake_accepted',
                'vl_fake_total',
            ]
        )
        for label, g in groups.items():
            for n, c in g:
                w.writerow(
                    [
                        label,
                        n,
                        len(c['events']),
                        *as_int(c['technical_tight'] + c['physics_hs_tight'] + c['vl_fake'], f'{label} {n}'),
                    ]
                )
    with open(out / 'group-bins.csv', 'w', newline='') as stream:
        w = csv.writer(stream, lineterminator='\n')
        nbins = len(edges) - 1
        w.writerow(['model', 'group', *(f'accepted_{j}' for j in range(nbins)), *(f'total_{j}' for j in range(nbins))])
        for label, g in groups.items():
            for n, c in g:
                w.writerow([label, n, *as_int(c['accepted'], f'{label} {n}'), *as_int(c['total'], f'{label} {n}')])
    with open(out / 'pooled-bins.csv', 'w', newline='') as stream:
        w = csv.writer(stream, lineterminator='\n')
        w.writerow(['model', 'bin', 'pt_lo', 'pt_hi', 'accepted', 'total'])
        for label, g in groups.items():
            a = as_int(np.sum([c['accepted'] for _, c in g], axis=0).tolist(), label)
            t = as_int(np.sum([c['total'] for _, c in g], axis=0).tolist(), label)
            for j in range(len(edges) - 1):
                w.writerow([label, j, repr(edges[j]), repr(edges[j + 1]), a[j], t[j]])
    event_ids = {n: c['events'] for n, c in reference}
    (out / 'event-ids.json').write_text(json.dumps(event_ids, separators=(',', ':')) + '\n')
    per_set = {s: sum(len(c['events']) for n, c in reference if n.startswith(f'{s}/')) for s in SETS}
    meta = {
        'schema_version': 1,
        'cohort': {
            'description': 'the 1,000 diagnostic PU200 events (paper, NumEvaluationEventsFullPileup) plus 8,883 '
            'held-out test events (b1 to b4); 79 groups of about 125 events',
            'events': sum(per_set.values()),
            'groups': len(names),
            'sets': {s: {'prepared_level': SETS[s], 'events': per_set[s]} for s in SETS},
            'event_ids_sha256': sha256(out / 'event-ids.json'),
        },
        'settings': {
            'inference': 'MaskFormer: object probability >= 0.2 and mask probability >= 0.5, shared hits, one '
            'inference per checkpoint (receipts below); GNN: FastWalkthrough tracks with component, '
            'minimum and add thresholds (0.075, 0.2, 0.6)',
            'evaluation': 'ACTS pre-fit (proto) level per chunk. technical_tight = proto@tight (0.9, double '
            'matching), technical selection; physics_hs_tight = proto@tight, hard-scatter physics '
            'selection; vl_fake = fake rate at very loose (proto, 0.5, double) over all candidate-cut '
            'tracks, technical selection. Bins: proto@tight trackeff_vs_LogPt, technical selection, '
            'under- and overflow dropped; bin j spans bin_edges[j] to bin_edges[j+1] in GeV.',
            'bin_edges': edges,
            'groups': 'one group per evaluation chunk; a remainder chunk under 60 events joins the previous group '
            'of its set',
        },
        'source': 'P1 = $SCRATCH/study-scoring-1000 (paper set), P2 = '
        '$SCRATCH/highpt-heldout (held-out sets, CKF and GNN everywhere): '
        'chunks/<tag>/chunk-*/summary.json, infer_sh/<tag>/inference.json',
        'groups': names,
        'models': models,
    }
    (out / 'highpt.json').write_text(json.dumps(meta, indent=1) + '\n')
    files = ['event-ids.json', 'group-bins.csv', 'group-counts.csv', 'highpt.json', 'pooled-bins.csv']
    (out / 'SHA256SUMS').write_text(''.join(f'{sha256(out / f)}  {f}\n' for f in files))
    print('wrote', out, len(names), 'groups', meta['cohort']['events'], 'events')


if __name__ == '__main__':
    main()
