"""Condense the run-root measurements behind the hand-written numbers of the paper into paper/results.

Each topic reads its raw sources (benchmark outputs, run logs, the job ledger, released CKF tracks) from the
Perlmutter run root and writes small CSV/JSON files plus a SHA256SUMS under results/<topic>/. The paper macros are
then generated from the committed files only (figscripts/figures/text_macros.py), so this script is needed only to
re-derive the condensed files from the raw sources.

  python paper/collect_paper_numbers.py <topic> [--root R] [--output results]

Topics: window-cost, training-cost, dynknn, gpu-profile, shared-hits, neighbourhoods, all.
CPU only; shared-hits reads about 1.4 GB of CKF tracks and takes a few minutes.
"""

import argparse
import csv
import glob
import hashlib
import json
import os
import re
import shutil
from pathlib import Path

ROOT = Path(os.path.expandvars('$RUN_ROOT'))
SCRATCH = Path(os.path.expandvars('$SCRATCH'))
RESULTS = Path(__file__).resolve().parent / 'results'
REPO = Path(__file__).resolve().parents[1]
CKF_TRACKS = Path(os.path.expandvars('$COLLIDERML_SOURCE/simulation/full_pileup/ttbar/v1/parquet/reco/tracks'))


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_csv(path, rows):
    with open(path, 'w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def write_json(path, data, indent=1):
    Path(path).write_text(json.dumps(data, indent=indent) + '\n')


def identity(path):
    """Source key: repository-relative inside the checkout, absolute elsewhere."""
    path = Path(path).resolve()
    try:
        return str(path.relative_to(REPO))
    except ValueError:
        return str(path)


def checksums(directory, sources, sized=(), records=None):
    """SHA256SUMS of the written files and SOURCES.json with the digest of every raw input. `sized` lists large
    inputs (released CKF shards) that are identified by name and byte size instead of a digest; `records` maps a
    live file (the job ledger) to the digest of the entries that were read from it."""
    record = {identity(p): sha256(p) for p in sources}
    record |= {identity(p): {'bytes': Path(p).stat().st_size} for p in sized}
    record |= records or {}
    write_json(directory / 'SOURCES.json', dict(sorted(record.items())))
    names = sorted(p.name for p in directory.iterdir() if p.is_file() and p.name not in ('SHA256SUMS', 'README.md'))
    (directory / 'SHA256SUMS').write_text(''.join(f'{sha256(directory / n)}  {n}\n' for n in names))


def window_cost(root, out):
    """One-A100 tracker and hit-filter training-step benchmark (2026-11-20) and the phi-rank window reach."""
    src = root / 'reports/window-cost'
    data = json.loads((src / 'data.json').read_text())
    rows = []
    for record in data['configurations']:
        model = record['model']
        mask = model['encoder_mask']
        window = mask.get('size', '') if mask.get('kind') == 'window' else ''
        for event in record['per_event']:
            rows.append(
                {
                    'config': record['label'],
                    'mode': record['mode'],
                    'filter': record['filter'],
                    'encoder': mask['kind'],
                    'window': window,
                    'decoder_masks': 'contiguous' if model['contiguous_decoder_masks'] else 'default',
                    'checkpoint_step': model['checkpoint_step'],
                    'event_id': event['event_id'],
                    'hits': event['hits'],
                    'seconds': round(event['step'] if record['mode'] == 'train' else event['model'], 6),
                    'peak_gb': round(event['peak_gb'], 6),
                }
            )
    write_csv(out / 'tracker-steps.csv', rows)
    filters = json.loads((src / 'filter_data.json').read_text())
    write_csv(
        out / 'filter-steps.csv',
        [
            {
                'config': r['label'],
                'encoder': r['encoder'],
                'window': r.get('window') or '',
                'trained_window': r.get('trained_window') or '',
                'median_hits': r['median_hits'],
                'train_step_s': round(r['train_step_s'], 6),
                'train_step_q1': round(r['train_step_s_iqr'][0], 6),
                'train_step_q3': round(r['train_step_s_iqr'][1], 6),
                'train_peak_gb_max': round(r['train_peak_gb_max'], 6),
                'infer_s': round(r['infer_s'], 6),
                'infer_peak_gb_max': round(r['infer_peak_gb_max'], 6),
            }
            for r in filters['rows']
        ],
    )
    reach = json.loads((src / 'reach.json').read_text())
    write_csv(
        out / 'reach.csv',
        [
            {
                'filter': name,
                'window': w,
                'layers': layers,
                'events': len(record['event_ids']),
                'target_hits': v['target_hits'],
                'mean': round(v['mean'], 6),
                'median': round(v['median'], 6),
                'whole_track_fraction': round(v['whole_track_fraction'], 6),
            }
            for name, record in reach['filters'].items()
            for layers, key in ((1, 'one_layer'), (12, 'twelve_layers'))
            for w, v in record[key].items()
        ],
    )
    checksums(out, [src / 'data.json', src / 'filter_data.json', src / 'reach.json'])


LOGGED_RUNS = (
    'pl_eg_pu200_bg2_s42',
    'pl_eg_pu200_ext84k',
    'pl_fg_pu200_bg2_s42',
    'pl_fg_pu200_ext84k',
    'pl_fg_pu200_ft_edgefilter',
    'pl_va_pu200_bg2_s42',
    'pl_va_pu200_bg2_s42_w2048',
    'pl_va_pu200_w2048_ft_published',
    'pl_eg_pu200_dynknn_s42',
    'pl_eg_pu200_dynknn_ft63k84k',
)


def training_cost(root, out):
    """Logged step_seconds of the PU200 trainings (rank 0, every 50th update) and the ledger GPU-hours of the
    window-2048 checkpoint."""
    runs = root / 'runs/post-lock/runs'
    rows, sources = [], []
    for run in LOGGED_RUNS:
        path = runs / run / 'metrics.jsonl'
        sources.append(path)
        seen = {}
        for line in path.read_text().splitlines():
            if line.strip():
                row = json.loads(line)
                if 'step_seconds' in row:
                    seen.setdefault(int(row['step']), row['step_seconds'])  # first record of a restarted step
        rows += [{'run': run, 'step': s, 'step_seconds': round(v, 6)} for s, v in sorted(seen.items())]
    write_csv(out / 'logged-step-seconds.csv', rows)
    # Job lists of the three segments of the window-2048 checkpoint, as selected by w2048_84k_gpuh.py (PR #81 list
    # for the window-512 parent, the plan's windows for the other two); the allocation seconds come from the ledger.
    receipt = root / 'reports/paper-sprint-2026-11-24/remaining84k/w2048_84k_gpuh.json'
    script = receipt.with_suffix('.py')
    ledger_path = root / 'gpu_budget.json'
    parent = re.search(r"PARENT_JOBS = \((.*?)\)\.split\(\)", script.read_text(), re.S).group(1)
    segments = {'parent_0_49000': re.findall(r'\d{8}', parent)}
    selected = json.loads(receipt.read_text())
    for key in ('w2048_49000_63000', 'ft_published_63000_84000'):
        segments[key] = selected[key]['jobs']
    ledger = {e.get('job_id'): e for e in json.loads(ledger_path.read_text())['jobs']}
    jobs, entries = [], []
    for segment, ids in segments.items():
        for job in ids:
            entry = ledger[job]
            entries.append(entry)
            if entry.get('accounting') != 'sacct' or entry.get('slurm_state') != 'COMPLETED':
                raise ValueError(f'Ledger entry {job} is not a completed sacct record')
            jobs.append(
                {
                    'segment': segment,
                    'job_id': job,
                    'name': entry['name'],
                    'allocated_gpus': entry['allocated_gpu_count'],
                    'allocation_seconds': entry['allocation_seconds'],
                }
            )
    if len(segments['parent_0_49000']) != selected['parent_0_49000']['jobs']:
        raise ValueError('Parent job list differs from the receipt')
    write_csv(out / 'w2048-84k-ledger-jobs.csv', jobs)
    digest = hashlib.sha256(json.dumps(entries, sort_keys=True).encode()).hexdigest()
    checksums(
        out,
        [*sources, receipt, script],
        records={identity(ledger_path): {'selected_entries': len(entries), 'entries_sha256': digest}},
    )


SWAPS = {
    'knn': 'learned kNN, as trained',
    'knn_diff': 'kNN, different-particle pairs only',
    'knn_same': 'kNN, same-particle pairs only',
    'knn_within_vol': 'kNN searched within the detector volume',
    'knn_within_layer': 'kNN searched within the detector layer',
    'knn_no10': 'kNN at layers 2 to 8 only (the layer-10 search skipped)',
    'plain25k_none': 'model without kNN',
}


def dynknn(root, out, scratch):
    """Cost (training step, compiled inference) and the hidden-state kNN inspection of EdgeGeo + dynamic kNN."""
    cost = root / 'reports/dynknn-cost'
    bench = [json.loads(x) for x in (cost / 'bench.jsonl').read_text().splitlines() if x.strip()]
    rows = [
        {
            'config': r['label'],
            'mode': r['mode'],
            'event_id': e['event_id'],
            'hits': e['hits'],
            'seconds': round(e['step'] if r['mode'] == 'train' else e['model'], 6),
            'peak_gb': round(e['peak_gb'], 6),
        }
        for r in bench
        for e in r.get('per_event', [])
    ]
    write_csv(out / 'cost-steps.csv', rows)
    latency, sources = {}, [cost / 'bench.jsonl']
    for path in sorted((cost / 'latency').glob('*.json')):
        record = json.loads(path.read_text())
        sources.append(path)
        prov = record['provenance']
        latency[path.stem] = {
            'summary_ms': record['summary'],
            'compilation_observed': record['compilation_observed'],
            'gpu': record['config']['gpu'],
            'torch': record['config']['torch'],
            'checkpoint': prov['checkpoint'],
            'checkpoint_sha256': prov['checkpoint_sha256'],
            'blocks': prov['blocks'],
            'decoder_masks': prov['decoder_masks'],
            'event_medians_ms': {str(e['event_id']): round(e['median_ms'], 4) for e in record['events']},
        }
    write_json(out / 'cost-latency.json', latency)
    import polars as pl

    physics = root / 'reports/dynknn-physics'
    data = physics / 'data/br25k'
    comp = pl.read_parquet(data / 'composition.parquet')
    gaps = pl.read_parquet(data / 'gaps.parquet').filter(pl.col('target'))
    rules = pl.read_parquet(data / 'rules.parquet')
    first_rule = rules['rule'][0]
    mm = rules.filter(pl.col('rule') == first_rule)
    bins = ['<0.5', '0.5-1', '1-2', '2-5', '5-10', '>10']
    inference = json.loads((physics / 'data/knn_inference.json').read_text())
    pairs = {
        'events': comp['event'].n_unique(),
        'event_ids': inference['event_ids'],
        'checkpoint': inference['checkpoint'],
        'layers': {},
    }
    for layer in sorted(comp['layer'].unique().to_list()):
        c = comp.filter(pl.col('layer') == layer)
        g = gaps.filter(pl.col('layer') == layer)
        pairs['layers'][str(layer)] = {
            'pairs': int(c['n'].sum()),
            'same_particle': int(c.filter(pl.col('same'))['n'].sum()),
            'same_target_particle': int(c.filter(pl.col('same') & (pl.col('targets') == 2))['n'].sum()),
            'target_pairs_by_raw_hit_distance': {
                str(k): int(g.filter(pl.col('raw_gap') == k)['n'].sum())
                for k in sorted(g['raw_gap'].unique().to_list())
            },
        }
    # Cross-check only: the static-rule analysis counted the same quantity on 48 of the events.
    pairs['module_map_consecutive_target_hits_rules_subset'] = {
        'events': mm['event'].n_unique(),
        'by_truth_pt': {
            b: {'pairs': int(mm[f'cons_{b}'].sum()), 'joined': int(mm[f'cons_mm_{b}'].sum())} for b in bins
        },
    }
    swaps = {}
    for tag, label in SWAPS.items():
        path = physics / 'results' / f'{tag}.json'
        record = json.loads(path.read_text())
        sources.append(path)
        swaps[tag] = {
            'label': label,
            'events': record['events'],
            **{
                k: {'accepted': record[k]['accepted'], 'total': record[k]['total']}
                for k in ('technical/tight/efficiency', 'technical/vl/fake_rate')
            },
        }
    write_json(out / 'knn-swaps.json', swaps)
    # Pairwise comparisons of a search restricted to one detector volume (or layer) relative to the dense search,
    # from the kept-hit volume/layer ids of the same 117 events (side tables of the inspection, gpu_run.py keys).
    # The same side tables give, for every event, the consecutive kept hits of target particles (kept-hit order
    # `kord` along each particle) and how many of these pairs are module-map edges.
    import numpy as np

    counts, consecutive, side_files = {}, [0, 0], []
    for path in sorted(glob.glob(str(scratch / 'dynknn-physics/side/event*.npz'))):
        side_files.append(path)
        side = np.load(path)
        vol, layer = side['vol'].astype(np.int64), side['layer'].astype(np.int64)
        _, per_volume = np.unique(vol, return_counts=True)
        _, per_layer = np.unique(vol * 100 + layer, return_counts=True)
        counts[Path(path).stem.removeprefix('event')] = {
            'hits': int(len(vol)),
            'volume_hits': per_volume.tolist(),
            'layer_hits': per_layer.tolist(),
        }
        hits = np.flatnonzero(side['target'])
        hits = hits[np.lexsort((side['kord'][hits], side['pidx'][hits]))]
        same = side['pidx'][hits[1:]] == side['pidx'][hits[:-1]]
        a, b = hits[:-1][same], hits[1:][same]
        n = len(vol)
        edges = set((side['mm'][0].astype(np.int64) * n + side['mm'][1]).tolist())
        edges |= set((side['mm'][1].astype(np.int64) * n + side['mm'][0]).tolist())
        consecutive[0] += len(a)
        consecutive[1] += int(sum(x in edges for x in (a.astype(np.int64) * n + b).tolist()))
    pairs['module_map_consecutive_target_hits'] = {
        'events': len(counts),
        'pairs': consecutive[0],
        'joined': consecutive[1],
    }
    write_json(out / 'knn-pairs.json', pairs)
    if sorted(map(int, counts)) != sorted(inference['event_ids']):
        raise ValueError('Side tables do not cover the inspection events')
    write_json(out / 'knn-search-blocks.json', counts)
    sources += [
        data / 'composition.parquet',
        data / 'gaps.parquet',
        data / 'rules.parquet',
        physics / 'data/knn_inference.json',
        *side_files,
    ]
    checksums(out, sources)


def gpu_profile(root, out, scratch):
    """nsys kernel summary of the GNN (hidden 128) on one A100, bf16 autocast and TF32, plus the suite medians."""
    lat = scratch / 'paper-latency-a100'
    import sqlite3

    record = {'gpu': 'NVIDIA A100-SXM4-80GB', 'events': [], 'modes': {}}
    for line in (lat / 'prof/counts.txt').read_text().splitlines():
        if line.startswith('event '):
            parts = line.split()
            record['events'].append({'event_id': int(parts[1]), 'nodes': int(parts[3]), 'edges': int(parts[5])})
    sources = [lat / 'prof/counts.txt']
    for mode in ('bf16', 'tf32'):
        path = lat / f'prof/kern_{mode}_cuda_gpu_kern_sum.csv'
        sources.append(path)
        with open(path) as stream:
            kernels = [
                {'name': r['Name'], 'total_ns': int(float(r['Total Time (ns)'])), 'instances': int(r['Instances'])}
                for r in csv.DictReader(stream)
            ]
        suite = lat / f'diag/gnn-20261123T063749Z/{mode}/result.json'
        sources.append(suite)
        result = json.loads(suite.read_text())
        # One NVTX range per measured forward, named after the event's hit count (six events, three forwards each).
        capture = lat / f'prof/nsys_{mode}.sqlite'
        sources.append(capture)
        with sqlite3.connect(f'file:{capture}?mode=ro', uri=True) as con:
            ranges = con.execute(
                "select text, count(*) from NVTX_EVENTS where text like 'event%' group by text"
            ).fetchall()
        if sorted(int(t.removeprefix('event')) for t, _ in ranges) != sorted(e['nodes'] for e in record['events']):
            raise ValueError(f'{mode}: NVTX ranges do not match the profiled events')
        record['modes'][mode] = {
            'measured_forwards': sum(n for _, n in ranges),
            'kernels': kernels,
            'suite_summary_ms': result['summary'],
            'suite_events': len(result['events']),
            'autocast_dtype': result['config'].get('autocast_dtype'),
        }
    write_json(out / 'gnn-a100-profile.json', record)
    checksums(out, sources)


def shared_hits(root, out, repo):
    """Hits in more than one track among the released CKF tracks (ColliderML reco/tracks) of the paper cohorts."""
    import polars as pl

    sys_path = repo / 'packages/tracking_core/src'
    import sys

    sys.path.insert(0, str(sys_path))
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from figscripts.utils.report_data import load_snapshot

    detailed = RESULTS / 'pattern-recognition/detailed-pu200.json.zst'
    paper1000 = root / 'runs/highpt-sprint/data/paper_event_ids.json'
    cohorts = {
        'detailed': [int(e) for e in load_snapshot(detailed)['events']],
        'paper1000': [int(e) for e in json.loads(paper1000.read_text())['event_ids']],
    }
    wanted = set().union(*map(set, cohorts.values()))
    per_event, sources = {}, []
    for path in sorted(CKF_TRACKS.glob('*.parquet')):
        first, last = (int(x) for x in path.stem.split('events')[1].split('-'))
        ids = [e for e in wanted if first <= e <= last]
        if not ids:
            continue
        table = pl.read_parquet(path, columns=['event_id', 'track_id', 'hit_ids']).filter(pl.col('event_id').is_in(ids))
        pairs = (
            table.explode(['track_id', 'hit_ids'])
            .explode('hit_ids')
            .rename({'track_id': 'track', 'hit_ids': 'hit_id'})
            .select(['event_id', 'hit_id', 'track'])
            .unique()
        )
        per_hit = pairs.group_by(['event_id', 'hit_id']).agg(pl.len().alias('n'))
        shared = per_hit.filter(pl.col('n') > 1)
        tagged = pairs.join(
            shared.select(['event_id', 'hit_id']).with_columns(pl.lit(True).alias('s')),
            on=['event_id', 'hit_id'],
            how='left',
        )
        tracks = tagged.group_by(['event_id', 'track']).agg(pl.col('s').is_not_null().any().alias('has'))
        hits = per_hit.group_by('event_id').agg(
            pl.len().alias('hits'),
            (pl.col('n') > 1).sum().alias('shared'),
            pl.col('n').filter(pl.col('n') > 1).sum().alias('shared_slots'),
        )
        tr = tracks.group_by('event_id').agg(pl.len().alias('tracks'), pl.col('has').sum().alias('with_shared'))
        for r in hits.join(tr, on='event_id').iter_rows(named=True):
            per_event[r['event_id']] = [r['hits'], r['shared'], r['shared_slots'] or 0, r['tracks'], r['with_shared']]
        sources.append(path)
    record = {
        'source': str(CKF_TRACKS),
        'definition': 'A shared hit is a hit on more than one track; columns per '
        'event: hits on tracks, shared hits, track slots of the shared hits, tracks, tracks with a shared hit.',
        'columns': ['hits_on_tracks', 'shared_hits', 'shared_hit_track_slots', 'tracks', 'tracks_with_shared_hit'],
        'files_read': len(sources),
        'cohorts': {},
    }
    for name, ids in cohorts.items():
        missing = [e for e in ids if e not in per_event]
        if missing:
            raise ValueError(f'{name}: {len(missing)} events without CKF tracks')
        record['cohorts'][name] = {str(e): per_event[e] for e in ids}
    write_json(out / 'ckf-shared-hits.json', record, indent=None)
    checksums(out, [detailed, paper1000], sized=sources)


def neighbourhoods(root, out):
    """Record of Fig. neighbourhoods (written by figscripts/figures/neighbourhoods.py) and its four plans."""
    record_path = root / 'paper-overleaf-20261030/fig/neighbourhoods.json'
    record = json.loads(record_path.read_text())
    sources = [record_path]
    for key, plan in record['plans'].items():
        shutil.copyfile(plan, out / f'plan-{key}.json')
        sources.append(Path(plan))
    shutil.copyfile(record_path, out / 'neighbourhoods.json')
    checksums(out, sources)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    topics = ['window-cost', 'training-cost', 'dynknn', 'gpu-profile', 'shared-hits', 'neighbourhoods']
    parser.add_argument('topic', choices=[*topics, 'all'])
    parser.add_argument('--root', type=Path, default=ROOT)
    parser.add_argument('--scratch', type=Path, default=SCRATCH)
    parser.add_argument('--output', type=Path, default=RESULTS)
    args = parser.parse_args()
    repo = Path(__file__).resolve().parents[1]
    run = {
        'window-cost': lambda out: window_cost(args.root, out),
        'training-cost': lambda out: training_cost(args.root, out),
        'dynknn': lambda out: dynknn(args.root, out, args.scratch),
        'gpu-profile': lambda out: gpu_profile(args.root, out, args.scratch),
        'shared-hits': lambda out: shared_hits(args.root, out, repo),
        'neighbourhoods': lambda out: neighbourhoods(args.root, out),
    }
    for topic in topics if args.topic == 'all' else [args.topic]:
        out = args.output / topic
        out.mkdir(parents=True, exist_ok=True)
        run[topic](out)
        print('wrote', out)


if __name__ == '__main__':
    main()
