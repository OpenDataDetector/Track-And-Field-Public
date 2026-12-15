"""Prepare10k common PU5 events from full graphs, preserving the previous event identities."""

import argparse
import json
import os
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq
from tracking_core.schema import RunMeta, write_predictions

from .. import process
from ..paths import digest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        '--source', type=Path, required=True, help='Existing HS10k manifest with full source-graph paths.'
    )
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--detach', action='store_true')
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.detach:
        controller = process.detach(
            [sys.executable, '-m', __spec__.name, '--source', str(args.source), '--out', str(args.out)],
            args.out / 'controller.log',
        )
        print(json.dumps({'pid': controller.pid, 'out': str(args.out)}))
        return
    lock = process.exclusive_lock(args.out / '.lock')  # noqa: F841
    source = json.loads(args.source.read_text())
    origin = {'splits': {}}
    for split in ('train', 'validation'):
        origin['splits'][split] = [
            {'event_id': row['event_id'], 'path': row['source_graph']} for row in source['splits'][split]
        ]
    if len(origin['splits']['train']) != 10000 or len(origin['splits']['validation']) != 128:
        raise ValueError('Preserve the10k/128 event cohorts.')
    source_path = args.out / 'source.json'
    if source_path.exists() and json.loads(source_path.read_text()) != origin:
        raise ValueError('Source event selection changed.')
    source_path.write_text(json.dumps(origin, indent=2) + '\n')
    state = {'pid': os.getpid(), 'target_vertices': 6, 'pileup_collisions': 5, 'source': str(args.source)}

    def record(stage, **extra):
        state.update(stage=stage, updated_at_utc=datetime.now(UTC).isoformat(), **extra)
        temporary = args.out / 'pipeline.tmp'
        temporary.write_text(json.dumps(state, indent=2) + '\n')
        temporary.replace(args.out / 'pipeline.json')

    try:
        ready = {}
        for split in ('validation', 'train'):
            directory = args.out / split
            if not (directory / 'ready.json').exists():
                command = process.python(
                    'data.vertex_shards',
                    '--manifest',
                    source_path,
                    '--out',
                    directory,
                    '--start',
                    0,
                    '--stop',
                    len(origin['splits'][split]),
                    '--split',
                    split,
                    '--vertices',
                    6,
                    '--workers',
                    4,
                )
                record('preparing_' + split, command=command)
                with (args.out / (split + '.log')).open('a') as log:
                    subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)
            ready[split] = json.loads((directory / 'ready.json').read_text())['events']
        record('assemble_raw_validation')
        raw = args.out / 'raw/validation'
        tables = {'hits': [], 'particles': []}
        frames = []
        for entry in ready['validation']:
            directory = Path(entry['path']).parent
            hits = pl.read_parquet(directory / 'hits.parquet')
            particles = pl.read_parquet(directory / 'particles.parquet')
            tables['hits'].append(hits.to_arrow())
            tables['particles'].append(particles.drop('primary_ancestor_id').to_arrow())
            hp = hits['particle_id'].item().to_numpy()
            pid = particles['particle_id'].item().to_numpy()
            pt = np.hypot(particles['px'].item().to_numpy(), particles['py'].item().to_numpy())
            eta = np.arcsinh(particles['pz'].item().to_numpy() / np.maximum(pt, 1e-12))
            ids, counts = np.unique(hp, return_counts=True)
            selected = np.sort(pid[(pt >= 1) & (np.abs(eta) <= 3) & np.isin(pid, ids[counts >= 5])])
            keep = np.isin(hp, selected) & (hp != 0)
            labels = np.full(len(hp), -1, dtype=np.int64)
            labels[keep] = np.searchsorted(selected, hp[keep])
            frames.append(
                pl.DataFrame(
                    {
                        'event_id': np.full(len(hp), entry['event_id'], dtype=np.uint64),
                        'hit_id': np.arange(len(hp), dtype=np.uint64),
                        'predicted_track_id': labels,
                        'score': np.where(keep, 1.0, np.nan).astype(np.float32),
                    }
                )
            )
        for kind, values in tables.items():
            (raw / kind).mkdir(parents=True, exist_ok=True)
            pq.write_table(pa.concat_tables(values), raw / kind / 'events.parquet', compression='zstd')
        (raw / 'event_mapping.json').write_text(
            json.dumps(dict(enumerate(row['event_id'] for row in ready['validation'])), indent=2) + '\n'
        )
        write_predictions(
            pl.concat(frames),
            raw / 'oracle',
            RunMeta(
                run_id='pu5-truth-oracle',
                implementation='diagnostic:truth_oracle',
                config={'target_vertices': 6, 'pileup_collisions': 5},
                wrote_at=datetime.now(UTC).isoformat(),
            ),
        )
        maximum = max(row['targets'] for entries in ready.values() for row in entries)
        queries = max(256, ((maximum + 32 + 63) // 64) * 64)
        manifest = {
            'scope': 'vertex_subsampled_events',
            'target_vertices': 6,
            'pileup_vertices_kept': 5,
            'selection': 'Primary vertices1..6, hard scatter plus five pileup collisions; all descendants and detector hits',
            'detector': 'full',
            'source_manifest': str(args.source),
            'source_sha256': digest(args.source),
            'raw_validation': str(raw),
            'queries': queries,
            'max_targets': maximum,
            'splits': {**ready, 'test': [], 'diagnostic': []},
        }
        (args.out / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
        record('complete', queries=queries, max_targets=maximum)
    except Exception as error:
        record('failed', error=str(error))
        raise


if __name__ == '__main__':
    main()
