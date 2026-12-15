"""Prepare one synthesised-pileup ladder level on the pu5-fresh-v1 event cohorts.

Generalises data/pu5.py: ``--vertices N --name puK-fresh-v1`` keeps
primary vertices 1..N (hard scatter plus N-1 pileup collisions) for exactly the
10,000 training and 128 validation event ids recorded in the reference PU5
manifest, so every ladder level compares like with like. Produces

  <prepared>/<name>/{validation,train}/   vertex-subsampled raw shards
  <prepared>/<name>/raw/validation/       hits/particles fixture + truth oracle
  <prepared>/<name>/manifest.json         provenance, query capacity, per-event records
  <prepared>/<name>/unfiltered/           mltr-prepare-cache output (CPU)

and writes the exact GPU + CPU commands for the filtered cache (PU0 frozen
filter replay) into the manifest and ``filtered_cache_recipe.json`` without
launching them. Needs torch-geometric 2.7.0 importable for the pickled source graphs, e.g.

  mltr-prepare-ladder --vertices 11 --name pu10-fresh-v1 --detach
"""

import argparse
import json
import os
import socket
import statistics
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq
from tracking_core.schema import RunMeta, write_predictions

from .. import process
from ..paths import CALIBRATION, PREPARED, ROOT, digest

REFERENCE = PREPARED / 'pu5-fresh-v1/manifest.json'
COHORT = {'train': 10000, 'validation': 128}


def source_entries(rows):
    if any('source_index' in row for row in rows):
        if not all('source_index' in row for row in rows):
            raise ValueError('Mixed original and derived manifest entries.')
        rows = sorted(rows, key=lambda row: row['source_index'])
        if [row['source_index'] for row in rows] != list(range(len(rows))):
            raise ValueError('Source indices must be a contiguous range.')
    if len({row['event_id'] for row in rows}) != len(rows):
        raise ValueError('Duplicate source event IDs.')
    return [{'event_id': row['event_id'], 'path': row.get('source_graph', row.get('path'))} for row in rows]


def query_capacity(max_targets):
    """Same rule as data/pu5.py: max targets + 32 headroom, rounded up to 64, at least 256."""
    return max(256, ((max_targets + 32 + 63) // 64) * 64)


def runtime_versions():
    """Source graphs are pickled torch_geometric Data objects; record which copy unpickled them."""
    import torch
    import torch_geometric

    return {
        'torch': torch.__version__,
        'torch_geometric': torch_geometric.__version__,
        'torch_geometric_file': torch_geometric.__file__,
    }


def summarise(records, keys=('hits', 'edges', 'targets', 'kept_particles', 'source_vertices')):
    out = {}
    for key in keys:
        values = [row[key] for row in records if key in row]
        if values:
            out[key] = {
                'median': statistics.median(values),
                'max': max(values),
                'min': min(values),
                'mean': statistics.fmean(values),
            }
    return out


def filtered_recipe(name, out, queries, counts, minutes):
    filter_out = ROOT / 'runs/pileup-ladder-v1' / f'{name}-filter'
    gpu = process.pilot_python(
        'execution',
        '--out',
        ROOT / 'jobs' / f'replay-{name}-frozen-filter',
        '--phase',
        'filter',
        '--minutes',
        minutes,
        '--',
        'env',
        'TORCHINDUCTOR_COMPILE_THREADS=1',
        'python',
        '-m',
        process.module('data.filter_replay'),
        '--cache',
        out / 'unfiltered/cache.json',
        '--checkpoint',
        CALIBRATION / 'source_checkpoint.pt',
        '--frozen-calibration',
        CALIBRATION / 'calibration.json',
        '--out',
        filter_out,
    )
    cpu = process.pilot_python(
        'data.pilot_cache',
        '--manifest',
        out / 'manifest.json',
        '--out',
        out / 'filtered',
        '--queries',
        queries,
        '--train-events',
        counts['train'],
        '--validation-events',
        counts['validation'],
        '--filter-dir',
        filter_out / 'keep',
        '--sparse-masks',
    )
    return {
        'description': 'PU0 frozen filter (hs10000-expansion calibration-final) replayed at this pileup level, as pu5-fresh-v1/filtered was built',
        'frozen_calibration': str(CALIBRATION / 'calibration.json'),
        'frozen_calibration_sha256': digest(CALIBRATION / 'calibration.json'),
        'checkpoint_sha256': digest(CALIBRATION / 'source_checkpoint.pt'),
        'step1_gpu_export_keep_indices': {
            'command': gpu,
            'shell': ' '.join(gpu),
            'note': 'needs one GPU; mltr-local records the execution',
        },
        'step2_cpu_filtered_cache': {
            'command': cpu,
            'shell': ' '.join(cpu),
            'note': 'run after step 1 wrote <filter_out>/calibration.json; login node is fine',
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        '--vertices', type=int, required=True, help='Total primary vertices kept, hard scatter included (PU10 -> 11).'
    )
    parser.add_argument(
        '--name', required=True, help='Output directory name under --prepared-root, e.g. pu10-fresh-v1.'
    )
    parser.add_argument(
        '--reference', type=Path, default=REFERENCE, help='Manifest whose train/validation event ids are reused.'
    )
    parser.add_argument('--prepared-root', type=Path, default=PREPARED)
    parser.add_argument(
        '--workers', type=int, default=4, help='mltr-prepare-shards workers (login-node etiquette: <= 4).'
    )
    parser.add_argument(
        '--limit', type=int, help='Dry run: only the first N events of each split; manifest is marked dry_run.'
    )
    parser.add_argument(
        '--skip-cache', action='store_true', help='Stop after manifest.json; do not build the unfiltered cache.'
    )
    parser.add_argument(
        '--skip-filter-recipe',
        action='store_true',
        help='Prepare unfiltered inputs without requiring an existing filter checkpoint.',
    )
    parser.add_argument(
        '--filter-minutes',
        type=int,
        help='GPU minutes written into the filtered-cache recipe (default scales with vertices).',
    )
    parser.add_argument(
        '--sources-only',
        action='store_true',
        help='Write source.json and stop (shards are then built in parts on CPU nodes, see data.shard_parts).',
    )
    parser.add_argument('--detach', action='store_true')
    args = parser.parse_args()
    if args.vertices < 1 or not 1 <= args.workers <= 4:
        raise ValueError('Need at least one vertex (hard scatter) and 1..4 workers.')
    runtime_versions()  # fail before any work if torch_geometric is not importable
    out = args.prepared_root / args.name
    out.mkdir(parents=True, exist_ok=True)
    if args.detach:
        command = [
            sys.executable,
            '-m',
            __spec__.name,
            '--vertices',
            str(args.vertices),
            '--name',
            args.name,
            '--reference',
            str(args.reference),
            '--prepared-root',
            str(args.prepared_root),
            '--workers',
            str(args.workers),
        ]
        if args.limit:
            command += ['--limit', str(args.limit)]
        if args.skip_cache:
            command.append('--skip-cache')
        if args.skip_filter_recipe:
            command.append('--skip-filter-recipe')
        if args.filter_minutes:
            command += ['--filter-minutes', str(args.filter_minutes)]
        controller = process.detach(command, out / 'controller.log')
        print(json.dumps({'pid': controller.pid, 'host': socket.gethostname(), 'out': str(out)}))
        return
    lock = process.exclusive_lock(out / '.lock')  # noqa: F841

    reference = json.loads(args.reference.read_text())
    origin = {'splits': {}}
    counts = {}
    for split in ('train', 'validation'):
        rows = source_entries(reference['splits'][split])
        if args.limit:
            rows = rows[: args.limit]
        elif len(rows) != COHORT[split]:
            raise ValueError(f'Reference {split} split has {len(rows)} events; expected {COHORT[split]}.')
        origin['splits'][split] = rows
        counts[split] = len(rows)
    source_path = out / 'source.json'
    if source_path.exists() and json.loads(source_path.read_text()) != origin:
        raise ValueError('Source event selection changed; refusing to mix cohorts in one output directory.')
    source_path.write_text(json.dumps(origin, indent=2) + '\n')
    if args.sources_only:
        print(json.dumps({'source': str(source_path), 'counts': counts}))
        return
    if not args.limit:
        sibling = args.reference.parent / 'source.json'
        if sibling.exists() and json.loads(sibling.read_text()) != origin:
            raise ValueError('Reference source.json disagrees with the reference manifest event cohort.')

    pileup = args.vertices - 1
    state = {
        'pid': os.getpid(),
        'host': socket.gethostname(),
        'target_vertices': args.vertices,
        'pileup_collisions': pileup,
        'name': args.name,
        'reference': str(args.reference),
        'workers': args.workers,
        'dry_run': bool(args.limit),
        'counts': counts,
        'started_at_utc': datetime.now(UTC).isoformat(),
        'timings_seconds': {},
    }

    def record(stage, **extra):
        state.update(stage=stage, updated_at_utc=datetime.now(UTC).isoformat(), **extra)
        temporary = out / 'pipeline.tmp'
        temporary.write_text(json.dumps(state, indent=2) + '\n')
        temporary.replace(out / 'pipeline.json')

    def timed(stage, function):
        started = time.monotonic()
        record(stage)
        result = function()
        state['timings_seconds'][stage] = round(time.monotonic() - started, 1)
        record(stage + '_done')
        return result

    try:
        ready = {}
        for split in ('validation', 'train'):
            directory = out / split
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
                    counts[split],
                    '--split',
                    split,
                    '--vertices',
                    args.vertices,
                    '--workers',
                    args.workers,
                )
                state['command_' + split] = command

                def shards(command=command, split=split):
                    with (out / (split + '.log')).open('a') as log:
                        subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)

                timed('preparing_' + split, shards)
            ready[split] = json.loads((directory / 'ready.json').read_text())['events']
            if [row['event_id'] for row in ready[split]] != [row['event_id'] for row in origin['splits'][split]]:
                raise ValueError(f'{split} ready.json event order differs from the reference cohort.')

        def assemble():
            raw = out / 'raw/validation'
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
                ids, hit_counts = np.unique(hp, return_counts=True)
                selected = np.sort(pid[(pt >= 1) & (np.abs(eta) <= 3) & np.isin(pid, ids[hit_counts >= 5])])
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
                    run_id=f'pu{pileup}-truth-oracle',
                    implementation='diagnostic:truth_oracle',
                    config={'target_vertices': args.vertices, 'pileup_collisions': pileup},
                    wrote_at=datetime.now(UTC).isoformat(),
                ),
            )
            return raw

        raw = timed('assemble_raw_validation', assemble)

        maximum = max(row['targets'] for entries in ready.values() for row in entries)
        queries = query_capacity(maximum)
        # pu5-fresh-v1 (6 vertices, ~10k hits/event) replayed in a 20-minute allocation; scale the ceiling with vertices.
        minutes = args.filter_minutes or max(60, 4 * args.vertices)
        recipe = None if args.skip_filter_recipe else filtered_recipe(args.name, out, queries, counts, minutes)
        manifest = {
            'scope': 'vertex_subsampled_events',
            'target_vertices': args.vertices,
            'pileup_vertices_kept': pileup,
            'pileup_level': f'PU{pileup}',
            'selection': f'Primary vertices 1..{args.vertices}, hard scatter plus {pileup} pileup collisions; all descendants and detector hits',
            'detector': 'full',
            'dry_run': bool(args.limit),
            'source_manifest': reference.get('source_manifest'),
            'source_sha256': reference.get('source_sha256'),
            'reference_manifest': str(args.reference),
            'reference_sha256': digest(args.reference),
            'event_cohort': f'identical train/validation event ids and order to {args.reference.parent.name}'
            + (f' (first {args.limit} of each split)' if args.limit else ''),
            'preparation': {
                'module': __spec__.name,
                'script': __file__,
                'script_sha256': digest(__file__),
                'vertex_shards_script_sha256': digest(process.source('data.vertex_shards')),
                'host': state['host'],
                'pid': state['pid'],
                'workers': args.workers,
                'python': sys.executable,
                'pythonpath': os.environ.get('PYTHONPATH', ''),
                'torch_geometric': runtime_versions(),
                'started_at_utc': state['started_at_utc'],
                'timings_seconds': dict(state['timings_seconds']),
            },
            'raw_validation': str(raw),
            'queries': queries,
            'max_targets': maximum,
            'query_capacity_rule': 'max(256, ceil64(max_targets + 32)) as in data/pu5.py',
            'summary': {split: summarise(entries) for split, entries in ready.items()},
            'filtered_cache_recipe': recipe,
            'splits': {**ready, 'test': [], 'diagnostic': []},
        }
        (out / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
        (out / 'filtered_cache_recipe.json').write_text(json.dumps(recipe, indent=2) + '\n')
        record('manifest_written', queries=queries, max_targets=maximum, summary=manifest['summary'])
        if args.skip_cache:
            record('complete_without_cache')
            return

        def cache():
            command = process.pilot_python(
                'data.pilot_cache',
                '--manifest',
                out / 'manifest.json',
                '--out',
                out / 'unfiltered',
                '--queries',
                queries,
                '--train-events',
                counts['train'],
                '--validation-events',
                counts['validation'],
                '--sparse-masks',
            )
            state['command_unfiltered_cache'] = command
            with (out / 'unfiltered-cache.log').open('a') as log:
                subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)

        if not (out / 'unfiltered/cache.json').exists():
            timed('preparing_unfiltered_cache', cache)
        record('complete', queries=queries, max_targets=maximum)
    except Exception as error:
        record('failed', error=str(error))
        raise


if __name__ == '__main__':
    main()
