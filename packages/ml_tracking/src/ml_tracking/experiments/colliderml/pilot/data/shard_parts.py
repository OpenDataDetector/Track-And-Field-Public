"""Build one split's vertex shards as independent parts (for CPU batch nodes), then merge them.

vertex_shards locks its output directory and caps workers at 4, so a node runs several bounded
vertex_shards processes on disjoint source-index ranges, each into its own part directory under
<level>/<split>-parts/. merge checks every source index 0..N-1 appears exactly once and writes
<level>/<split>/ready.json, which pileup_ladder consumes as if one process had built the split.

Usage:
  python -m ...pilot.data.shard_parts run --level <prepared/level> --split train --start 0 --stop 2500 --parts 12 --vertices 1000
  python -m ...pilot.data.shard_parts merge --level <prepared/level> --split train --count 10000
"""

import argparse
import json
import subprocess
from pathlib import Path

from .. import process


def part_ranges(start, stop, parts):
    size = -(-(stop - start) // parts)
    return [(a, min(a + size, stop)) for a in range(start, stop, size)]


def run(args):
    source = args.level / 'source.json'
    if not source.exists():
        raise ValueError('Write source.json first (pileup_ladder --sources-only).')
    running = []
    for a, b in part_ranges(args.start, args.stop, args.parts):
        directory = args.level / f'{args.split}-parts' / f'part-{a:05d}-{b:05d}'
        if (directory / 'ready.json').exists():
            continue
        directory.mkdir(parents=True, exist_ok=True)
        command = process.python(
            'data.vertex_shards',
            '--manifest',
            source,
            '--out',
            directory,
            '--start',
            a,
            '--stop',
            b,
            '--split',
            args.split,
            '--vertices',
            args.vertices,
            '--workers',
            args.workers,
        )
        log = (directory / 'build.log').open('a')
        running.append(
            (subprocess.Popen([str(c) for c in command], stdout=log, stderr=subprocess.STDOUT), log, directory)
        )
    failed = []
    for child, log, directory in running:
        if child.wait() != 0:
            failed.append(str(directory))
        log.close()
    if failed:
        raise RuntimeError(f'Shard parts failed: {failed}')


def merge(args):
    parts = sorted((args.level / f'{args.split}-parts').glob('part-*/ready.json'))
    events, plans = [], []
    for path in parts:
        ready = json.loads(path.read_text())
        events += ready['events']
        plans.append(ready['plan'])
    indices = sorted(row['source_index'] for row in events)
    if indices != list(range(args.count)):
        missing = sorted(set(range(args.count)) - set(indices))
        raise ValueError(
            f'{args.split}: {len(indices)} events from {len(parts)} parts; missing {missing[:10]}; duplicates or gaps.'
        )
    if (
        len({json.dumps({k: v for k, v in p.items() if k not in ('start', 'stop')}, sort_keys=True) for p in plans})
        != 1
    ):
        raise ValueError('Parts were built with different preparation plans.')
    events.sort(key=lambda row: row['source_index'])
    plan = {**plans[0], 'start': 0, 'stop': args.count, 'parts': [str(p.parent) for p in parts]}
    out = args.level / args.split
    out.mkdir(parents=True, exist_ok=True)
    (out / 'ready.json').write_text(json.dumps({'plan': plan, 'events': events}, indent=2) + '\n')
    print(json.dumps({'split': args.split, 'events': len(events), 'parts': len(parts)}))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest='operation', required=True)
    build = sub.add_parser('run')
    build.add_argument('--level', type=Path, required=True)
    build.add_argument('--split', choices=['train', 'validation'], required=True)
    build.add_argument('--start', type=int, required=True)
    build.add_argument('--stop', type=int, required=True)
    build.add_argument('--parts', type=int, required=True)
    build.add_argument('--workers', type=int, default=4)
    build.add_argument('--vertices', type=int, required=True)
    combine = sub.add_parser('merge')
    combine.add_argument('--level', type=Path, required=True)
    combine.add_argument('--split', choices=['train', 'validation'], required=True)
    combine.add_argument('--count', type=int, required=True)
    args = parser.parse_args()
    run(args) if args.operation == 'run' else merge(args)


if __name__ == '__main__':
    main()
