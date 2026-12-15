"""Truth pT of every cached training target, for the pT-weighted mask loss (plan keys `pt_sidecars` and
`switches.target_weights`).

The weights need the truth pT of each cached target. The target list of a filtered cache depends on the hit filter
(targets without kept hits drop out), but a particle's pT does not, so a sidecar holds every target of the UNFILTERED
cache (a superset, sorted by particle_id) and every filtered cache built from the same manifest looks its targets up
by particle_id (`lookup_pt` raises if one is missing). The pT is sqrt(px^2 + py^2) of the ColliderML truth particle,
read from the particles.parquet that mltr-prepare-shards writes next to each event's graph.

    mltr-prepare-pt-sidecars --cache <unfiltered cache.json> --out <dir> [--slice k --slices n]

Output: <out>/event<id>.pt = {event_id, particle_id (int64, sorted), pt (float32, GeV)}; the plan's `pt_sidecars`
names <out>.
"""

import argparse
import json
from pathlib import Path

import torch


def sidecar_for(cache_path, source_dir):
    """Sidecar record of one cached event from its cache entry and the directory holding particles.parquet."""
    import numpy as np
    import polars as pl

    _, targets = torch.load(cache_path, weights_only=True, mmap=True)
    event_id = int(targets['event_id'].reshape(-1)[0])
    particles = pl.read_parquet(Path(source_dir) / 'particles.parquet', columns=['event_id', 'particle_id', 'px', 'py'])
    if particles['event_id'].to_list() != [event_id]:
        raise ValueError(f'{source_dir}: particles belong to another event.')
    particles = particles.explode(['particle_id', 'px', 'py'])
    valid = targets['particle_valid'][0]
    ids64 = np.sort(targets['particle_id'][0][valid].numpy())  # sorted as int64, the lookup's order
    ids = ids64.astype(np.uint64)
    table = (
        pl.DataFrame({'particle_id': ids, 'order': np.arange(len(ids))})
        .join(particles, on='particle_id', how='left')
        .sort('order')
    )
    if table['px'].null_count() or len(table) != len(ids):
        raise ValueError(f'{source_dir}: cached target IDs missing from (or duplicated in) particles.parquet.')
    px, py = (table[c].to_numpy().astype(np.float64) for c in ('px', 'py'))
    return {
        'event_id': event_id,
        'particle_id': torch.from_numpy(ids64.astype(np.int64)),
        'pt': torch.from_numpy(np.sqrt(px * px + py * py)).float(),
    }


def lookup_pt(side, particle_ids):
    """pT of `particle_ids` (int64 tensor) from a sidecar; raises if any is missing."""
    known = side['particle_id']
    index = torch.searchsorted(known, particle_ids).clamp(max=max(len(known) - 1, 0))
    if not len(known) or not torch.equal(known[index], particle_ids):
        raise ValueError(f"pT sidecar of event {side['event_id']} lacks cached targets.")
    return side['pt'][index]


def event_pt(directory, targets):
    """pT of the valid targets of one cached event, in target order, from the sidecars in `directory`."""
    event_id = int(targets['event_id'].reshape(-1)[0])
    side = torch.load(Path(directory) / f'event{event_id}.pt', weights_only=True)
    valid = targets['particle_valid'][0]
    return lookup_pt(side, targets['particle_id'][0][valid])


def build(cache_path, out, part=0, parts=1):
    """Write the sidecars of every train and validation event of an unfiltered cache (one slice of them)."""
    cache = json.loads(Path(cache_path).read_text())
    manifest = json.loads(Path(cache['config']['manifest']).read_text())
    sources = {int(e['event_id']): str(Path(e['path']).parent) for split in manifest['splits'].values() for e in split}
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    written = 0
    entries = [e for split in ('train', 'validation') for e in cache['splits'][split]]
    for entry in entries[part::parts]:
        target = out / f"event{int(entry['event_id'])}.pt"
        if target.exists():
            continue
        record = sidecar_for(entry['path'], sources[int(entry['event_id'])])
        if record['event_id'] != int(entry['event_id']):
            raise ValueError(f"{entry['path']}: cache event {record['event_id']} != {entry['event_id']}.")
        temporary = target.with_suffix('.tmp')
        torch.save(record, temporary)
        temporary.replace(target)
        written += 1
    print(json.dumps({'slice': part, 'slices': parts, 'written': written}), flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--cache', type=Path, required=True, help='cache.json of the unfiltered cache')
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--slice', type=int, default=0)
    parser.add_argument('--slices', type=int, default=1)
    args = parser.parse_args(argv)
    build(args.cache, args.out, args.slice, args.slices)


if __name__ == '__main__':
    main()
