"""Per-event truth track parameters of every cached target (plan key `param_sidecars` of the PU0 plans with the
decoder-free token head: the TrackFormers- and AlphaHits-inspired trackers and their Refiner runs).

Same layout and lookup as pilot.data.pt_sidecars (built from the unfiltered cache, so any filtered cache of the level
finds its targets by particle_id): <out>/event<id>.pt = {event_id, particle_id (int64, sorted), parameters (float32
[T, 5])} with parameters = (q/pT [1/GeV], sin phi0, cos phi0, eta, z0 / 100 mm); phi0 is the momentum azimuth at
production and z0 the truth perigee z0 (production vertex z where the perigee value is missing).

  python -m ml_tracking.experiments.colliderml.pilot.data.param_sidecars --cache <unfiltered cache.json> --out <dir>
      [--slice k --slices n]
  python -m ml_tracking.experiments.colliderml.pilot.data.param_sidecars --cache <unfiltered cache.json> --out <dir>
      --consolidate <file.pt>

--consolidate writes one file {event_id: {particle_id, parameters}} for every train and validation event (per-event
files under --out are reused where present, the rest computed in memory); the PU0 plans name such a file
(`$DATA_ROOT/prepared/pu0-newcuts-v1/param-sidecars.pt`). attach() accepts either the directory or the consolidated
file.
"""

import argparse
import json
from pathlib import Path

import torch

COLUMNS = ['event_id', 'particle_id', 'charge', 'px', 'py', 'pz', 'perigee_z0', 'vz']


def sidecar_for(cache_path, source_dir):
    import numpy as np
    import polars as pl

    _, targets = torch.load(cache_path, weights_only=True, mmap=True)
    event_id = int(targets['event_id'].reshape(-1)[0])
    particles = pl.read_parquet(Path(source_dir) / 'particles.parquet', columns=COLUMNS)
    if particles['event_id'].to_list() != [event_id]:
        raise ValueError(f'{source_dir}: particles belong to another event.')
    particles = particles.explode(COLUMNS[1:])
    valid = targets['particle_valid'][0]
    ids64 = np.sort(targets['particle_id'][0][valid].numpy())
    ids = ids64.astype(np.uint64)
    table = (
        pl.DataFrame({'particle_id': ids, 'order': np.arange(len(ids))})
        .join(particles, on='particle_id', how='left')
        .sort('order')
    )
    if table['px'].null_count() or len(table) != len(ids):
        raise ValueError(f'{source_dir}: cached target IDs missing from (or duplicated in) particles.parquet.')
    q, px, py, pz, z0, vz = (
        table[c].to_numpy().astype(np.float64) for c in ('charge', 'px', 'py', 'pz', 'perigee_z0', 'vz')
    )
    z0 = np.where(np.isfinite(z0), z0, vz)  # perigee z0 is missing for a few particles: production z instead
    pt = np.sqrt(px * px + py * py)
    phi = np.arctan2(py, px)
    eta = np.arcsinh(pz / np.maximum(pt, 1e-12))
    parameters = np.stack([q / np.maximum(pt, 1e-12), np.sin(phi), np.cos(phi), eta, z0 / 100.0], axis=1)
    return {
        'event_id': event_id,
        'particle_id': torch.from_numpy(ids64.astype(np.int64)),
        'parameters': torch.from_numpy(parameters).float(),
    }


def lookup(side, particle_ids):
    """[len(particle_ids), 5] parameters of `particle_ids` (int64 tensor); raises if any is missing."""
    known = side['particle_id']
    index = torch.searchsorted(known, particle_ids).clamp(max=max(len(known) - 1, 0))
    if not len(known) or not torch.equal(known[index], particle_ids):
        raise ValueError(f"Parameter sidecar of event {side['event_id']} lacks cached targets.")
    return side['parameters'][index]


_CONSOLIDATED = {}


def side_of(source, event_id):
    source = Path(source)
    if source.is_file():
        if str(source) not in _CONSOLIDATED:
            _CONSOLIDATED[str(source)] = torch.load(source, weights_only=True)
        return {'event_id': event_id, **_CONSOLIDATED[str(source)][event_id]}
    return torch.load(source / f'event{event_id}.pt', weights_only=True)


def attach(targets, source):
    """targets with particle_parameters [1, queries, 5] (zeros on padding slots)."""
    valid = targets['particle_valid'][0]
    event_id = int(targets['event_id'].reshape(-1)[0])
    side = side_of(source, event_id)
    parameters = torch.zeros((1, valid.shape[0], 5))
    parameters[0, valid] = lookup(side, targets['particle_id'][0][valid])
    return {**targets, 'particle_parameters': parameters}


def build(cache_path, out, part, parts):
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


def consolidate(cache_path, out, target):
    cache = json.loads(Path(cache_path).read_text())
    manifest = json.loads(Path(cache['config']['manifest']).read_text())
    sources = {int(e['event_id']): str(Path(e['path']).parent) for split in manifest['splits'].values() for e in split}
    records, computed = {}, 0
    for entry in (e for split in ('train', 'validation') for e in cache['splits'][split]):
        event_id = int(entry['event_id'])
        existing = Path(out) / f'event{event_id}.pt'
        if existing.exists():
            record = torch.load(existing, weights_only=True)
        else:
            record = sidecar_for(entry['path'], sources[event_id])
            computed += 1
        if record['event_id'] != event_id:
            raise ValueError(f'Sidecar of {event_id} holds event {record["event_id"]}.')
        records[event_id] = {'particle_id': record['particle_id'], 'parameters': record['parameters']}
    temporary = Path(str(target) + '.tmp')
    torch.save(records, temporary)
    temporary.replace(target)
    print(json.dumps({'events': len(records), 'computed': computed, 'file': str(target)}), flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--cache', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--slice', type=int, default=0)
    parser.add_argument('--slices', type=int, default=1)
    parser.add_argument('--consolidate', type=Path, help='Write one consolidated file instead (see the module doc).')
    args = parser.parse_args(argv)
    if args.consolidate:
        consolidate(args.cache, args.out, args.consolidate)
    else:
        build(args.cache, args.out, args.slice, args.slices)


if __name__ == '__main__':
    main()
