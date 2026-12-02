"""Extract only the three dataset-comparison paper panels from raw event arrays."""

import argparse
import hashlib
import json
import re
import zipfile
from pathlib import Path

import numpy as np
import zstandard

BINS = {'pt': np.geomspace(1e-4, 1e3, 85), 'hit_eta': np.linspace(-6, 6, 97),
        'vertex_r_linear': np.linspace(0, 1200, 241)}


def zip_events(archive):
    events = {}
    for name in archive.namelist():
        match = re.search(r'event(\d+)-(hits|truth|particles)\.csv$', name)
        if match:
            event, kind = int(match[1]), match[2]
            if kind in events.setdefault(event, {}):
                raise ValueError(f'Duplicate {event} {kind}')
            events[event][kind] = name
    if any(set(parts) != {'hits', 'truth', 'particles'} for parts in events.values()):
        raise ValueError('Incomplete event in ZIP')
    return dict(sorted(events.items()))


def match_ids(ids, requested):
    order = np.argsort(ids)
    sorted_ids = ids[order]
    if len(np.unique(ids)) != len(ids):
        raise ValueError('Duplicate IDs')
    index = np.searchsorted(sorted_ids, requested)
    if np.any(index >= len(ids)) or np.any(sorted_ids[index] != requested):
        raise ValueError('Requested IDs missing')
    return order[index]


def histogram(values, edges):
    values = np.asarray(values)
    finite = values[np.isfinite(values)]
    return {'counts': np.histogram(finite, edges)[0].tolist(),
            'underflow': int(np.sum(finite < edges[0])),
            'overflow': int(np.sum(finite > edges[-1])),
            'nonfinite': int(len(values) - len(finite))}


def signal_particles(pt, eta, radius, z):
    return (pt > 1) & (np.abs(eta) < 3) & (radius < 2) & (np.abs(z) < 200)


def trackml_event(archive, members):
    import polars as pl
    tables = {}
    for kind, name in members.items():
        with archive.open(name) as stream:
            tables[kind] = pl.read_csv(stream, schema_overrides={'particle_id': pl.UInt64})
    p = {c: tables['particles'][c].to_numpy() for c in tables['particles'].columns}
    h = {c: tables['hits'][c].to_numpy() for c in tables['hits'].columns}
    truth = tables['truth']
    index = match_ids(truth['hit_id'].to_numpy(), h['hit_id'])
    h['particle_id'] = truth['particle_id'].to_numpy()[index]
    p['charge'] = p.pop('q')
    return p, h


def parquet_event(reader, group):
    table = reader.read_row_group(group, use_threads=False)
    if len(table) != 1:
        raise ValueError('Expected exactly one event per Parquet row group')
    event = table['event_id'][0].as_py()
    arrays = {name: table[name].chunk(0).values.to_numpy(zero_copy_only=False)
              for name in table.column_names if name != 'event_id'}
    return event, arrays


def add_hist(output, name, values, bin_name):
    record = histogram(values, BINS[bin_name])
    if name not in output:
        output[name] = {'edges': BINS[bin_name].tolist(), **record}
    else:
        output[name]['counts'] = (np.array(output[name]['counts']) + record['counts']).tolist()
        for key in ('underflow', 'overflow', 'nonfinite'):
            output[name][key] += record[key]


def accumulate(p, h, histograms):
    associated = (h['particle_id'] != 0) & np.isin(h['particle_id'], p['particle_id'])
    index = match_ids(p['particle_id'], h['particle_id'][associated])
    nhits = np.bincount(index, minlength=len(p['particle_id']))
    pt = np.hypot(p['px'], p['py'])
    eta = np.arcsinh(np.divide(p['pz'], pt, out=np.full(len(pt), np.nan), where=pt > 0))
    radius = np.hypot(p['vx'], p['vy'])
    contributors = (p['charge'] != 0) & (nhits > 0)
    signal = signal_particles(pt, eta, radius, p['vz'])
    signal_hit = np.zeros(len(h['particle_id']), dtype=bool)
    signal_hit[associated] = signal[index]
    hit_r = np.hypot(h['x'], h['y'])
    hit_eta = np.arcsinh(np.divide(h['z'], hit_r, out=np.full(len(hit_r), np.nan), where=hit_r > 0))
    for key, values, bins in [('all_hits/hit_eta', hit_eta, 'hit_eta'),
                              ('signal_hits/hit_eta', hit_eta[signal_hit], 'hit_eta'),
                              ('charged_contributors/pt', pt[contributors], 'pt'),
                              ('charged_contributors/vertex_r_linear', radius[contributors], 'vertex_r_linear')]:
        add_hist(histograms, key, values, bins)
    return {'hits': len(hit_r), 'signal_hits': int(signal_hit.sum()),
            'charged_contributors': int(contributors.sum()),
            'unassigned_hits': int((h['particle_id'] == 0).sum()),
            'missing_particle_hits': int(((h['particle_id'] != 0) & ~associated).sum())}


def update_digest(digest, event, p, h):
    digest.update(str(event).encode())
    for table, columns in [(p, ('particle_id', 'charge', 'px', 'py', 'pz', 'vx', 'vy', 'vz')),
                           (h, ('particle_id', 'x', 'y', 'z'))]:
        for column in columns:
            array = np.ascontiguousarray(table[column])
            digest.update(f'{column}:{array.dtype.str}:{array.shape}'.encode())
            digest.update(array.tobytes())


def extract(trackml, colliderml, manifest, events, output):
    import pyarrow.parquet as pq
    if events < 1:
        raise ValueError('Positive event count required')
    source_manifest = json.loads(manifest.read_text())
    result = {'schema_version': 1, 'study': 'dataset-comparison-three-panels-v1',
              'selection': {'seed': 20261113, 'method': 'Sorted first N of independent seeded permutations',
                            'signal': 'pT>1 GeV, |eta|<3, production r<2 mm, |z|<200 mm; no charge/primary cut',
                            'particles': 'Charged particles contributing at least one recorded hit',
                            'hits': 'Recorded positions; zero-ID and missing-particle hits included in all hits',
                            'cohort': 'ColliderML GNN testset; TrackML descriptive training subset'},
              'sources': {'trackml': str(trackml), 'trackml_size_bytes': trackml.stat().st_size,
                          'colliderml': str(colliderml),
                          'manifest_sha256': hashlib.sha256(manifest.read_bytes()).hexdigest(),
                          'code_sha256': {path.name: hashlib.sha256(path.read_bytes()).hexdigest()
                                          for path in [Path(__file__)]},
                          'verification': 'Hashes of selected decoded input columns; whole source files not rehashed'},
              'datasets': {}}
    with zipfile.ZipFile(trackml) as archive:
        inventory = zip_events(archive)
        for name, available in [('TrackML', list(inventory)), ('ColliderML', source_manifest['event_ids'])]:
            ids = sorted(np.random.default_rng(20261113).permutation(available)[:events].tolist())
            if len(ids) != events or len(set(ids)) != events:
                raise ValueError('Insufficient or duplicate event IDs')
            readers = []
            if name == 'ColliderML':
                for kind in ('particles', 'tracker_hits'):
                    paths = list((colliderml / f'ttbar_pu200_{kind}').rglob('*.parquet'))
                    if len(paths) != 1:
                        raise ValueError('Expected one prepared raw-array Parquet file per kind')
                    reader = pq.ParquetFile(paths[0])
                    groups = [reader.metadata.row_group(i).column(0).statistics.min for i in range(reader.num_row_groups)]
                    if len(set(groups)) != len(groups):
                        raise ValueError('Duplicate Parquet event IDs')
                    readers.append((reader, {int(e): i for i, e in enumerate(groups)}))
            histograms, totals, digest = {}, {}, hashlib.sha256()
            for event in ids:
                if name == 'TrackML':
                    p, h = trackml_event(archive, inventory[event])
                else:
                    arrays = [parquet_event(reader, groups[event]) for reader, groups in readers]
                    if any(actual != event for actual, _ in arrays):
                        raise ValueError('Parquet event-ID mismatch')
                    p, h = [array for _, array in arrays]
                update_digest(digest, event, p, h)
                for key, value in accumulate(p, h, histograms).items():
                    totals[key] = totals.get(key, 0) + value
            result['datasets'][name] = {'event_ids': ids, 'totals': totals, 'histograms': histograms,
                                         'selected_columns_sha256': digest.hexdigest()}
            print(f'{name}: {len(ids)} events extracted', flush=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_bytes(zstandard.ZstdCompressor(level=9).compress(json.dumps(result, sort_keys=True).encode()))
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('trackml', 'colliderml', 'manifest', 'output'):
        parser.add_argument(f'--{name}', type=Path, required=True)
    parser.add_argument('--events', type=int, default=100)
    args = parser.parse_args()
    extract(args.trackml, args.colliderml, args.manifest, args.events, args.output)
