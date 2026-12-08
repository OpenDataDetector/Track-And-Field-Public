"""Condense per-event module-map counts from collect_module_map_counts.py into the paper's pT snapshot.

Reads <counts>/events/<id>.json for every ID in the collector manifest, checks that both maps share the truth
population of each event, optionally drops the events that the paper's test cohort excludes (--cohort), pools the per-bin counts and writes a summary JSON plus a per-event CSV. With --reference,
the events shared with an earlier snapshot must have identical counts and truth fingerprints."""
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path

import numpy as np
from figscripts.figures.module_map_plots import validate_pair

MAPS = ('meanrms4', 'new_cuts')
COUNT_FIELDS = ('total', 'kept', 'underflow_total', 'underflow_kept', 'overflow_total', 'overflow_kept',
                'target_total', 'target_kept', 'graph_edges', 'truth_sha256')


def load_json(path):
    raw = path.read_bytes()
    if path.suffix == '.zst':
        import zstandard
        raw = zstandard.ZstdDecompressor().decompress(raw, max_output_size=1 << 31)
    return json.loads(raw)


def pool(rows):
    """Pooled counts of one map over events."""
    total = np.sum([r['total'] for r in rows], axis=0)
    kept = np.sum([r['kept'] for r in rows], axis=0)
    target_total = sum(r['target_total'] for r in rows)
    target_kept = sum(r['target_kept'] for r in rows)
    edges = np.array([r['graph_edges'] for r in rows], dtype=float)
    return {'total': total.tolist(), 'kept': kept.tolist(),
            **{k: int(sum(r[k] for r in rows)) for k in ('underflow_total', 'underflow_kept',
                                                         'overflow_total', 'overflow_kept')},
            'target_total': int(target_total), 'target_kept': int(target_kept),
            'efficiency': target_kept / target_total,
            'mean_edges': float(edges.mean()), 'edges_std': float(edges.std(ddof=1)) if len(edges) > 1 else 0.}


def check_reference(rows, reference):
    """Events of an earlier snapshot must have identical counts in the new one."""
    by_id = {r['meanrms4']['event_id']: r for r in rows}
    for old in reference['events']:
        new = by_id.get(old['meanrms4']['event_id'])
        if new is None:
            raise ValueError(f"Reference event {old['meanrms4']['event_id']} missing")
        for name in MAPS:
            for field in COUNT_FIELDS:
                if new[name][field] != old[name][field]:
                    raise ValueError(f"Reference event {old[name]['event_id']} differs in {name}.{field}")
    return len(reference['events'])


def condense(counts, reference=None, exclude=()):
    manifest = json.loads(next(counts.glob('manifest*.json')).read_text())
    event_ids = [e for e in manifest['event_ids'] if int(e) not in set(exclude)]
    assert len(event_ids) == len(manifest['event_ids']) - len(set(exclude)), 'excluded events not in the manifest'
    rows = []
    for event_id in event_ids:
        row = json.loads((counts / 'events' / f'{event_id}.json').read_text())
        validate_pair(row['meanrms4'], row['new_cuts'])
        rows.append(row)
    summary = {
        'schema_version': 1,
        'description': 'Target-edge counts per pT bin for the original MeanRMS4 map and the selected map, '
                       'pooled over events',
        'split': manifest.get('split', 'testset'), 'events': len(rows),
        'pt_bins_gev': manifest['pt_bins_gev'],
        'selection_sha256': manifest['selection_sha256'], 'acorn_revision': manifest['acorn_revision'],
        'source_hashes': manifest['source_hashes'],
        'event_ids_sha256': hashlib.sha256('\n'.join(event_ids).encode()).hexdigest(),
        'excluded_event_ids': sorted(int(e) for e in exclude),
        'maps': {name: pool([r[name] for r in rows]) for name in MAPS},
    }
    if reference is not None:
        summary['reference_events_identical'] = check_reference(rows, reference)
    table = io.StringIO()
    writer = csv.writer(table, lineterminator='\n')
    writer.writerow(['event_id', 'truth_sha256_16'] + [f'{n}_{f}' for n in MAPS
                                                    for f in ('target_total', 'target_kept', 'graph_edges')])
    for r in rows:
        writer.writerow([r['meanrms4']['event_id'], r['meanrms4']['truth_sha256'][:16]]
                        + [r[n][f] for n in MAPS for f in ('target_total', 'target_kept', 'graph_edges')])
    return summary, table.getvalue()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--counts', type=Path, required=True, help='Collector output directory')
    parser.add_argument('--reference', type=Path, help='Earlier per-event snapshot, e.g. inputs/pt_counts.json.zst')
    parser.add_argument('--output', type=Path, required=True, help='Directory for summary.json and events.csv.zst')
    parser.add_argument('--cohort', type=Path,
                        help='results/pattern-recognition/detailed-pu200.json.zst: drop its excluded_events, so the '
                             'summary covers the 9,998 test events of the paper')
    args = parser.parse_args()
    import zstandard

    exclude = load_json(args.cohort)['excluded_events'] if args.cohort else ()
    summary, table = condense(args.counts, load_json(args.reference) if args.reference else None, exclude)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / 'summary.json').write_text(json.dumps(summary, indent=1) + '\n')
    (args.output / 'events.csv.zst').write_bytes(zstandard.ZstdCompressor(level=19).compress(table.encode()))
    print(json.dumps({n: {k: summary['maps'][n][k] for k in ('efficiency', 'mean_edges')} for n in MAPS}))


if __name__ == '__main__':
    main()
