"""Share external provenance records without changing numerical result bundles."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

from figscripts.utils.report_data import load_snapshot


def _key(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'))


def _identity(value):
    return hashlib.sha256(_key(value).encode()).hexdigest()


def write_manifests(manifests, output):
    """Write study manifests and one shared store; retain every input JSON value."""
    output = Path(output)
    retained = {
        p.parent.name: load_manifest(p)
        for p in sorted(output.glob('*/provenance.json'))
        if p.parent.name not in manifests and 'provenance_file' in json.loads(p.read_text())
    }
    manifests = {**retained, **manifests}
    store = dict(schema_version=1, cohorts={}, records={})

    def cohorts(value, field=''):
        events, representation = None, 'ids'
        if field in ('events', 'evaluated_event_ids', 'prediction_event_ids') and isinstance(value, list):
            events = value
        elif field == 'event_id_remap':
            if isinstance(value, dict) and set(value) == {str(i) for i in range(len(value))}:
                events, representation = [value[str(i)] for i in range(len(value))], 'mapping'
            elif isinstance(value, list) and all(
                isinstance(pair, list) and len(pair) == 2 and pair[0] == i for i, pair in enumerate(value)
            ):
                events, representation = [pair[1] for pair in value], 'pairs'
        if events and all(isinstance(event, int) for event in events):
            identity = _identity(events)
            store['cohorts'][identity] = events
            return {'$cohort': identity, 'representation': representation}
        if isinstance(value, dict):
            return {k: cohorts(v, k) for k, v in value.items()}
        if isinstance(value, list):
            return [cohorts(v) for v in value]
        return value

    documents = {name: cohorts(json.loads(json.dumps(data))) for name, data in manifests.items()}
    counts = Counter()

    def count(value):
        if isinstance(value, (dict, list)):
            counts[_key(value)] += 1
            for child in value.values() if isinstance(value, dict) else value:
                count(child)

    for data in documents.values():
        count(data)

    def pack(value):
        if not isinstance(value, (dict, list)):
            return value
        key = _key(value)
        packed = {k: pack(v) for k, v in value.items()} if isinstance(value, dict) else [pack(v) for v in value]
        # Keep short metadata readable; share substantial repeated records.
        if counts[key] > 1 and len(key) >= 200:
            identity = _identity(value)
            store['records'][identity] = packed
            return {'$ref': identity}
        return packed

    for name, data in documents.items():
        path = output / name / 'provenance.json'
        if Path(name).name != name:
            raise ValueError('Study names must be single directory names')
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(dict(provenance_file='../provenance.json', manifest=pack(data)), indent=2) + '\n')
    (output / 'provenance.json').write_text(json.dumps(store, indent=2) + '\n')


def load_manifest(path):
    """Read either a legacy expanded manifest or a shared-provenance manifest."""
    path = Path(path)
    data = load_snapshot(path)
    if 'provenance_file' not in data:
        return data
    store = json.loads((path.parent / data['provenance_file']).read_text())
    if store.get('schema_version') != 1:
        raise ValueError('Unsupported provenance store schema')

    def resolve(value, active=()):
        if isinstance(value, dict):
            if set(value) == {'$ref'}:
                identity = value['$ref']
                if identity in active:
                    raise ValueError(f'Cyclic provenance reference: {identity}')
                if identity not in store['records']:
                    raise ValueError(f'Missing provenance record: {identity}')
                return resolve(store['records'][identity], (*active, identity))
            if '$cohort' in value:
                identity = value['$cohort']
                if identity not in store['cohorts']:
                    raise ValueError(f'Missing provenance cohort: {identity}')
                events = list(store['cohorts'][identity])
                representation = value['representation']
                if representation == 'ids':
                    return events
                if representation == 'pairs':
                    return [[i, event] for i, event in enumerate(events)]
                if representation == 'mapping':
                    return {str(i): event for i, event in enumerate(events)}
                raise ValueError(f'Unknown cohort representation: {representation}')
            return {k: resolve(v, active) for k, v in value.items()}
        if isinstance(value, list):
            return [resolve(v, active) for v in value]
        return value

    return resolve(data['manifest'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        '--manifest',
        action='append',
        required=True,
        metavar='STUDY=FILE',
        help='Update a study from an expanded or shared manifest; other studies are retained',
    )
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    sources = dict(item.split('=', 1) for item in args.manifest)
    write_manifests({name: load_manifest(path) for name, path in sources.items()}, args.output)
