"""Export compact report counts and provenance without ACTS."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import zstandard
from tracking_core import summary

from figscripts.utils.paper_requirements import (
    DEFAULT_PATH,
    load_requirements,
    model_requirements,
    select_snapshot,
    validate_snapshot,
)
from figscripts.utils.provenance import load_manifest
from figscripts.utils.report_data import check_comparable, load_snapshot, rebin_counts


def histogram_data(hist):
    ratio = isinstance(hist, dict)
    h = hist['total'] if ratio else hist
    if len(h.axes) != 1:
        return None
    d = {'edges': h.axes[0].edges.tolist(), 'xlabel': str(h.axes[0].metadata or '')}
    if ratio:
        a, n = hist['accepted'].values(), h.values()
        bins = rebin_counts({'lo': d['edges'][:-1], 'hi': d['edges'][1:], 'accepted': a, 'total': n}, factor=1)
        y, error = np.asarray(bins['eff']), np.asarray(bins['err'])
        d.update(kind='ratio', accepted=a.tolist(), total=n.tolist())
    else:
        y = h.values().copy()
        variance = h.variances()
        error = np.sqrt(variance) if variance is not None else np.full_like(y, np.nan)
        d['kind'] = 'profile' if h.kind == 'MEAN' else 'histogram'
        if h.kind == 'MEAN':
            y[h.counts() == 0] = np.nan
            d['entries'] = h.counts().tolist()
        d['storage'] = h.storage_type.__name__
    d.update(y=y.tolist(), error=error.tolist())
    return d


def extract(manifest, requirements=None, samples=('input', 'reference')):
    specs = {m['source_label']: m for m in requirements['models']} if requirements else None
    if specs:
        labels = {m['label'] for m in manifest['models']}
        missing = specs.keys() - labels - {'Published tracks'}
        if missing and 'reference' in samples:
            raise ValueError(f'Missing reports: {sorted(missing)}')
        manifest = {**manifest, 'models': [m for m in manifest['models'] if m['label'] in specs]}
    records = [summary.load(m['report']) for m in manifest['models']]
    check_comparable(records, required_keys=('pt_min_gev', 'eta_max', 'min_measurements'), check_quality=False)
    result = dict(manifest, events=records[0]['events'], models=[], excluded=[])
    result.pop('quality_coordinates', None)
    coordinate = None
    reference = None
    for model, record in zip(manifest['models'], records, strict=True):
        path = Path(model['report'])
        summary_hash = hashlib.sha256((path / 'summary.json').read_bytes()).hexdigest()
        expected_hash = model.get('hashes', {}).get('summary.json')
        if expected_hash and summary_hash != expected_hash:
            raise ValueError(f'Summary hash mismatch: {path}')
        bundle = summary.load_bundle(path)
        bundle_coordinate = bundle.get('provenance', {}).get('quality_coordinates', 'seed')
        fake_matching = bundle.get('provenance', {}).get('fake_rate_matching', 'target_particles')
        if fake_matching != record.get('provenance', {}).get('fake_rate_matching', 'target_particles'):
            raise ValueError(f'Summary/bundle fake-rate matching definitions disagree: {path}')
        recorded_coordinate = record.get('provenance', {}).get('quality_coordinates')
        if recorded_coordinate and recorded_coordinate != bundle_coordinate:
            raise ValueError(f'Summary/bundle quality coordinates disagree: {path}')
        for sample in samples:
            data = dict(
                model,
                sample=sample,
                summary_sha256=summary_hash,
                histograms={},
                rates={},
                quality_coordinates=bundle_coordinate,
                fake_rate_matching=fake_matching,
            )
            levels = bundle['hists'][sample]
            if specs:
                label = model['label'] if sample == 'input' else 'Published tracks'
                histogram_keys, rate_keys = model_requirements(requirements, specs[label])
                if sample == 'reference' and requirements['quality']['role'] not in specs[model['label']]['roles']:
                    histogram_keys = [
                        key
                        for key in histogram_keys
                        if not any(metric in key for metric in ('completeness_vs_', 'purity_vs_'))
                    ]
            else:
                histogram_keys = [f'{level}/{name}' for level, hists in levels.items() for name in hists]
                rate_keys = {
                    f'{base}/{selection}/{point}': None
                    for selection in ('physics', 'physics_hs', 'technical')
                    for point in ('very_loose', 'loose', 'tight', 'perfect')
                    for base in ('proto', 'kf')
                }
            for key in histogram_keys:
                if any(metric in key for metric in ('completeness_vs_', 'purity_vs_')):
                    expected = requirements['quality'].get('coordinate') if requirements else coordinate
                    if expected and bundle_coordinate != expected:
                        raise ValueError(
                            f'Quality-profile coordinates differ from requirements or other reports: {path}'
                        )
                    coordinate = bundle_coordinate
                    result['quality_coordinates'] = coordinate
                level, name = key.split('/')
                resolved = summary.resolve_level(levels, level)
                if resolved is None or name not in levels[resolved]:
                    raise ValueError(f'Missing histogram {sample}/{key} in {path}')
                d = histogram_data(levels[resolved][name])
                if d is not None:
                    data['histograms'][key] = d
                elif specs:
                    raise ValueError(f'Required histogram is not 1D: {sample}/{key}')
                elif sample == 'input':
                    result['excluded'].append({'model': model['label'], 'key': key, 'reason': 'multidimensional'})
            for key, metrics in rate_keys.items():
                base, selection, point = key.split('/')
                rates = summary.rates(record, f'{base}@{point}', sample=sample, selection=selection)
                if specs and (rates is None or any(metric not in rates for metric in metrics)):
                    raise ValueError(f'Missing rates {sample}/{key} in {path}')
                data['rates'][key] = {m: rates[m] for m in metrics} if metrics else rates
            data['track_stats'] = record['track_stats'][sample]
            if sample == 'reference':
                if reference is None:
                    reference = {
                        key: data[key]
                        for key in (
                            'report',
                            'sample',
                            'summary_sha256',
                            'quality_coordinates',
                            'fake_rate_matching',
                            'histograms',
                            'rates',
                            'track_stats',
                        )
                    }
                    reference.update(
                        label='Published tracks',
                        family='reference',
                        color='black',
                        tracks_dir=bundle.get('provenance', {}).get('tracks_dir'),
                    )
                else:
                    for key, d in data['histograms'].items():
                        # Fits may vary numerically between ACTS executions; audit those separately.
                        if key.startswith('proto') and key in reference['histograms']:
                            for field in ('edges', 'y', 'error', 'accepted', 'total', 'entries'):
                                if field not in d:
                                    continue
                                other = reference['histograms'][key][field]
                                equal = (
                                    np.array_equal(d[field], other, equal_nan=True)
                                    if field in ('edges', 'accepted', 'total', 'entries')
                                    else np.allclose(d[field], other, equal_nan=True)
                                )
                                if not equal:
                                    raise ValueError(f'Published proto reference mismatch: {key}/{field}')
                    if specs and data['rates'] != reference['rates']:
                        raise ValueError('Published reference rates differ between reports')
                    if specs:
                        fields = requirements['per_event']['fields']
                        actual = [[row[field] for field in fields] for row in data['track_stats']['per_event']]
                        expected = [[row[field] for field in fields] for row in reference['track_stats']['per_event']]
                        if actual != expected:
                            raise ValueError('Published reference event statistics differ between reports')
                        measurements = requirements.get('measurements')
                        if measurements:
                            group = measurements['group']
                            if (
                                data['track_stats']['proto_measurements'][group]
                                != reference['track_stats']['proto_measurements'][group]
                            ):
                                raise ValueError('Published reference measurement counts differ between reports')
            else:
                result['models'].append(data)
        del bundle
        print('Extracted', model['label'], flush=True)
    if 'reference' not in samples:
        return result
    result['models'].append(reference)
    return select_snapshot(result, requirements) if requirements else result


def replace_models(base, manifest, labels, requirements):
    """Replace models of a snapshot by re-extracting the input sample of their manifest reports.

    For reports evaluated without the published reference. The published entry and all other models are
    kept from the base snapshot; the event cohort, its order and the matching definitions must agree.
    """
    validate_snapshot(base, requirements)
    if not labels or len(set(labels)) != len(labels):
        raise ValueError('Name each replaced model once')
    existing = {m['label'] for m in base['models']} - {'Published tracks'}
    if unknown := set(labels) - existing:
        raise ValueError(f'Not models of the base snapshot: {sorted(unknown)}')
    selected = [m for m in manifest['models'] if m['label'] in labels]
    if {m['label'] for m in selected} != set(labels):
        raise ValueError(f'Missing manifest entries: {sorted(set(labels) - {m["label"] for m in selected})}')
    fresh = extract({**manifest, 'models': selected}, requirements, samples=('input',))
    if fresh['events'] != base['events']:
        raise ValueError('Event cohort or order differs from the base snapshot')
    replaced = {m['label']: m for m in fresh['models']}
    for label, model in replaced.items():
        if model['quality_coordinates'] != base['quality_coordinates']:
            raise ValueError(f'Quality-profile coordinates differ from the base snapshot: {label}')
    data = {**base, 'models': [replaced.get(m['label'], m) for m in base['models']]}
    return select_snapshot(data, requirements)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--manifest', type=Path, help='Reports to extract from trusted histogram bundles and summaries')
    source.add_argument(
        '--from-snapshot', type=Path, help='Project an existing broader snapshot without loading bundles'
    )
    parser.add_argument('--requirements', type=Path, default=DEFAULT_PATH)
    parser.add_argument('--snapshot', type=Path, required=True)
    parser.add_argument(
        '--base', type=Path, help='With --manifest: keep this snapshot and replace only the --replace models'
    )
    parser.add_argument(
        '--replace',
        action='append',
        metavar='LABEL',
        help='Model to re-extract from the input sample of its manifest report (repeatable)',
    )
    args = parser.parse_args()
    if bool(args.base) != bool(args.replace) or (args.base and not args.manifest):
        parser.error('--base and --replace go together, with --manifest')
    requirements = load_requirements(args.requirements)
    if args.base:
        data = replace_models(load_snapshot(args.base), load_manifest(args.manifest), args.replace, requirements)
        data['derivation'] = {
            'method': 'base snapshot with models replaced from input-only histogram bundles and summaries',
            'base_sha256': hashlib.sha256(args.base.read_bytes()).hexdigest(),
            'manifest_sha256': hashlib.sha256(args.manifest.read_bytes()).hexdigest(),
            'replaced': args.replace,
        }
    elif args.from_snapshot:
        data = select_snapshot(load_snapshot(args.from_snapshot), requirements)
        data['derivation'] = {
            'method': 'projection of existing snapshot',
            'source_sha256': hashlib.sha256(args.from_snapshot.read_bytes()).hexdigest(),
            'source_size_bytes': args.from_snapshot.stat().st_size,
        }
    else:
        data = extract(load_manifest(args.manifest), requirements)
        data['derivation'] = {
            'method': 'histogram bundles and summaries',
            'manifest_sha256': hashlib.sha256(args.manifest.read_bytes()).hexdigest(),
        }
    args.snapshot.parent.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(data, separators=(',', ':')).encode()
    args.snapshot.write_bytes(zstandard.ZstdCompressor(level=19).compress(raw))


if __name__ == '__main__':
    main()
