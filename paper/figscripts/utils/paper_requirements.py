"""The shared data contract for the current pre-fit paper assets."""

import hashlib
import json
from pathlib import Path

import yaml
from tracking_core import summary
from tracking_core.definitions import SELECTIONS, WORKING_POINTS

PAPER_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PATH = PAPER_ROOT / 'results/pattern-recognition/requirements.yaml'


def macro_prefix(tag):
    """Map stored model tags to manuscript macro prefixes."""
    return 'Acorn' if tag == 'NewGNN' else tag


def load_requirements(path=DEFAULT_PATH, *, detailed=False):
    with Path(path).open() as stream:
        requirements = yaml.safe_load(stream)
    if not isinstance(requirements, dict) or requirements.get('schema_version') != 1:
        raise ValueError('Unsupported paper requirements schema')
    try:
        for model in requirements['models']:
            override = model.pop('detailed_override', {})
            if detailed:
                model.update(override)
        labels = [m['source_label'] for m in requirements['models']]
        if not labels or len(set(labels)) != len(labels):
            raise ValueError('Duplicate or empty model roster')
        tags = [m['tag'] for m in requirements['models']]
        if len(set(tags)) != len(tags):
            raise ValueError('Duplicate model tag')
        for section in [requirements['differential'], *requirements['rates'].values()]:
            if set(section['selections']) - set(SELECTIONS) or set(section['working_points']) - set(WORKING_POINTS):
                raise ValueError('Unknown selection or working point in requirements')
        if requirements['quality'].get('coordinate', 'truth') not in ('truth', 'seed'):
            raise ValueError('Unknown quality-profile coordinate')
        for model in requirements['models']:
            for key in ('label', 'family', 'tag', 'roles'):
                if not model[key]:
                    raise ValueError(f'Empty model {key}')
            model_requirements(requirements, model)
        if 'event_id' not in requirements['per_event']['fields']:
            raise ValueError('Per-event requirements must retain event_id')
    except KeyError as error:
        raise ValueError(f'Missing requirements field: {error}') from error
    return requirements


def identity(requirements):
    raw = json.dumps(requirements, sort_keys=True, separators=(',', ':')).encode()
    return {'id': requirements['snapshot_id'], 'sha256': hashlib.sha256(raw).hexdigest()}


def applies(section, model):
    return section['role'] == 'all' or section['role'] in model['roles']


def model_requirements(requirements, model, *, controls=False):
    histograms, rates = set(), {}
    if controls:
        if model['family'] == 'acorn':
            rates['proto/technical/tight'] = {'efficiency'}
        if model['family'] in ('acorn', 'reference'):
            histograms = {
                f'{stage}[physics]@tight/trackeff_vs_{axis}' for stage in ('proto', 'kf') for axis in ('LogPt', 'eta')
            }
        if model['family'] == 'reference':
            rates['kf/technical/very_loose'] = {'fake_rate', 'efficiency'}
            rates['proto/technical/very_loose'] = {'efficiency', 'fake_rate'}
            rates['proto/technical/tight'] = {'efficiency', 'fake_rate'}
        return sorted(histograms), {k: sorted(v) for k, v in rates.items()}
    for differential in (requirements['differential'], requirements.get('high_pt_tables')):
        if not differential or not applies(differential, model):
            continue
        for selection in differential['selections']:
            for point in differential['working_points']:
                level = summary.level_key('proto', selection, None if point == 'very_loose' else point)
                histograms.update(f'{level}/{name}' for name in differential['histograms'])
    quality = requirements['quality']
    if applies(quality, model):
        histograms.update(f"{quality['level']}/{name}" for name in quality['histograms'].values())
    for section in requirements['rates'].values():
        if applies(section, model):
            for selection in section['selections']:
                for point in section['working_points']:
                    for stage in section.get('stages', ['proto']):
                        rates.setdefault(f'{stage}/{selection}/{point}', set()).update(section['metrics'])
    return sorted(histograms), {key: sorted(value) for key, value in sorted(rates.items())}


def select_snapshot(data, requirements):
    """Project existing report data onto the contract, retaining source metadata."""
    coordinate = requirements['quality'].get('coordinate')
    if coordinate and data.get('quality_coordinates', 'seed') != coordinate:
        raise ValueError('Quality-profile coordinates differ from requirements')
    sources = {m['label']: m for m in data['models']}
    if len(sources) != len(data['models']):
        raise ValueError('Duplicate snapshot model')
    if len(data['events']) != len(set(data['events'])):
        raise ValueError('Duplicate event IDs')
    selected = []
    for spec in requirements['models']:
        label = spec['source_label']
        try:
            model = sources[label]
            if (
                requirements.get('fake_rate_matching') is not None
                and model.get('fake_rate_matching', 'target_particles') != requirements['fake_rate_matching']
            ):
                raise ValueError(f'Incompatible fake-rate matching for {label}')
            controls = data.get('scope') == 'paper_controls'
            histogram_keys, rate_keys = model_requirements(requirements, spec, controls=controls)
            available = model['histograms']
            levels = {key.split('/')[0] for key in available}
            histograms = {}
            for key in histogram_keys:
                level, name = key.split('/')
                resolved = summary.resolve_level(levels, level)
                histograms[key] = available[f'{resolved}/{name}']
            rates = {
                key: {metric: model['rates'][key][metric] for metric in metrics} for key, metrics in rate_keys.items()
            }
            rows = (
                []
                if controls
                else [
                    {field: row[field] for field in requirements['per_event']['fields']}
                    for row in model['track_stats']['per_event']
                ]
            )
            stats = {} if controls else {'per_event': rows}
            measurements = requirements.get('measurements')
            if not controls and measurements and applies(measurements, spec):
                group = measurements['group']
                counts = model['track_stats']['proto_measurements'][group]
                if any(int(n) < 0 or count < 0 or int(count) != count for n, count in counts.items()) or sum(
                    counts.values()
                ) != sum(row['n_prototracks'] for row in rows):
                    raise ValueError(f'Invalid measurement counts for {label}')
                stats['proto_measurements'] = {group: counts}
        except (KeyError, TypeError) as error:
            raise ValueError(f'Missing paper data for {label}: {error}') from error
        events = [row['event_id'] for row in rows]
        if not controls and (len(events) != len(data['events']) or set(events) != set(data['events'])):
            raise ValueError(f'Per-event cohort differs for {label}')
        selected.append({**model, 'histograms': histograms, 'rates': rates, 'track_stats': stats})
    return {
        **{k: v for k, v in data.items() if k not in ('models', 'excluded')},
        'requirements': identity(requirements),
        'models': selected,
    }


def validate_snapshot(data, requirements):
    if data.get('requirements') != identity(requirements):
        raise ValueError('Snapshot requirements differ from the YAML; regenerate the snapshot')
    select_snapshot(data, requirements)
