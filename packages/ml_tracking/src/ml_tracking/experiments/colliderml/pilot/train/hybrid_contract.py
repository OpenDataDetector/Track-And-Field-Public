"""Validate explicitly authorized cache, topology and objective changes for the hybrid follow-up."""

import json
from pathlib import Path


def experiment_settings(path, config, checksum):
    experiment = json.loads(Path(path).read_text())
    if experiment['source_sha256'] != checksum or experiment['mode'] != config['mode']:
        raise ValueError('Experiment source checkpoint/mode mismatch.')
    source = json.loads(Path(config['cache']).read_text())
    target = json.loads(Path(experiment['cache']).read_text())
    for split in ('train', 'validation'):
        if [row['event_id'] for row in source['splits'][split]] != [row['event_id'] for row in target['splits'][split]]:
            raise ValueError('Changing the filter must preserve ordered event membership.')
    for key in ('queries', 'max_hits', 'truth_scope', 'target_vertices'):
        if source['config'].get(key) != target['config'].get(key):
            raise ValueError(f'Cache changes truth/scope/query settings: {key}')
    if source['scope'] != 'complete_events' or target['scope'] != 'complete_events':
        raise ValueError('Follow-up requires complete events.')
    calibration = experiment.get('calibration')
    trained_filter = target['config'].get('filter_dir')
    if trained_filter:
        if not calibration or Path(trained_filter).resolve() != (Path(calibration) / 'keep').resolve():
            raise ValueError('Filtered trial must use the identical frozen front-end cache.')
        report = json.loads((Path(calibration) / 'calibration.json').read_text())
        if (
            report['checkpoint_sha256'] != experiment['filter_checkpoint_sha256']
            or report['threshold'] != experiment['filter_threshold']
        ):
            raise ValueError('Frozen hit-filter checkpoint or threshold changed.')
    elif calibration:
        raise ValueError('Unfiltered trial cannot declare a filter.')
    if experiment['schedule'] != 'cosine' or experiment['steps'] != 2000:
        raise ValueError('Matched follow-up uses fixed2k updates and the same cosine schedule.')
    options = experiment['repair']
    if not options.get('normalize_focal') or not options.get('safe_reductions'):
        raise ValueError('Follow-up requires normalized matching and audited reductions.')
    return experiment, target
