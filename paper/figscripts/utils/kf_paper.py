"""Load and validate the selected KF paper results."""

import hashlib
from pathlib import Path

import numpy as np
from tracking_core.histogram_counts import integrated_metrics_from_stats

from figscripts.utils.model_names import CKF_TRACKS, DYNKNN, GNN, GRAPH_MF, ROPE_MF, WINDOW_2048
from figscripts.utils.report_data import load_snapshot

FAMILIES = ('acorn', 'edgegeo', 'box', 'edgegeo_dynknn', 'window', 'truth')
MODEL_NAMES = {
    'acorn': GNN,
    'edgegeo': GRAPH_MF,
    'box': ROPE_MF,
    'edgegeo_dynknn': DYNKNN,
    'window': WINDOW_2048,
    'truth': 'Truth tracks',
    'published': CKF_TRACKS,
}
MODEL_TAGS = {
    'acorn': 'GNN',
    'edgegeo': 'EdgeGeo',
    'box': 'FlexGeo',
    'edgegeo_dynknn': 'DynKnn',
    'window': 'MaskFormer',
    'truth': 'Truth',
}
PARAMETERS = ('d0', 'z0', 'phi', 'theta', 'qop', 'qopt_rel')
WINDOWS = ('1-2', '5-15')
INPUT = Path(__file__).resolve().parents[2] / 'results/track-fitting/selected-pu200.json.zst'


def validate(data):
    if tuple(m['family'] for m in data['models']) != FAMILIES:
        raise ValueError('Unexpected truth-reference fitting roster')
    events = data['events']
    if not events or len(set(events)) != len(events):
        raise ValueError('Invalid event cohort')
    quality = data['quality_pt']
    if set(quality['models']) != set(FAMILIES) - {'window'} or quality['events'] != len(events):
        raise ValueError('Inconsistent pre-veto profile cohort')
    truth = data['models'][0]['statistics']['fit']['nTotalParticles']
    for model in data['models']:
        for stage in ('proto', 'fit'):
            counts = np.asarray(model['tracks'][stage])
            stats = model['statistics'][stage]
            if (
                counts.shape != (len(events),)
                or not np.issubdtype(counts.dtype, np.integer)
                or np.any(counts < 0)
                or counts.sum() != stats['nTotalTracks']
            ):
                raise ValueError(f'Invalid per-event {stage} track counts or total')
            if truth <= 0 or stats['nTotalParticles'] != truth:
                raise ValueError('Inconsistent truth denominator')


def load_inputs(path=INPUT):
    path = Path(path)
    checksums = {
        name: digest
        for digest, name in (line.split() for line in (path.parent / 'SHA256SUMS').read_text().splitlines())
    }
    if hashlib.sha256(path.read_bytes()).hexdigest() != checksums[path.name]:
        raise ValueError('KF paper input hash mismatch')
    data = load_snapshot(path)
    validate(data)
    for model in data['models']:
        model['integrated_metrics'] = {
            stage: integrated_metrics_from_stats(stats, model['inclusive_statistics'][stage])
            for stage, stats in model['statistics'].items()
        }
    return data
