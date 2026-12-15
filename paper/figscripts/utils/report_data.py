"""Read shared evaluation reports without loading the inference or ACTS runtime."""

import json
import math
from pathlib import Path

import numpy as np
import zstandard
from tracking_core import summary


def duplicate_rate(matched_particles, duplicate_tracks):
    """Paper duplicate fraction and binomial uncertainty among matched tracks."""
    # The stored denominator includes target-associated fakes. Each matched particle
    # contributes one track to the paper denominator, plus any duplicate matches.
    if min(matched_particles, duplicate_tracks) < 0 or (duplicate_tracks and not matched_particles):
        raise ValueError('Invalid matched-particle or duplicate-track count')
    matched_tracks = matched_particles + duplicate_tracks
    if not matched_tracks:
        return None, None
    fraction = duplicate_tracks / matched_tracks
    return fraction, math.sqrt(fraction * (1 - fraction) / matched_tracks)


def check_comparable(records, *, required_keys=(), check_quality=True):
    if not records:
        raise ValueError('No evaluation records')
    first = records[0]
    for record in records:
        if any(key not in record for key in required_keys):
            raise ValueError('Missing required cohort metadata')
        events = record['events']
        if len(events) != len(set(events)) or len(events) != record['num_events']:
            raise ValueError('Invalid event cohort')
        for key in ('events', 'selections', 'working_points', 'default_working_point'):
            if record[key] != first[key]:
                raise ValueError(f'Inconsistent {key}')
        for key in ('pt_min_gev', 'eta_max', 'min_measurements'):
            if record.get(key) != first.get(key):
                raise ValueError(f'Inconsistent {key}')
        coordinates = [r.get('provenance', {}).get('quality_coordinates', 'seed') for r in (first, record)]
        if check_quality and coordinates[0] != coordinates[1]:
            raise ValueError('Inconsistent quality-profile coordinates')
        matching = [r.get('provenance', {}).get('fake_rate_matching', 'target_particles') for r in (first, record)]
        if matching[0] != matching[1]:
            raise ValueError('Inconsistent fake-rate matching definitions')
        seeds = [
            r.get('provenance', {}).get('proto_seed_selection', {}).get('required_for_prefit') for r in (first, record)
        ]
        if seeds[0] != seeds[1]:
            raise ValueError('Inconsistent pre-fit seed requirement')


def load_snapshot(path):
    """Read plain or zstd-compressed JSON with the same schema."""
    path = Path(path)
    opener = zstandard.open if path.suffix == '.zst' else open
    with opener(path, 'rt', encoding='utf-8') as stream:
        return json.load(stream)


def rebin_counts(data, factor=2):
    lo, hi, accepted, total = (np.asarray(data[k], dtype=float) for k in ('lo', 'hi', 'accepted', 'total'))
    if len(lo) % factor or not np.allclose(hi[:-1], lo[1:]):
        raise ValueError('Rebinning requires complete adjacent bins')
    if np.any(accepted < 0) or np.any(accepted > total):
        raise ValueError('Invalid counts')
    a = accepted.reshape(-1, factor).sum(axis=1)
    n = total.reshape(-1, factor).sum(axis=1)
    eff = np.divide(a, n, out=np.full_like(a, np.nan), where=n > 0)
    err = np.sqrt(np.divide(eff * (1 - eff), n, out=np.full_like(a, np.nan), where=n > 0))
    return dict(
        lo=lo[::factor].tolist(),
        hi=hi[factor - 1 :: factor].tolist(),
        accepted=a.tolist(),
        total=n.tolist(),
        eff=eff.tolist(),
        err=err.tolist(),
    )


def timing_summary(event_ids, medians):
    values = np.asarray(medians, dtype=float)
    if len(event_ids) != len(set(event_ids)) or len(event_ids) != len(values) or not len(values):
        raise ValueError('Invalid timing cohort')
    if not np.all(np.isfinite(values)) or np.any(values <= 0):
        raise ValueError('Invalid timings')
    p16, median, p84 = np.quantile(values, [0.16, 0.5, 0.84])
    return dict(
        event_ids=event_ids,
        event_medians_ms=values.tolist(),
        median_ms=float(median),
        p16_ms=float(p16),
        p84_ms=float(p84),
    )


def extract_values(record, bundle, sample='input'):
    values = {}
    for selection in ('physics', 'physics_hs', 'technical'):
        values[selection] = {}
        for point in ('very_loose', 'tight'):
            level = f'proto@{point}'
            rates = summary.rates(record, level, sample=sample, selection=selection)
            if rates is None:
                raise ValueError(f'Missing {sample}/{selection}/{point}')
            bins = {}
            for name in ('trackeff_vs_LogPt', 'trackeff_vs_eta'):
                counts = summary.binned(bundle, level, name, sample=sample, selection=selection)
                if counts is None:
                    raise ValueError(f'Missing histogram {sample}/{selection}/{point}/{name}')
                bins[name] = rebin_counts(counts, 2 if name.endswith('_eta') else 1)
            values[selection][point] = dict(
                rates=rates,
                bins=bins,
                classification=summary.classification(record, level, sample=sample, selection=selection),
            )
    return values


def efficiency_bins(histogram):
    if len(histogram['edges']) != len(histogram['total']) + 1:
        raise ValueError('Histogram edges do not agree with counts')
    bins = rebin_counts(
        {
            'lo': histogram['edges'][:-1],
            'hi': histogram['edges'][1:],
            'accepted': histogram['accepted'],
            'total': histogram['total'],
        },
        factor=1,
    )
    if not np.allclose(bins['eff'], histogram['y'], equal_nan=True) or not np.allclose(
        bins['err'], histogram['error'], equal_nan=True
    ):
        raise ValueError('Histogram rates do not agree with counts')
    return bins
