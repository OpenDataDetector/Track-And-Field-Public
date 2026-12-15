"""High-pT appendix results (paper/results/highpt): loading, pooled counts and paired differences.

Port of the statistics of reports/highpt-appendix/heldout/scripts/combined_compare.py (pilot run root), computed from
the committed per-group counts instead of the scored chunks. Pooled counts are sums over the groups. A paired
difference is the pooled difference with the interval mean of the per-group differences +- t_{n-1,0.975} sd/sqrt(n),
over the n groups. High pT is the technical tight trackeff_vs_LogPt bins with a lower edge of at least 8 GeV
(8.11 to 100 GeV).
"""

import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from scipy import stats

RESULTS = Path(__file__).resolve().parents[2] / 'results/highpt'
FILES = ('event-ids.json', 'group-bins.csv', 'group-counts.csv', 'highpt.json', 'pooled-bins.csv')
HIGH_PT_MIN = 8.0
COUNTERS = ('technical_tight', 'physics_hs_tight', 'vl_fake')


def verify(results=RESULTS):
    expected = {}
    for line in (results / 'SHA256SUMS').read_text().splitlines():
        digest, name = line.split()
        expected[name] = digest
    if sorted(expected) != sorted(FILES):
        raise ValueError(f'{results}/SHA256SUMS lists {sorted(expected)}')
    for name, digest in expected.items():
        if hashlib.sha256((results / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f'{results}/{name}: sha256 differs from SHA256SUMS')


def load(results=RESULTS):
    """Per-group counters and bins of every model; checks SHA256SUMS and the pooled bins against the groups."""
    verify(results)
    meta = json.loads((results / 'highpt.json').read_text())
    groups = meta['groups']
    data = {label: {'counters': [None] * len(groups), 'accepted': [], 'total': []} for label in meta['models']}
    with open(results / 'group-counts.csv', newline='') as stream:
        for row in csv.DictReader(stream):
            i = groups.index(row['group'])
            data[row['model']]['counters'][i] = {
                'events': int(row['events']),
                **{k: [int(row[f'{k}_accepted']), int(row[f'{k}_total'])] for k in COUNTERS},
            }
    edges = [float(x) for x in meta['settings']['bin_edges']]
    nbins = len(edges) - 1
    bins = {}
    with open(results / 'group-bins.csv', newline='') as stream:
        for row in csv.DictReader(stream):
            bins[row['model'], row['group']] = (
                [int(row[f'accepted_{j}']) for j in range(nbins)],
                [int(row[f'total_{j}']) for j in range(nbins)],
            )
    for label, d in data.items():
        if any(c is None for c in d['counters']):
            raise ValueError(f'{label}: missing group counters')
        for g in groups:
            accepted, total = bins[label, g]
            d['accepted'].append(accepted)
            d['total'].append(total)
    with open(results / 'pooled-bins.csv', newline='') as stream:
        pooled = {}
        for row in csv.DictReader(stream):
            if [float(row['pt_lo']), float(row['pt_hi'])] != edges[int(row['bin']) : int(row['bin']) + 2]:
                raise ValueError(f'pooled-bins.csv: bin {row["bin"]} edges differ from highpt.json')
            pooled.setdefault(row['model'], []).append((int(row['accepted']), int(row['total'])))
    for label, d in data.items():
        if pooled[label] != list(
            zip(np.sum(d['accepted'], axis=0).tolist(), np.sum(d['total'], axis=0).tolist(), strict=True)
        ):
            raise ValueError(f'{label}: pooled-bins.csv differs from the sum of the groups')
    return {'meta': meta, 'groups': groups, 'edges': np.asarray(edges), 'models': data}


def pct(pair):
    return 100.0 * pair[0] / pair[1] if pair[1] else float('nan')


def interval(values):
    g = np.asarray(values, dtype=float)
    t = stats.t.ppf(0.975, len(g) - 1)
    half = t * g.std(ddof=1) / math.sqrt(len(g))
    return [round(float(g.mean() - half), 3), round(float(g.mean() + half), 3)]


def high(edges, accepted, total):
    m = edges[:-1] >= HIGH_PT_MIN
    return float(np.asarray(accepted, dtype=float)[m].sum()), float(np.asarray(total, dtype=float)[m].sum())


def subset(results, prefix):
    """The same results restricted to the groups whose name starts with prefix (e.g. 'paper/')."""
    keep = [i for i, g in enumerate(results['groups']) if g.startswith(prefix)]
    return {
        **results,
        'groups': [results['groups'][i] for i in keep],
        'models': {label: {k: [v[i] for i in keep] for k, v in d.items()} for label, d in results['models'].items()},
    }


def pooled(results, label):
    d = results['models'][label]
    out = {'events': int(sum(c['events'] for c in d['counters']))}
    for k in COUNTERS:
        out[k] = list(np.sum([c[k] for c in d['counters']], axis=0))
    out['accepted'] = np.sum(d['accepted'], axis=0)
    out['total'] = np.sum(d['total'], axis=0)
    return out


def model_summary(results, label):
    """Pooled metrics of one model, in the format of combined_compare.py's 'models' entries."""
    p, e = pooled(results, label), results['edges']
    a, n = high(e, p['accepted'], p['total'])
    bins = []
    for j in range(len(e) - 1):
        aa, nn = float(p['accepted'][j]), float(p['total'][j])
        q = aa / nn if nn else float('nan')
        bins.append(
            {
                'lo': float(e[j]),
                'hi': float(e[j + 1]),
                'accepted': aa,
                'total': nn,
                'percent': round(100 * q, 3) if nn else None,
                'binomial_err': round(100 * math.sqrt(q * (1 - q) / nn), 3) if nn else None,
            }
        )
    return {
        'events': p['events'],
        'technical_tight': round(pct(p['technical_tight']), 3),
        'technical_tight_counts': [float(x) for x in p['technical_tight']],
        'physics_hs_tight': round(pct(p['physics_hs_tight']), 3),
        'vl_fake': round(pct(p['vl_fake']), 4),
        'tight_8_100': round(pct((a, n)), 3),
        'tight_8_100_counts': [a, n],
        'tight_8_100_binomial_err': round(100 * math.sqrt(a / n * (1 - a / n) / n), 3),
        'bins': bins,
    }


def group_values(results, label):
    """Per-group technical tight, high-pT tight and very loose fake rate [%] of one model."""
    d, e = results['models'][label], results['edges']
    return {
        'technical_tight': [pct(c['technical_tight']) for c in d['counters']],
        'tight_8_100': [pct(high(e, a, n)) for a, n in zip(d['accepted'], d['total'], strict=True)],
        'vl_fake': [pct(c['vl_fake']) for c in d['counters']],
    }


def rates(results, label):
    """Unrounded pooled technical tight, high-pT tight and very loose fake rate [%] of one model."""
    p = pooled(results, label)
    return {
        'technical_tight': pct(p['technical_tight']),
        'tight_8_100': pct(high(results['edges'], p['accepted'], p['total'])),
        'vl_fake': pct(p['vl_fake']),
    }


def paired_unrounded(results, ref, new):
    """Unrounded pooled difference new - ref and 95% interval over the groups, per metric."""
    rr, rn = rates(results, ref), rates(results, new)
    gr, gn = group_values(results, ref), group_values(results, new)
    out = {}
    for k in rr:
        g = np.subtract(gn[k], gr[k])
        half = stats.t.ppf(0.975, len(g) - 1) * g.std(ddof=1) / math.sqrt(len(g))
        out[k] = {
            'diff': rn[k] - rr[k],
            'low': float(g.mean() - half),
            'high': float(g.mean() + half),
            'group_min': float(g.min()),
            'group_max': float(g.max()),
        }
    return out


def paired(results, ref, new):
    """Paired difference new - ref (combined_compare.py 'diffs' and 'bin_diffs' entries)."""
    mr, mn = model_summary(results, ref), model_summary(results, new)
    gr, gn = group_values(results, ref), group_values(results, new)
    diff = {'groups': len(results['groups'])}
    for k, digits in (('tight_8_100', 3), ('technical_tight', 3), ('vl_fake', 4)):
        diff[k] = [round(mn[k] - mr[k], digits), interval(np.subtract(gn[k], gr[k]))]
    e = results['edges']
    dr, dn = results['models'][ref], results['models'][new]
    pr, pn = pooled(results, ref), pooled(results, new)
    bins = []
    for j in range(len(e) - 1):
        g = [
            100 * (an[j] / nn[j] - ar[j] / nr[j])
            for ar, nr, an, nn in zip(
                np.asarray(dr['accepted'], dtype=float),
                np.asarray(dr['total'], dtype=float),
                np.asarray(dn['accepted'], dtype=float),
                np.asarray(dn['total'], dtype=float),
                strict=True,
            )
            if nr[j] and nn[j]
        ]
        if len(g) == len(results['groups']):
            lo, hi = interval(g)
            bins.append(
                {
                    'lo': float(e[j]),
                    'hi': float(e[j + 1]),
                    'mean': float(np.mean(g)),
                    'ci95': [lo, hi],
                    'pooled_diff': round(
                        100 * (pn['accepted'][j] / pn['total'][j] - pr['accepted'][j] / pr['total'][j]), 3
                    ),
                }
            )
    return diff, bins


def hists(results, label):
    """Pooled technical tight trackeff_vs_LogPt counts with empty flow bins (combined_compare.py 'hists' layout)."""
    p = pooled(results, label)
    return {
        'edges': results['edges'].tolist(),
        'accepted_flow': [0.0, *np.asarray(p['accepted'], dtype=float).tolist(), 0.0],
        'total_flow': [0.0, *np.asarray(p['total'], dtype=float).tolist(), 0.0],
    }
