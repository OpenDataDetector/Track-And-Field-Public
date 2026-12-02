"""Plot saved module-map counts without Acorn, PyTorch or graph files."""
import argparse
from pathlib import Path

import numpy as np


def edge_counts(pt, retained, bins):
    pt, retained, bins = np.asarray(pt), np.asarray(retained, dtype=bool), np.asarray(bins)
    if pt.shape != retained.shape or not np.all(np.isfinite(pt)):
        raise ValueError('Invalid truth-edge arrays')
    result = {'total': np.histogram(pt, bins)[0].tolist(),
              'kept': np.histogram(pt[retained], bins)[0].tolist()}
    for name, mask in [('underflow', pt < bins[0]), ('overflow', pt > bins[-1])]:
        result[f'{name}_total'] = int(mask.sum())
        result[f'{name}_kept'] = int((mask & retained).sum())
    return result


def validate_pair(left, right):
    if left['event_id'] != right['event_id']:
        raise ValueError('Mismatched event IDs')
    if left['truth_sha256'] != right['truth_sha256'] or left['total'] != right['total']:
        raise ValueError('Mismatched truth population')


def pooled_profile(rows):
    total = np.asarray([r['total'] for r in rows]).sum(axis=0)
    kept = np.asarray([r['kept'] for r in rows]).sum(axis=0)
    return np.divide(kept, total, out=np.full(total.shape, np.nan), where=total > 0)


def frontier(points):
    result, best = [], -np.inf
    for point in sorted(points, key=lambda p: (p['mean_edges'], -p['efficiency'])):
        if point['efficiency'] > best:
            result.append(point)
            best = point['efficiency']
    return result


def bootstrap_profile(rows, seed=20261021, draws=4000):
    kept = np.asarray([r['kept'] for r in rows])
    total = np.asarray([r['total'] for r in rows])
    rng = np.random.default_rng(seed)
    profiles = []
    for _ in range(draws):
        index = rng.integers(0, len(rows), len(rows))
        den = total[index].sum(axis=0)
        profiles.append(np.divide(kept[index].sum(axis=0), den,
                                  out=np.full(den.shape, np.nan), where=den > 0))
    return np.nanpercentile(profiles, [2.5, 97.5], axis=0)


def plot_pt(data, output, sample):
    import matplotlib.pyplot as plt

    from figscripts.utils import style

    rows = data['events']
    for row in rows:
        validate_pair(row['meanrms4'], row['new_cuts'])
    bins = np.asarray(data['pt_bins_gev'])
    centers = (bins[:-1] + bins[1:]) / 2
    with plt.rc_context():
        style.setup()
        fig, ax = plt.subplots(figsize=(style.PAGE, 3.8), layout='constrained')
        for key, label, color in [('meanrms4', 'Fixed RMS=4 map, original cuts', '#0072B2'),
                                  ('new_cuts', 'Selected map, 14 cuts', '#D55E00')]:
            counts = [row[key] for row in rows]
            eff = pooled_profile(counts)
            low, high = bootstrap_profile(counts)
            ax.hlines(100 * eff, bins[:-1], bins[1:], color=color, label=label)
            ax.vlines(centers, 100 * low, 100 * high, color=color)
        ax.set(xscale='log', xlabel=r'$p_T$ [GeV]', ylabel='Target-edge efficiency [%]',
               xlim=(bins[0], bins[-1]))
        ax.text(.03, .97, f'{sample}\n{len(rows):,} test events', transform=ax.transAxes, va='top')
        ax.margins(y=.25)
        ax.legend(loc='lower right')
        output.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output)
        plt.close(fig)


def pareto_points(data):
    ids = data['selection']['confirmation_ids']
    if set(ids) & set(data['selection']['tuning_ids']):
        raise ValueError('Tuning and confirmation overlap')
    points, denominators = [], None
    for point in data['points']:
        rows = point['confirmation']['events']
        if [r['event'] for r in rows] != ids:
            raise ValueError('Mismatched Pareto event IDs')
        totals = [r['target_total'] for r in rows]
        if denominators is None:
            denominators = totals
        if totals != denominators:
            raise ValueError('Mismatched Pareto truth populations')
        efficiency = 100 * sum(r['target_kept'] for r in rows) / sum(totals)
        mean_edges = float(np.mean([r['edges'] for r in rows]))
        if not np.isclose(efficiency, point['confirmation']['efficiency'], rtol=0, atol=1e-10):
            raise ValueError('Saved Pareto efficiency does not match counts')
        if not np.isclose(mean_edges, point['confirmation']['mean_edges'], rtol=0, atol=1e-8):
            raise ValueError('Saved Pareto graph size does not match counts')
        points.append({'arm': point['arm'], 'efficiency': efficiency, 'mean_edges': mean_edges})
    return points


def deployed_point(data):
    rows = data['deployed']['events']
    ids = data['selection']['confirmation_ids']
    reference = data['confirmation_reference_events']
    if ([int(r['event_id']) for r in rows] != ids
            or [r['event'] for r in reference] != ids):
        raise ValueError('Deployed map does not match the Pareto cohort')
    totals = [r['target_total'] for r in rows]
    if totals != [r['target_total'] for r in reference]:
        raise ValueError('Deployed map has different truth denominators')
    return {'efficiency': 100 * sum(r['target_kept'] for r in rows) / sum(totals),
            'mean_edges': float(np.mean([r['graph_edges'] for r in rows]))}


def plot_pareto(data, output, sample):
    import matplotlib.pyplot as plt

    from figscripts.utils import style

    points = pareto_points(data)
    with plt.rc_context():
        style.setup()
        fig, ax = plt.subplots(figsize=(style.PAGE, 3.8), layout='constrained')
        for arm, label, color in [('old', 'Original 10 cuts', '#0072B2'), ('full', 'All 14 cuts', '#D55E00')]:
            rows = [p for p in points if p['arm'] == arm]
            front = frontier(rows)
            ax.scatter([p['mean_edges'] / 1e6 for p in rows], [p['efficiency'] for p in rows],
                       color=color, alpha=.2, s=12, rasterized=True)
            ax.plot([p['mean_edges'] / 1e6 for p in front], [p['efficiency'] for p in front],
                    color=color, marker='o', markersize=3, label=label)
        ref = data['confirmation_reference']
        ax.scatter([ref['mean_edges'] / 1e6], [ref['efficiency']], marker='*', color='black',
                   s=90, label='Fixed RMS=4 map, original cuts', zorder=5)
        if 'deployed' in data:
            deployed = deployed_point(data)
            ax.scatter([deployed['mean_edges'] / 1e6], [deployed['efficiency']], marker='D',
                       color='black', edgecolor='black', linewidth=.8, s=55,
                       label='Selected map, 14 cuts', zorder=6)
        ax.set(xlabel=r'Mean graph edges [$10^6$]', ylabel='Target-edge efficiency [%]', ylim=(98.95, 99.95))
        ax.text(.03, .97, f'{sample}\n200 confirmation events', transform=ax.transAxes, va='top')
        ax.legend(loc='lower right')
        output.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output)
        plt.close(fig)


def main():
    from figscripts.utils.report_data import load_snapshot

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('kind', choices=['pt', 'pareto'])
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--sample', required=True)
    args = parser.parse_args()
    data = load_snapshot(args.input)
    (plot_pt if args.kind == 'pt' else plot_pareto)(data, args.output, args.sample)


if __name__ == '__main__':
    main()
