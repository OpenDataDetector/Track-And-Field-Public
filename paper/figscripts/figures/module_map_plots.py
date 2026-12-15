"""Plot saved module-map counts without Acorn, PyTorch or graph files."""

import argparse
from pathlib import Path

import numpy as np


def edge_counts(pt, retained, bins):
    pt, retained, bins = np.asarray(pt), np.asarray(retained, dtype=bool), np.asarray(bins)
    if pt.shape != retained.shape or not np.all(np.isfinite(pt)):
        raise ValueError('Invalid truth-edge arrays')
    result = {'total': np.histogram(pt, bins)[0].tolist(), 'kept': np.histogram(pt[retained], bins)[0].tolist()}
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


PANEL = (0.49 * 6.18, 2.45)  # inches: one of two side-by-side panels at 0.49\textwidth, printed size
MAP_STYLES = [('meanrms4', 'Original map', 'truth', 's'), ('new_cuts', 'Selected map', 'acorn', 'o')]


def pt_counts(data):
    """Pooled kept/total per pT bin for both maps, from a condensed summary or from per-event rows."""
    if 'maps' in data:
        return data['events'], {
            name: (np.asarray(data['maps'][name]['kept']), np.asarray(data['maps'][name]['total']))
            for name in ('meanrms4', 'new_cuts')
        }
    rows = data['events']
    for row in rows:
        validate_pair(row['meanrms4'], row['new_cuts'])
    return len(rows), {
        name: (np.sum([r[name]['kept'] for r in rows], axis=0), np.sum([r[name]['total'] for r in rows], axis=0))
        for name in ('meanrms4', 'new_cuts')
    }


def binomial_profile(kept, total):
    """Efficiency and binomial standard error per bin; empty bins are undefined."""
    kept, total = np.asarray(kept, dtype=float), np.asarray(total, dtype=float)
    eff = np.divide(kept, total, out=np.full(total.shape, np.nan), where=total > 0)
    err = np.sqrt(np.divide(eff * (1 - eff), total, out=np.full(total.shape, np.nan), where=total > 0))
    return eff, err


def sample_label(ax, text, right=False):
    ax.text(
        0.97 if right else 0.03,
        0.97,
        text,
        transform=ax.transAxes,
        va='top',
        ha='right' if right else 'left',
        fontsize=8,
        multialignment='right' if right else 'left',
    )


def plot_pt(data, output, sample):
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FixedLocator, NullFormatter

    from figscripts.utils import style
    from figscripts.utils.model_names import PAPER_TEST_EVENTS

    _, counts = pt_counts(data)
    bins = np.asarray(data['pt_bins_gev'])
    centers = np.sqrt(bins[:-1] * bins[1:])
    with plt.rc_context():
        style.setup()
        fig, ax = plt.subplots(figsize=PANEL, layout='constrained')
        for (key, label, colour, marker), shift in zip(MAP_STYLES, (0.97, 1.03), strict=True):
            color = style.COLOURS[colour]
            eff, err = binomial_profile(*counts[key])
            ax.errorbar(
                centers * shift,
                100 * eff,
                yerr=100 * err,
                color=color,
                marker=marker,
                ms=3.5,
                lw=0,
                elinewidth=1,
                capsize=0,
                label=label,
                zorder=3,
            )
            ax.stairs(100 * eff, bins, color=color, lw=0.8, alpha=0.6, baseline=None)
        ax.set(
            xscale='log', xlabel=r'$p_\mathrm{T}$ [GeV]', ylabel='Target-edge efficiency [%]', xlim=(bins[0], bins[-1])
        )
        ax.xaxis.set_major_locator(FixedLocator([1, 2, 5, 10, 20, 50]))
        ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f'{v:g}'))
        ax.xaxis.set_minor_formatter(NullFormatter())
        low, high = ax.get_ylim()
        ax.set_ylim(low - 0.3 * (high - low), high + 0.1 * (high - low))
        sample_label(ax, f'{sample}\n{PAPER_TEST_EVENTS:,} test events', right=True)
        ax.legend(loc='lower center', ncol=2, handletextpad=0.2, columnspacing=1.0)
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
    if [int(r['event_id']) for r in rows] != ids or [r['event'] for r in reference] != ids:
        raise ValueError('Deployed map does not match the Pareto cohort')
    totals = [r['target_total'] for r in rows]
    if totals != [r['target_total'] for r in reference]:
        raise ValueError('Deployed map has different truth denominators')
    return {
        'efficiency': 100 * sum(r['target_kept'] for r in rows) / sum(totals),
        'mean_edges': float(np.mean([r['graph_edges'] for r in rows])),
    }


def plot_pareto(data, output, sample):
    import matplotlib.pyplot as plt

    from figscripts.utils import style

    points = pareto_points(data)
    events = len(data['selection']['confirmation_ids'])
    with plt.rc_context():
        style.setup()
        fig, ax = plt.subplots(figsize=PANEL, layout='constrained')
        for arm, label, colour in [('old', '10 cuts', 'truth'), ('full', '14 cuts', 'acorn')]:
            color = style.COLOURS[colour]
            rows = [p for p in points if p['arm'] == arm]
            front = frontier(rows)
            ax.scatter(
                [p['mean_edges'] / 1e6 for p in rows],
                [p['efficiency'] for p in rows],
                color=color,
                alpha=0.35,
                s=6,
                lw=0,
                rasterized=True,
            )
            ax.plot(
                [p['mean_edges'] / 1e6 for p in front],
                [p['efficiency'] for p in front],
                color=color,
                marker='o',
                markersize=2,
                lw=1.2,
                label=label,
            )
        ref = data['confirmation_reference']
        ax.scatter(
            [ref['mean_edges'] / 1e6],
            [ref['efficiency']],
            marker='*',
            color='black',
            s=55,
            lw=0,
            label='Original map',
            zorder=5,
        )
        if 'deployed' in data:
            deployed = deployed_point(data)
            ax.scatter(
                [deployed['mean_edges'] / 1e6],
                [deployed['efficiency']],
                marker='D',
                color='black',
                lw=0,
                s=22,
                label='Selected map',
                zorder=6,
            )
        ax.set(xlabel=r'Candidate edges per event [$10^6$]', ylabel='Target-edge efficiency [%]', ylim=(98.95, 99.95))
        sample_label(ax, f'{sample}\n{events:,} validation events')
        ax.legend(loc='lower right', handletextpad=0.3, borderaxespad=0.1)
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
