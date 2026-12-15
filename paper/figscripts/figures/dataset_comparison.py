"""Render the three dataset-comparison panels from compact checked-in counts."""

import argparse
import json
from pathlib import Path

import numpy as np
import zstandard
from matplotlib.lines import Line2D

from figscripts.utils import style

ROOT = Path(__file__).resolve().parents[2] / 'results/dataset-comparison'
KEYS = {
    'all_hits/hit_eta': 'hits',
    'signal_hits/hit_eta': 'signal_hits',
    'charged_contributors/pt': 'charged_contributors',
    'charged_contributors/vertex_r_linear': 'charged_contributors',
}
COLORS = {'TrackML': '#d55e00', 'ColliderML': '#0072b2', 'ATLAS ITk': '#009e73'}


def load_counts(path):
    data = json.loads(zstandard.ZstdDecompressor().decompress(path.read_bytes()))
    if data.get('study') != 'dataset-comparison-three-panels-v1' or data.get('schema_version') != 1:
        raise ValueError('Unsupported dataset comparison snapshot')
    if set(data['datasets']) != {'TrackML', 'ColliderML'}:
        raise ValueError('Both datasets required')
    for dataset in data['datasets'].values():
        ids = dataset['event_ids']
        if not ids or len(set(ids)) != len(ids) or set(dataset['histograms']) != set(KEYS):
            raise ValueError('Invalid cohort or histogram contract')
        for key, total in KEYS.items():
            hist = dataset['histograms'][key]
            edges, counts = np.asarray(hist['edges']), np.asarray(hist['counts'])
            if len(edges) != len(counts) + 1 or not np.all(np.diff(edges) > 0):
                raise ValueError('Invalid bin edges')
            numbers = np.r_[counts, [hist[k] for k in ('underflow', 'overflow', 'nonfinite')]]
            if not np.isfinite(numbers).all() or np.any(numbers < 0) or np.any(numbers != np.floor(numbers)):
                raise ValueError('Invalid histogram counts')
            if numbers.sum() != dataset['totals'][total]:
                raise ValueError(f'Histogram total mismatch: {key}')
    return data


def render(snapshot, atlas, output):
    data = load_counts(snapshot)
    reference = json.loads(atlas.read_text())
    plt = style.setup()
    # Hit eta spans the full width; the two particle spectra share the lower row.
    fig = plt.figure(figsize=(style.PAGE, 5.2))
    grid = fig.add_gridspec(
        2, 2, height_ratios=(1, 1), left=0.1, right=0.985, top=0.83, bottom=0.085, hspace=0.42, wspace=0.3
    )
    axes = [fig.add_subplot(grid[0, :]), fig.add_subplot(grid[1, 0]), fig.add_subplot(grid[1, 1])]
    handles = []
    for name in ('TrackML', 'ColliderML'):
        dataset = data['datasets'][name]
        n = len(dataset['event_ids'])
        for population, linestyle, label in [('all_hits', '-', 'all hits'), ('signal_hits', ':', 'signal hits')]:
            hist = dataset['histograms'][f'{population}/hit_eta']
            total = dataset['totals'][KEYS[f'{population}/hit_eta']] / n
            handles.append(
                axes[0].stairs(
                    np.asarray(hist['counts']) / n / np.diff(hist['edges']),
                    hist['edges'],
                    color=COLORS[name],
                    linestyle=linestyle,
                    label=f'{name} {label}: {total / 1000:.1f}k',
                )
            )
        for ax, key in zip(axes[1:], ('charged_contributors/pt', 'charged_contributors/vertex_r_linear'), strict=True):
            hist = dataset['histograms'][key]
            ax.stairs(np.asarray(hist['counts']) / n / np.diff(hist['edges']), hist['edges'], color=COLORS[name])
    edges = np.asarray(reference['edges'])
    summed = np.asarray(reference['sum_per_event_per_bin'])
    if (
        len(edges) != len(summed) + 1
        or not np.all(np.diff(edges) > 0)
        or not np.isfinite(summed).all()
        or np.any(summed < 0)
    ):
        raise ValueError('Invalid ITk histogram')
    handles.append(
        axes[0].stairs(
            summed / np.diff(edges),
            edges,
            baseline=None,
            linestyle='-',
            color=COLORS['ATLAS ITk'],
            label=f'ATLAS ITk all hits: {summed.sum() / 1000:.1f}k',
        )
    )
    axes[0].set(
        xlabel=r'Hit $\eta$',
        ylabel=r'Hits / event / unit $\eta$',
        yscale='log',
        ylim=(100, 2e5),
        xlim=(-5, 5),
        xticks=[-4, -3, -2, -1, 0, 1, 2, 3, 4],
    )
    axes[1].set(
        xlabel=r'Particle $p_{\mathrm{T}}$ [GeV]',
        ylabel='Particles / event / GeV',
        xscale='log',
        yscale='log',
        xlim=(1e-4, 1e3),
    )
    axes[1].set_xticks([1e-4, 1e-2, 1, 100])
    axes[2].set(
        xlabel='Production radius [mm]',
        ylabel='Particles / event / mm',
        yscale='log',
        xlim=(0, 1100),
        xticks=[0, 250, 500, 750, 1000],
    )
    # Panel (a) carries its legend above the axes, so its label sits inside the empty top-left corner.
    axes[0].text(0.015, 0.95, '(a)', transform=axes[0].transAxes, va='top', fontsize=8)
    for label, ax in zip(('(b)', '(c)'), axes[1:], strict=True):
        ax.text(0, 1.02, label, transform=ax.transAxes, va='bottom', fontsize=8)
    sizes = [len(d['event_ids']) for d in data['datasets'].values()]
    if sizes[0] != sizes[1]:
        raise ValueError('Unequal cohort sizes')
    # Legend above panel (a), outside the axes, so it never covers the curves.
    axes[0].legend(
        handles=handles,
        loc='lower center',
        bbox_to_anchor=(0.5, 1.02),
        ncol=3,
        fontsize=7,
        title='Integrated hits / event (ITk: published pixel + strip clusters)',
        title_fontsize=7,
        columnspacing=1.5,
        frameon=False,
    )
    axes[1].legend(
        handles=[Line2D([], [], color=COLORS[name], label=name) for name in ('TrackML', 'ColliderML')],
        loc='upper right',
        fontsize=7,
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, bbox_inches=None)
    return fig


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--snapshot', type=Path, default=ROOT / 'counts.json.zst')
    parser.add_argument('--atlas', type=Path, default=ROOT / 'atlas-itk-fig09-pu200.json')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    render(args.snapshot, args.atlas, args.output)
