"""Pre-fit technical tight efficiency against truth |d0| and |z0| in two pT ranges, PU200 test events."""

import argparse
import csv
from pathlib import Path

import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter

from figscripts.utils import style
from figscripts.utils.model_names import CKF_TRACKS, DYNKNN, GNN, GRAPH_MF, ROPE_MF

COUNTS = Path(__file__).resolve().parents[2] / 'results/appendix/d0_z0_efficiency.csv'
MODELS = {
    'Published tracks': ('reference', CKF_TRACKS),
    'GNN FastWalkthrough': ('acorn', GNN),
    'EdgeGeo dynamic kNN': ('edgegeo_dynknn', DYNKNN),
    'EdgeGeo': ('edgegeo', GRAPH_MF),
    'FlexGeo': ('box', ROPE_MF),
}
PT_RANGES = {'pt1to10': r'$1 \leq p_\mathrm{T} < 10$ GeV', 'pt10up': r'$p_\mathrm{T} \geq 10$ GeV'}
AXES = {'abs_d0': r'Particle $|d_0|$ [mm]', 'abs_z0': r'Particle $|z_0|$ [mm]'}
MIN_TARGETS = 100


def z0_panel(ax):
    """Tight efficiency against |z0| for all technical particles (both pT ranges summed), on one axis."""
    with COUNTS.open() as stream:
        rows = [r for r in csv.DictReader(stream) if r['axis'] == 'abs_z0']
    for model, (family, _) in MODELS.items():
        bins = {}
        for r in rows:
            if r['model'] == model:
                n, k = bins.get((float(r['low_mm']), float(r['high_mm'])), (0, 0))
                bins[float(r['low_mm']), float(r['high_mm'])] = (n + int(r['targets']), k + int(r['tight_matched']))
        cells = [(low, high, n, k) for (low, high), (n, k) in sorted(bins.items()) if n >= MIN_TARGETS]
        low, high, n, k = (np.array(c, dtype=float) for c in zip(*cells, strict=True))
        y = k / n
        se = 100 * np.sqrt(y * (1 - y) / n)
        colour = style.COLOURS[family]
        ax.fill_between((low + high) / 2, 100 * y - se, 100 * y + se, color=colour, alpha=0.18, lw=0)
        ax.plot((low + high) / 2, 100 * y, color=colour, marker=style.MARKERS.get(family, 'o'), ms=4)
    ax.set(xlim=(0, 200), xlabel=AXES['abs_z0'], ylabel='Tight efficiency [%]')


def render(output):
    with COUNTS.open() as stream:
        rows = list(csv.DictReader(stream))
    plt = style.setup()
    fig, axes = plt.subplots(2, 2, figsize=(style.PAGE, 4.9), sharex='col', sharey='col')
    for i, (pt, pt_label) in enumerate(PT_RANGES.items()):
        for j, axis in enumerate(AXES):
            ax = axes[i, j]
            for model, (family, _) in MODELS.items():
                cells = [
                    r
                    for r in rows
                    if (r['axis'], r['pt_range'], r['model']) == (axis, pt, model) and int(r['targets']) >= MIN_TARGETS
                ]
                low, high, n, k, se = (
                    np.array([float(r[c]) for r in cells])
                    for c in ('low_mm', 'high_mm', 'targets', 'tight_matched', 'tight_se_pp')
                )
                # log axis: geometric bin centre; the bin that starts at zero is drawn at half its upper edge
                x = np.where(low > 0, np.sqrt(low * high), high / 2) if axis == 'abs_d0' else (low + high) / 2
                y = 100 * k / n
                colour = style.COLOURS[family]
                ax.fill_between(x, y - se, y + se, color=colour, alpha=0.18, lw=0)
                ax.plot(x, y, color=colour, marker=style.MARKERS.get(family, 'o'), ms=4)
            ax.text(0.04, 0.06, pt_label, transform=ax.transAxes)
    axes[0, 0].set(xscale='log', ylim=(62, 98))
    axes[0, 0].xaxis.set_major_formatter(FuncFormatter(lambda v, _: f'{v:g}'))
    axes[0, 1].set(xlim=(0, 200), ylim=(10, 100))
    for j, label in enumerate(AXES.values()):
        axes[1, j].set_xlabel(label)
    fig.supylabel('Technical tight efficiency [%]', fontsize=9.5, x=0.015)
    fig.legend(
        handles=[
            Line2D([], [], color=style.COLOURS[f], marker=style.MARKERS.get(f, 'o'), ms=4, label=name)
            for f, name in MODELS.values()
        ],
        loc='lower center',
        ncol=5,
        columnspacing=1.2,
    )
    fig.tight_layout(rect=(0.01, 0.055, 1, 1), w_pad=1.2, h_pad=0.8)
    fig.savefig(output)
    plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    render(parser.parse_args().output)
