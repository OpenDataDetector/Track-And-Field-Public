"""Plot two matched hit-filter calibrations; no threshold interpolation or ROC claim."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from atlasify import atlasify

from figscripts.utils.model_names import GRAPH_FILTER, VANILLA_FILTER
from figscripts.utils.report_data import load_snapshot
from figscripts.utils.training_labels import format_training_label


def render(paths, output, *, paper_style=False):
    records = [load_snapshot(path) for path in paths]
    events = [{e['event_id']: e for e in r['per_event']} for r in records]
    assert events[0].keys() == events[1].keys()
    ids = sorted(events[0])
    for event in ids:
        for key in ('raw_hits', 'signal_hits'):
            assert events[0][event][key] == events[1][event][key]
    plt.rcParams.update(
        {
            'font.size': 11,
            'axes.titlesize': 12,
            'axes.labelsize': 11,
            'xtick.labelsize': 10,
            'ytick.labelsize': 10,
            'legend.fontsize': 9,
        }
    )
    if paper_style:
        plt.rcParams.update(
            {
                'font.size': 9,
                'axes.titlesize': 9,
                'axes.labelsize': 9,
                'xtick.labelsize': 8,
                'ytick.labelsize': 8,
                'legend.fontsize': 7,
            }
        )
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))
    if paper_style:
        fig.set_size_inches(6.18, 3.6)
    result = []
    for i, (name, color) in enumerate(((GRAPH_FILTER, '#0077BB'), (VANILLA_FILTER, '#CC3311'))):
        config = records[i]['training_config']
        events_trained = config['events'] if 'events' in config else config['run_config']['data']['events']
        label = format_training_label(name, records[i]['checkpoint_step'], events_trained)
        rows = [events[i][e] for e in ids]
        recall = np.array([r['kept_signal_hits'] / r['signal_hits'] for r in rows]) * 100
        kept = np.array([r['kept_hits'] / r['raw_hits'] for r in rows]) * 100
        axes[0].scatter(recall, kept, color=color, s=12, alpha=0.55, rasterized=True, label=label)
        sums = {k: sum(r[k] for r in rows) for k in ('raw_hits', 'kept_hits', 'signal_hits', 'kept_signal_hits')}
        axes[0].plot(
            100 * sums['kept_signal_hits'] / sums['signal_hits'],
            100 * sums['kept_hits'] / sums['raw_hits'],
            marker='*',
            ms=13,
            color=color,
            mec='black',
        )
        edges = np.linspace(0, 160000, 33)
        counts, _ = np.histogram([r['kept_hits'] for r in rows], edges)
        axes[1].stairs(counts, edges / 1000, color=color, label=label)
        result.append(
            dict(
                label=label,
                **sums,
                recall_percent=100 * sums['kept_signal_hits'] / sums['signal_hits'],
                retained_percent=100 * sums['kept_hits'] / sums['raw_hits'],
                retained_mean=sums['kept_hits'] / len(ids),
            )
        )
    axes[0].set_xlabel('Signal-hit efficiency [%]')
    axes[0].set_ylabel('Retained hits [%]')
    axes[1].set_xlabel('Retained hits per event [thousands]')
    axes[1].set_ylabel('Events per bin')
    axes[0].set_title('Calibrated operating points')
    axes[1].set_title('Retained-hit multiplicity')
    for ax in axes:
        if paper_style:  # no brand stamp in the paper; the sample sits in the corner of each panel
            ax.text(
                0.03,
                0.97,
                r'ColliderML $t\bar{t}$, PU200' + f'\n{len(ids)} calibration events',
                transform=ax.transAxes,
                va='top',
                fontsize=7,
            )
            low, high = ax.get_ylim()
            ax.set_ylim(low, high + 0.3 * (high - low))
        else:
            atlasify(
                subtext=rf'$t\bar{{t}}$, PU200, {len(ids)} calibration events',
                axes=ax,
                brand='ColliderML',
                font_size=11,
                label_font_size=10,
                sub_font_size=8,
            )
        if ax.get_legend() is not None:
            ax.get_legend().remove()
        ax.grid(alpha=0.15)
    fig.legend(*axes[0].get_legend_handles_labels(), loc='lower center', ncol=2)
    fig.tight_layout(rect=(0, 0.16 if paper_style else 0.13, 1, 1))
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output)
    output.with_suffix('.json').write_text(json.dumps(result, indent=2) + '\n')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--graph', type=Path, required=True)
    p.add_argument('--published', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--paper-style', action='store_true')
    a = p.parse_args()
    render([a.graph, a.published], a.output, paper_style=a.paper_style)
