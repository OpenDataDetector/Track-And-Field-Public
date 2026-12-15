"""Track counts, detector quality profiles and resolutions, drawn from validated paper data."""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, MaxNLocator, NullFormatter, ScalarFormatter

from figscripts.utils import style
from figscripts.utils.kf_paper import MODEL_NAMES, WINDOWS
from figscripts.utils.model_names import PAPER_TEST_EVENTS

COLORS = dict(style.COLOURS, truth='black', published=style.COLOURS['reference'])
LINES = style.LINESTYLES


def histogram_counts(models):
    samples = [[np.asarray(m['tracks'][stage]) for stage in ('proto', 'fit')] for m in models]
    maximum = max(int(v.max()) for pair in samples for v in pair)
    edges = np.arange(0, max(50, int(np.ceil(maximum / 50)) * 50) + 1, 50)
    return edges, [[np.histogram(v, edges)[0] for v in pair] for pair in samples]


def curve(ax, hist, color, scale=1, linestyle='-'):
    edges, y, err = (np.asarray(hist[k], dtype=float) for k in ('edges', 'y', 'error'))
    ax.stairs(y * scale, edges, baseline=None, color=color, linestyle=linestyle)
    ax.errorbar(
        (edges[:-1] + edges[1:]) / 2,
        y * scale,
        yerr=err * scale,
        xerr=np.diff(edges) / 2,
        fmt='none',
        color=color,
        alpha=0.55,
        linewidth=0.7,
    )


def reference_ratio(numerator, denominator):
    a, b = np.asarray(numerator, dtype=float), np.asarray(denominator, dtype=float)
    return np.divide(a, b, out=np.full_like(a, np.nan), where=np.isfinite(b) & (b != 0))


def usable_resolution(hist):
    y, error = (np.asarray(hist[key], dtype=float) for key in ('y', 'error'))
    valid = np.isfinite(y) & np.isfinite(error) & (y > 0) & (error >= 0) & (error < y)
    return {**hist, 'y': np.where(valid, y, np.nan), 'error': np.where(valid, error, np.nan)}


def draw_multiplicity(ax, models):
    edges, counts = histogram_counts(models)
    for model, pair in zip(models, counts, strict=True):
        for values, line in zip(pair, ('--', '-'), strict=True):
            ax.stairs(values, edges, color=COLORS[model['family']], linestyle=line, linewidth=1.3)
    ax.set(xlim=(0, edges[-1]), ylim=(0, max(v.max() for pair in counts for v in pair) * 1.35))
    ax.legend(
        handles=[
            Line2D([], [], color='.3', linestyle=line, label=label)
            for line, label in [('--', 'Tracks'), ('-', 'Fitted tracks')]
        ],
        loc='upper center',
        frameon=False,
        fontsize=8,
    )
    ax.tick_params(labelsize=7)
    ax.set_xlabel('Tracks per event', fontsize=8)
    ax.set_ylabel('Events / 50 tracks', fontsize=8)


def draw_resolution(ax, lower, models, reference, window, parameter, scale):
    maxima, relative = [], []
    key = f'reswidth_{parameter}_vs_eta'
    ref = usable_resolution(reference['windows'][window]['histograms'][key])
    for model in models:
        family = model['family']
        hist = usable_resolution(model['windows'][window]['histograms'][key])
        curve(ax, hist, COLORS[family], scale=scale, linestyle=LINES.get(family, '-'))
        upper = (np.asarray(hist['y']) + np.asarray(hist['error'])) * scale
        maxima.extend(upper[np.isfinite(upper)])
        if model is not reference:
            values = reference_ratio(hist['y'], ref['y'])
            relative.extend(values[np.isfinite(values)])
            lower.stairs(values, hist['edges'], baseline=None, color=COLORS[family], linestyle=LINES.get(family, '-'))
    return maxima, relative


def label_pt_axis(ax, xlabel):
    ax.set(xscale='log', xlim=(1, 100), xlabel=xlabel)
    ax.xaxis.set_major_locator(FixedLocator([1, 2, 5, 10, 20, 50, 100]))
    ax.xaxis.set_major_formatter(ScalarFormatter())
    ax.xaxis.set_minor_formatter(NullFormatter())


def ratio_panel(fig, cell, xlabel):
    grid = cell.subgridspec(2, 1, height_ratios=[2.4, 1], hspace=0.08)
    ax = fig.add_subplot(grid[0])
    lower = fig.add_subplot(grid[1], sharex=ax)
    ax.tick_params(labelbottom=False, labelsize=7)
    lower.tick_params(labelsize=7)
    lower.axhline(1, color='.5', linestyle='--', lw=0.6)
    lower.set(xlabel=xlabel, ylabel='ML / truth')
    lower.yaxis.label.set_size(8)
    return ax, lower


def split_momentum_axes(fig, axes, models):
    profiles = [
        [usable_resolution(m['windows'][window]['histograms']['reswidth_qopt_rel_vs_eta']) for m in models]
        for window in WINDOWS
    ]
    for column in profiles:
        for hist in column:
            y, err = hist['y'] * 100, hist['error'] * 100
            visible = (y - err >= 0.55) & (y + err <= 6) & ((y + err < 1.30) | (y - err > 1.36))
            if not np.all(visible | ~np.isfinite(y)):
                return False
    for ax, column in zip(axes, profiles, strict=True):
        split = ax.get_subplotspec().subgridspec(2, 1, height_ratios=[1, 2.5], hspace=0.15)
        ax.set_subplotspec(split[1])
        cap = fig.add_subplot(split[0], sharex=ax)
        for model, hist in zip(models, column, strict=True):
            curve(cap, hist, COLORS[model['family']], scale=100, linestyle=LINES.get(model['family'], '-'))
        cap.set_title(ax.get_title(), fontsize=9)
        ax.set_title('')
        cap.set(ylim=(1.36, 6), yticks=[2, 4, 6])
        ax.set(ylim=(0.55, 1.30), yticks=[0.6, 0.8, 1, 1.2])
        cap.tick_params(labelbottom=False, bottom=False, labelsize=7)
        ax.tick_params(top=False)
        box = ax.get_position()
        ax.yaxis.label.set_y((cap.get_position().y1 - box.y0) / (2 * box.height))
        for segment, side, y in [(cap, 'bottom', 0), (ax, 'top', 1)]:
            segment.spines[side].set_visible(False)
            segment.plot(
                [0],
                [y],
                ls='none',
                marker=[(-1, -0.5), (1, 0.5)],
                markersize=6,
                color='.25',
                transform=segment.transAxes,
                clip_on=False,
            )
    return True


def finish(fig, data, output, stem):
    # The track-count figure uses line style for the stage, so its models differ by colour only.
    handles = [
        Line2D(
            [],
            [],
            color=COLORS[m['family']],
            ls='-' if stem == 'kf-paper-draft' else LINES.get(m['family'], '-'),
            label=MODEL_NAMES[m['family']],
        )
        for m in data['models']
    ]
    fig.legend(handles=handles, loc='upper center', ncol=len(handles), fontsize=8)
    label_y = 0.86 if stem == 'kf-paper-draft' else 0.925
    fig.text(0.13, label_y, f"PU200 · {PAPER_TEST_EVENTS:,} test events", fontsize=7)
    fig.savefig(output / (stem + '.pdf'), bbox_inches=None)
    if stem == 'kf-paper-draft':
        fig.savefig(output / (stem + '.png'), dpi=200, bbox_inches=None)
    plt.close(fig)


def quality_vs_pt(ax, data, metric):
    edges = np.asarray(data['edges'])
    x = np.sqrt(edges[:-1] * edges[1:])
    for family, record in data['models'].items():
        values = record['metrics'][metric]
        mean = np.asarray(values['counts']) / record['tracks']
        color = COLORS[family]
        ax.plot(x, mean, color=color, ls=LINES.get(family, '-'))
        ax.fill_between(x, np.maximum(0, mean - values['error']), mean + values['error'], color=color, alpha=0.12, lw=0)
    label_pt_axis(ax, r'Fitted track $p_\mathrm{T}$ [GeV]')


def render(data, output):
    models, settings = data['models'], data['settings']
    style.setup()
    output.mkdir(parents=True, exist_ok=True)
    reference = next(m for m in models if m['family'] == 'truth')
    fig, ax = plt.subplots(figsize=(style.PAGE, 2.35))
    fig.subplots_adjust(left=0.13, right=0.98, bottom=0.21, top=0.77)
    draw_multiplicity(ax, models)
    finish(fig, data, output, 'kf-paper-draft')

    fig = plt.figure(figsize=(style.PAGE, 5.1))
    grid = fig.add_gridspec(2, 2, left=0.13, right=0.98, top=0.86, bottom=0.09, wspace=0.43, hspace=0.53)
    pt = data['quality_pt']
    for row, (prefix, region) in enumerate([('', 'Full detector'), ('longstrip_', 'Long strips')]):
        for col, metric in enumerate(('nHoles', 'nOutliers')):
            ax = fig.add_subplot(grid[row, col])
            quality_vs_pt(ax, pt, prefix + metric)
            ax.set(title=f'{region} · {metric[1:].lower()}', ylabel='Mean per track', ylim=(0, None))
    finish(fig, data, output, 'kf-quality-profiles')

    fig = plt.figure(figsize=(style.PAGE, 7.3))
    grid = fig.add_gridspec(2, 2, left=0.13, right=0.98, top=0.87, bottom=0.08, wspace=0.43, hspace=0.42)
    axes, ratios = [], []
    for row in range(2):
        panels = [ratio_panel(fig, grid[row, col], r'Truth $\eta$') for col in range(2)]
        axes.append([ax for ax, _ in panels])
        ratios.append([lower for _, lower in panels])
    for row, (parameter, ylabel, scale) in enumerate(
        [
            ('d0', r'$\sigma(\Delta d_0)$ [$\mu$m]', 1000),  # residuals in mm; micrometres as in tab:kf_resolutions
            ('qopt_rel', 'Relative ' + r'$q/p_\mathrm{T}$' + '\nwidth [%]', 100),
        ]
    ):
        maxima, relative = [], []
        for col, window in enumerate(WINDOWS):
            ax, lower = axes[row][col], ratios[row][col]
            upper, ratios_to_ref = draw_resolution(ax, lower, models, reference, window, parameter, scale)
            maxima.extend(upper)
            relative.extend(ratios_to_ref)
            lo, hi = settings['windows'][window]
            letter = chr(ord('a') + row * 2 + col)
            ax.set_title(f'({letter}) Truth $p_\\mathrm{{T}}$ {lo:g}–{hi:g} GeV', fontsize=9)
            ax.set_ylabel(ylabel, fontsize=8)
        axes[row][1].sharey(axes[row][0])
        if parameter == 'qopt_rel':
            if not split_momentum_axes(fig, axes[row], models):
                ticks = MaxNLocator(nbins=6, steps=[1, 2, 5, 10]).tick_values(0, max(maxima))
                axes[row][0].set_yticks(ticks)
                axes[row][0].set_ylim(0, ticks[-1])
        else:
            axes[row][0].set_ylim(0, max(maxima) * 1.15)
            axes[row][0].yaxis.set_major_locator(MaxNLocator(nbins=4, prune='lower'))
        span = max(max(abs(np.asarray(relative) - 1)) * 1.1, 0.02)
        for lower in ratios[row]:
            lower.set_ylim(1 - span, 1 + span)
    finish(fig, data, output, 'kf-resolutions')
