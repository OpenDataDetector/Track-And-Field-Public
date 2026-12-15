"""Shared differential-efficiency renderer and legacy report-to-file wrapper."""

import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, NullFormatter, ScalarFormatter

from figscripts.utils import common, plot_helpers, style

plt = style.setup()
ROWS = ('very loose', 'tight')
HISTOGRAMS = ('trackeff_vs_LogPt', 'trackeff_vs_eta')
PT_MIN = 1.0


def points(bins, histogram):
    """Use populated bins; clip the first logarithmic bin at the selection cut."""
    b = {key: np.asarray(value) for key, value in bins.items()}
    keep = b['total'] > 0
    if histogram == 'trackeff_vs_LogPt':
        keep &= b['hi'] > PT_MIN
    b = {key: value[keep] for key, value in b.items()}
    x = (
        np.sqrt(np.maximum(b['lo'], PT_MIN) * b['hi'])
        if histogram == 'trackeff_vs_LogPt'
        else 0.5 * (b['lo'] + b['hi'])
    )
    return x, b


def _points(bundle, tol, hist):
    bins = common.binned(bundle, common.LEVELS[tol], hist)
    return (None, None) if bins is None else points(bins, hist)


def draw_efficiency(ax, bins, histogram, *, color, alpha=0.12, **line_options):
    x, b = points(bins, histogram)
    ax.fill_between(x, b['eff'] - b['err'], np.minimum(b['eff'] + b['err'], 1), color=color, alpha=alpha, lw=0)
    ax.plot(x, b['eff'], color=color, lw=1.3, **line_options)
    return b


def label_efficiency_axes(axes):
    axes[0].set_xscale('log')
    axes[0].set_xlim(PT_MIN, 100)
    axes[0].xaxis.set_major_locator(FixedLocator([1, 2, 5, 10, 20, 50, 100]))
    axes[0].xaxis.set_major_formatter(ScalarFormatter())
    axes[0].xaxis.set_minor_formatter(NullFormatter())
    axes[0].set_xlabel(r'Particle $p_\mathrm{T}$ [GeV]')
    axes[1].set_xlim(-3, 3)
    axes[1].set_xlabel(r'Particle $\eta$')


def render(series, *, annotation=None):
    """Draw prepared series with bins[row][histogram], returning an unsaved figure."""
    fig, axes = plt.subplots(2, 2, figsize=(style.PAGE, 4.6), sharex='col', sharey='row')
    handles = []
    for s in series:
        colour = s.get('colour', style.COLOURS[s['fam']])
        marker = s.get('marker', style.MARKERS.get(s['fam'], 'o'))
        face = 'white' if s.get('hollow') else colour
        for r, tol in enumerate(ROWS):
            for c, hist in enumerate(HISTOGRAMS):
                bins = s['bins'].get(tol, {}).get(hist)
                if bins is None:
                    continue
                draw_efficiency(
                    axes[r, c],
                    bins,
                    hist,
                    color=colour,
                    alpha=0.18,
                    marker=marker,
                    ms=3.2,
                    mfc=face,
                    mec=colour,
                    mew=0.9,
                    markevery=1 if c == 0 else 3,
                )
        handles.append(
            Line2D([], [], color=colour, marker=marker, mfc=face, mec=colour, mew=0.9, lw=1.3, label=s['label'])
        )
    for r, tol in enumerate(ROWS):
        axes[r, 0].set_ylim(0, 1.05)
        axes[r, 0].set_ylabel(f'Efficiency, {tol} [%]')
        style.percent_axis(axes[r, 0])
        axes[r, 1].set_xlim(-3, 3)
    label_efficiency_axes(axes[1])
    if annotation:
        fig.text(0.12, 0.99, annotation, ha='left', va='top', fontsize=10)
    if handles:
        fig.legend(handles=handles, loc='lower center', ncol=min(len(handles), 3))
    fig.tight_layout(rect=(0, 0.07, 1, 0.91 if annotation else 1), h_pad=0.6, w_pad=0.8)
    return fig


def draw(name, series, caption, label):
    """Legacy API: read reports and write PDF, provenance JSON and caption TeX."""
    prov = common.Provenance(name)
    prepared, missing, meta = [], [], None
    for s in series:
        bundle = common.load_hists(s['dir'])
        if bundle is None:
            missing.append(s)
            continue
        meta = meta or bundle.get('eval_kwargs', {})
        bins = {}
        for tol in ROWS:
            bins[tol] = {}
            for hist in HISTOGRAMS:
                _, b = _points(bundle, tol, hist)
                if b is None:
                    continue
                bins[tol][hist] = b
                for lo, hi, a, n in zip(b['lo'], b['hi'], b['accepted'], b['total'], strict=True):
                    prov.add(
                        s['dir'] + '/histograms.pkl',
                        series=s['label'],
                        level=common.LEVELS[tol],
                        histogram=hist,
                        bin=[float(lo), float(hi)],
                        accepted=float(a),
                        total=float(n),
                    )
        prepared.append({**s, 'bins': bins})
    fig = render(prepared)
    try:
        if missing:
            text = '; '.join(f"placeholder: {s['label']}, pending {s['pending']}" for s in missing)
            for ax in fig.axes:
                if len(missing) == len(series):
                    common.placeholder(ax, text)
                else:
                    ax.text(
                        0.02,
                        0.04,
                        text,
                        transform=ax.transAxes,
                        fontsize=6,
                        color='#444444',
                        bbox={'facecolor': '#eeeeee', 'edgecolor': 'none'},
                    )
        common.FIG.mkdir(exist_ok=True)
        fig.savefig(common.FIG / f'{name}.pdf')
        prov.write()
        common.write_tex(name, caption(meta or {}, missing), label, wide=True)
    finally:
        plt.close(fig)
    return meta, missing


def render_differential(
    models,
    selection,
    *,
    loose_point='very_loose',
    axes=None,
    working_points=None,
    histograms=HISTOGRAMS,
    event_count=None,
):
    style.setup()
    standalone = axes is None
    if standalone:
        fig, axes = plt.subplots(1, 2, figsize=(style.PAGE, 4.2), sharey=True)
    else:
        fig = axes[0].figure
    working_points = working_points or ((loose_point, '--'), ('tight', '-'))
    lows, highs = [], []
    for m in models:
        color = style.model_colour(m)
        for point, line in working_points:
            for ax, name in zip(axes, histograms, strict=True):
                b = draw_efficiency(
                    ax,
                    m['values'][selection][point]['bins'][name],
                    name,
                    color=color,
                    ls=line,
                    marker=style.model_marker(m),
                    ms=3,
                    markevery=2,
                    mfc=color if line == '-' else 'white',
                    mec=color,
                    mew=0.8,
                )
                lows.extend(b['eff'] - b['err'])
                highs.extend(b['eff'] + b['err'])
    low, high = min(lows), max(highs)
    pad = 0.06 * max(high - low, 0.001)
    axes[0].set_ylim(low - pad, high + pad)
    axes[0].set_ylabel(f'{selection.capitalize()} efficiency [%]')
    style.percent_axis(axes[0])
    label_efficiency_axes(axes)
    if standalone:
        handles = style.model_handles(models, markers=True, linestyles=False) + [
            Line2D([], [], color='black', ls=line, label=plot_helpers.MATCH_LABELS[point])
            for point, line in working_points
        ]
        style.finish_comparison(fig, handles, event_count=event_count)
    return fig
