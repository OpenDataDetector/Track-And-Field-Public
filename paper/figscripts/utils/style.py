"""Shared figure style for the paper, following the HEP4M paper style (hep4m/performance/paper_style.py): no figure
titles (the caption carries that information), one colour per model family across every figure, DejaVu Sans with its
own mathtext, frameless legends, a light grid, inward ticks.

Figures are drawn at their printed size (iopart 12pt text width = 446.4 pt = 6.18 in) and included at that width,
so the font sizes below are the printed sizes."""

import matplotlib
from matplotlib.lines import Line2D

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

TEXTWIDTH = 6.18  # inches, iopart 12pt \textwidth
PAGE = TEXTWIDTH  # full-width figure
COLUMN = 0.62 * TEXTWIDTH  # single-panel figure, included at 0.62\textwidth
COLUMN_FRACTION = 0.62

# One colour per model family: published MaskFormer crimson, Acorn purple,
# published ColliderML reconstruction black, truth ceilings grey.
# The EdgeGeo variants share a blue hue family (navy, sky) and the FlexGeo variants a green one (green, light green);
# a variant also differs from its parent by line style (LINESTYLES) and marker (MARKERS). The set
# acorn, edgegeo, edgegeo_dynknn, box, flexgeo_edgefilter, window_rope, window passes the dataviz palette validator
# (light mode, all pairs; worst CVD pair window/box at Delta E 7.1, deutan, legal with the marker encoding).
COLOURS = {
    'edgegeo': '#1f4e9e',  # edge-aware graph encoder
    'box': '#23824a',  # geometric box in (phi, eta) + RoPE
    'band': '#1f9e8f',  # band in phi
    'edgegeo_dynknn': '#5ab4f0',
    'flexgeo_edgefilter': '#7fc97f',  # FlexGeo behind the edge-aware filter
    'window_rope': '#e08a3c',  # rank window + RoPE
    'window': '#d1495b',  # published rank window
    'acorn': '#8e6fc6',  # GNN4ITk / Acorn
    'acorn_alt': '#8e6fc6',  # second Acorn track builder when two are shown
    'reference': '#000000',  # published ColliderML Parquet tracks
    'truth': '#8b909b',  # truth ceilings
}
MARKERS = {
    'edgegeo': 'o',
    'box': 's',
    'band': 'D',
    'window_rope': '^',
    'window': 'v',
    'acorn': 'P',
    'acorn_alt': 'X',
    'truth': 'x',
    'edgegeo_dynknn': 'D',
    'flexgeo_edgefilter': 'd',
}
LINESTYLES = {'edgegeo_dynknn': '--', 'flexgeo_edgefilter': '--'}
# Model variants that share a family with their parent but carry their own style.
VARIANTS = {'DynKnn': 'edgegeo_dynknn', 'FlexGeoEdgeFilter': 'flexgeo_edgefilter'}
# Stage colours for time breakdowns: neutral, distinct from the family colours.
STAGES = {
    'encoder': '#4c566a',
    'decoder': '#a3b1c6',
    'other': '#e5e9f0',
    'forward': '#4c566a',
    'loss': '#88a0b8',
    'matcher': '#c27c5a',
    'backward': '#d8dee9',
}


def family(arm):
    """Model family of a run or prediction-set name."""
    name = arm.lower()
    if 'edgegeo' in name or 'graphmf' in name or 'edge-aware' in name:
        return 'edgegeo'
    if 'flexgeo' in name or 'ropemf' in name or 'box' in name:
        return 'box'
    if 'band' in name:
        return 'band'
    if 'window' in name and ('rope' in name and 'norope' not in name):
        return 'window_rope'
    if 'window' in name:
        return 'window'
    if 'acorn' in name:
        return 'acorn'
    return 'truth'


def setup():
    plt.rcParams.update(
        {
            'font.family': 'sans-serif',
            'font.sans-serif': ['DejaVu Sans'],
            'mathtext.fontset': 'dejavusans',
            'font.size': 9,
            'axes.labelsize': 9.5,
            'axes.titlesize': 9,
            'legend.fontsize': 8,
            'xtick.labelsize': 8.5,
            'ytick.labelsize': 8.5,
            'axes.spines.top': False,
            'axes.spines.right': False,
            'axes.linewidth': 0.8,
            'axes.grid': True,
            'grid.alpha': 0.25,
            'grid.linewidth': 0.6,
            'legend.frameon': False,
            'legend.handlelength': 1.6,
            'legend.borderaxespad': 0.3,
            'lines.linewidth': 1.5,
            'lines.markersize': 4,
            'xtick.direction': 'in',
            'ytick.direction': 'in',
            'figure.dpi': 150,
            'savefig.dpi': 300,
            'savefig.bbox': 'tight',
            'savefig.pad_inches': 0.02,
            'pdf.fonttype': 42,
        }
    )
    return plt


def percent_axis(ax, axis='y'):
    """Label an efficiency axis in percent (data are fractions)."""
    from matplotlib.ticker import FuncFormatter

    formatter = FuncFormatter(lambda v, _: f'{100 * v:.0f}')
    (ax.yaxis if axis == 'y' else ax.xaxis).set_major_formatter(formatter)


def pu200_label(event_count):
    unit = 'event' if event_count == 1 else 'events'
    return 'ColliderML\n' + r'$t\bar{t}$, PU200, ' + f'{event_count:,} {unit}'


def finish_comparison(fig, handles, *, event_count=None, height=4.2):
    fig.set_size_inches(PAGE, height)
    if event_count is not None:
        fig.text(0.12, 0.99, pu200_label(event_count), va='top')
    fig.legend(handles=handles, loc='lower center', ncol=2)
    fig.tight_layout(rect=(0, 0.32 if len(handles) > 4 else 0.26, 1, 0.88), w_pad=0.8)


def model_handles(models, *, markers=False, linestyles=True):
    return [
        Line2D(
            [],
            [],
            color=model_colour(m),
            ls=model_linestyle(m) if linestyles else '-',
            marker=model_marker(m) if markers else None,
            ms=3.5,
            label=m['plot_label'],
        )
        for m in models
    ]


def model_key(model):
    """Style key of a paper model: its variant key when it has one, else its family."""
    return VARIANTS.get(model.get('tag'), model['family'])


def model_colour(model):
    """A named variant takes its style colour; otherwise an explicit colour wins over the family colour."""
    if model.get('tag') in VARIANTS:
        return COLOURS[VARIANTS[model['tag']]]
    return model.get('color', COLOURS[model['family']])


def model_linestyle(model):
    return LINESTYLES.get(model_key(model), '-')


def model_marker(model):
    return MARKERS.get(model_key(model), 'o')
