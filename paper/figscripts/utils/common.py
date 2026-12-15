"""Shared readers for the physics figures: pre-fit (ACTS proto level) efficiency from the evaluation outputs on
disk, binomial errors, the provenance record and the placeholder panel. No KF level is ever read here.

Run the figure scripts through paper/plot.py in an environment with the paper-test dependencies (boost_histogram is
needed to unpickle histograms.pkl):

  python paper/plot.py <name>
"""

import json
import os
from pathlib import Path

from matplotlib.patches import Rectangle

from figscripts.utils.paper_paths import PAPER

HERE = Path(__file__).resolve().parent
from tracking_core import summary  # noqa: E402

FIG = PAPER / 'fig'
FIGTEX = PAPER / 'figures'
RUNS = Path(os.path.expandvars('$RUN_ROOT'))
REPORTS = RUNS / 'reports'
PU200 = REPORTS / 'acts-wp/pu200/min7'

# ACTS proto level per matching tolerance. 'proto' is the default (very loose) matcher, as in make_tables.py.
LEVELS = {'very loose': 'proto', 'loose': 'proto@loose', 'tight': 'proto@tight', 'perfect': 'proto@perfect'}
PRE_FIT = set(LEVELS.values())


class Provenance:
    """Rows of (series, level, quantity, accepted, total, source) for every plotted number of one figure."""

    def __init__(self, name):
        self.name = name
        self.rows = []

    def add(self, source, **fields):
        path = Path(source)
        fields['source'] = str(path.relative_to(RUNS)) if path.is_relative_to(RUNS) else str(path)
        self.rows.append(fields)

    def write(self):
        FIG.mkdir(exist_ok=True)
        out = {
            'figure': f'fig/{self.name}.pdf',
            'script': f'figscripts/figures/{self.name}.py',
            'run_root': str(RUNS),
            'rows': self.rows,
        }
        (FIG / f'{self.name}.json').write_text(json.dumps(out, indent=1) + '\n')


def _check(level):
    if level not in PRE_FIT:
        raise ValueError(f'{level} is not a pre-fit level')


def load_hists(directory):
    path = Path(directory) / 'histograms.pkl'
    if not path.exists():
        return None
    return summary.load_bundle(path)


def binned(bundle, level, name, *, sample='input', selection='technical'):
    """Bin centres, edges, efficiency, binomial error, accepted and total for one efficiency histogram."""
    _check(level)
    return summary.binned(bundle, level, name, sample=sample, selection=selection)


def inclusive(directory, level):
    """Inclusive pre-fit efficiency (accepted, total) from summary.json, None when the level is not there."""
    _check(level)
    path = Path(directory) / 'summary.json'
    if not path.exists():
        return None
    result = summary.efficiency(path, level, selection='technical')
    return None if result is None else {**result, 'source': path}


def pareto_dir(arm, minimum=7):
    """Evaluation directory of a PU20 / PU50 frontier arm (reports/pareto-v1/batch*/acts/min<minimum>/<arm>), or
    None when no batch has scored it yet."""
    hits = sorted(REPORTS.glob(f'pareto-v1/batch*/acts/min{minimum}/{arm}/summary.json'))
    return str(hits[-1].parent) if hits else None


def eval_kwargs(directory):
    bundle = load_hists(directory)
    return None if bundle is None else bundle.get('eval_kwargs', {})


def placeholder(ax, text):
    """Grey box marking data that is not available yet."""
    ax.add_patch(
        Rectangle((0.03, 0.3), 0.94, 0.4, transform=ax.transAxes, facecolor='#dddddd', edgecolor='#888888', zorder=10)
    )
    ax.text(
        0.5,
        0.5,
        text,
        transform=ax.transAxes,
        ha='center',
        va='center',
        fontsize=6.5,
        color='#444444',
        wrap=True,
        zorder=11,
    )


def write_tex(name, caption, label, wide=False, width=None):
    """LaTeX snippet for one figure. Captions carry no dashes."""
    if '--' in caption or '\u2014' in caption or '\u2013' in caption:
        raise ValueError('dash in caption')
    env = 'figure'  # one-column iopart layout; figures are drawn at their printed size (style.py)

    FIGTEX.mkdir(exist_ok=True)
    (FIGTEX / f'{name}.tex').write_text(
        f'% Written by figscripts/figures/{name}.py; do not edit by hand.\n'
        f'\\begin{{{env}}}\n\\centering\n\\adjustbox{{max width=\\textwidth}}{{\\includegraphics{{fig/{name}}}}}\n'
        f'\\caption{{{caption}}}\n\\label{{{label}}}\n\\end{{{env}}}\n'
    )
