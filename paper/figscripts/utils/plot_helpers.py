"""Shared plot styling and table formatting; no file-writing entrypoint."""

import numpy as np
from atlasify import atlasify

from figscripts.utils import style
from figscripts.utils.report_data import duplicate_rate

plt = style.setup()
MATCH_LABELS = {'very_loose': 'Loose DM', 'loose': '75% purity', 'tight': 'Tight DM', 'perfect': 'Perfect'}
POLICIES = [('very_loose', 'Loose DM'), ('tight', 'Tight DM')]
SELECTIONS = {'physics': 'Physics', 'physics_hs': 'Hard scatter', 'technical': 'Technical'}


def ratio(entry):
    a, n = entry['accepted'], entry['total']
    if not 0 <= a <= n or n <= 0:
        raise ValueError('Invalid ratio counts')
    p = a / n
    return 100 * p, 100 * np.sqrt(p * (1 - p) / n)


def stamp(ax, sample, events):
    atlasify(
        subtext=f'{sample}, {events:,} events',
        axes=ax,
        brand='ColliderML',
        font_size=13,
        label_font_size=11,
        sub_font_size=9,
        enlarge=1.0,
    )


def latency_plot(data, sample, events):
    fig, ax = plt.subplots(figsize=(style.PAGE, 3.7))
    colors = [style.COLOURS[k] for k in ('acorn', 'window_rope', 'edgegeo', 'box')]
    for i, ((label, points), color) in enumerate(zip(data['latency']['highlight'].items(), colors, strict=True)):
        y = np.array([p['median_ms'] for p in points])
        err = np.array([[p['median_ms'] - p['p16_ms'] for p in points], [p['p84_ms'] - p['median_ms'] for p in points]])
        ax.errorbar(
            np.arange(len(points)) + (i - 1.5) * 0.04, y, yerr=err, fmt='o-', color=color, capsize=3, label=label
        )
    ax.set_xticks([0, 1, 2], ['Production reference', 'Compile + precision', 'Custom filter kernel'])
    ax.set_ylabel('Resident component latency [ms]')
    ax.set_ylim(0, 440)
    stamp(ax, sample, events)
    ax.set_title('H100 NVL')
    ax.legend(loc='upper right')
    fig.tight_layout()
    return fig


def metric_percent(rates, metric):
    """Value and binomial error in percent; None for a duplicate rate without matched tracks."""
    entry = rates[metric]
    if metric == 'duplicate_rate':
        value, error = duplicate_rate(rates['efficiency']['accepted'], entry['accepted'])
        return None if value is None else (100 * value, 100 * error)
    return ratio(entry)


def cell_digits(metric, error, *, one_figure=False):
    """Decimals of a table cell. With one_figure the error is rounded to one significant figure and the value to the
    same decimal; otherwise the precision follows the error, with at least two decimals (three for duplicates)."""
    if one_figure:
        if not error > 0:
            raise ValueError('One-significant-figure cells need a positive error')
        digits = -int(np.floor(np.log10(error)))
        if round(error, digits) >= 10 ** (1 - digits):  # 0.0096 rounds to 0.01, one figure at one decimal fewer
            digits -= 1
        return max(digits, 0)
    digits = 3 if metric == 'duplicate_rate' else 2
    if error:
        digits = max(digits, -int(np.floor(np.log10(error))))
    return digits


def metric_cell(rates, metric, *, one_figure=False, two_decimals=False, digits=None, bold=False):
    """Value and error in percent, ``$value\\pm error$``; the value in bold math with bold. With two_decimals, value
    and error both have two decimals and the error is at least 0.01. With digits, value and error are both rounded to
    that many decimals, trailing zeros kept, the error not floored."""
    pair = metric_percent(rates, metric)
    if pair is None:
        return '--'
    value, error = pair
    if digits is not None:
        number = f'{value:.{digits}f}'
        if bold:
            number = rf'\mathbf{{{number}}}'
        return rf'${number}\pm{error:.{digits}f}$'
    if two_decimals:
        number = f'{value:.2f}'
        if bold:
            number = rf'\mathbf{{{number}}}'
        return rf'${number}\pm{max(round(error, 2), 0.01):.2f}$'
    digits = cell_digits(metric, error, one_figure=one_figure)
    number = f'{value:.{digits}f}'
    if bold:
        number = rf'\mathbf{{{number}}}'
    return rf'${number}\pm{error:.{digits}f}$'


def shown_value(rates, metric, *, one_figure=False, digits=None):
    """The value as printed by metric_cell, as a float (None for '--'), to rank cells after rounding."""
    pair = metric_percent(rates, metric)
    if pair is None:
        return None
    value, error = pair
    return round(value, cell_digits(metric, error, one_figure=one_figure) if digits is None else digits)


def metrics_table(data, *, selections=SELECTIONS, policies=POLICIES):
    rows = []
    for selection, title in selections.items():
        for index, model in enumerate(data['models']):
            selection_label = rf'\multirow{{{len(data["models"])}}}{{*}}{{{title}}}' if index == 0 else ''
            fields = [selection_label, model['label']]
            for point, _ in policies:
                for metric in ('efficiency', 'fake_rate', 'duplicate_rate'):
                    fields.append(metric_cell(model['values'][selection][point]['rates'], metric))
            rows.append(' & '.join(fields) + r' \\')
        rows.append(r'\midrule')
    content = '\n'.join(rows[:-1])
    return (
        '\\begin{tabular}{llrrrrrr}\n\\toprule\n'
        'Selection & Model & \\multicolumn{3}{c}{Loose DM [\\%]} & \\multicolumn{3}{c}{Tight DM [\\%]} \\\\\n'
        ' & & Efficiency & Fake rate & Duplicate rate & Efficiency & Fake rate & Duplicate rate \\\\\n\\midrule\n'
        + content
        + '\n\\bottomrule\n\\end{tabular}\n'
    )
