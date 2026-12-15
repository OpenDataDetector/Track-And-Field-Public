"""Refresh manuscript efficiency figures, metric tables and numeric result macros."""

import argparse
import json
import re
from pathlib import Path

import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, MaxNLocator, NullFormatter, ScalarFormatter

from figscripts.figures.d0_z0_efficiency import z0_panel
from figscripts.utils import diffeff, plot_helpers, style
from figscripts.utils.diffeff import render_differential
from figscripts.utils.model_names import (
    CKF_TRACKS,
    DYNKNN,
    GNN,
    GRAPH_MF,
    PAPER_TEST_EVENTS,
    ROPE_MF,
    WINDOW_2048,
    table_header,
)
from figscripts.utils.paper_requirements import DEFAULT_PATH, load_requirements, macro_prefix, validate_snapshot
from figscripts.utils.report_data import duplicate_rate, efficiency_bins, load_snapshot
from figscripts.utils.style import finish_comparison, model_handles
from figscripts.utils.training_labels import MODELS as MODELS
from figscripts.utils.training_labels import display_label, training_label

REQUIREMENTS = load_requirements(detailed=True)
DIFFERENTIAL = REQUIREMENTS['differential']
QUALITY = REQUIREMENTS['quality']
MATCHING = REQUIREMENTS['rates']['matching']
MACROS = REQUIREMENTS['rates']['macros']
BASELINE = REQUIREMENTS['rates']['baseline']
DETAILED = REQUIREMENTS['rates']['detailed']


def detailed_models(models, *, requirements=REQUIREMENTS):
    tags = {m['tag'] for m in requirements['models'] if 'detailed' in m['roles']}
    return [m for m in models if m['tag'] in tags]


def paper_models(models, *, requirements=REQUIREMENTS):
    specs = {m['source_label']: m for m in requirements['models'] if 'detailed' in m['roles']}
    return [
        {
            **m,
            'color': style.model_colour(specs[m['label']]),
            'marker': style.model_marker(specs[m['label']]),
            'plot_label': checkpoint_label(specs[m['label']]),
        }
        for m in models
        if m['label'] in specs
    ]


def checkpoint_label(spec):
    return display_label(spec['plot_label']) if 'plot_label' in spec else training_label(spec['source_label'])


def matching_tolerances(data, output, *, requirements=REQUIREMENTS):
    matching = requirements['rates']['matching']
    models = paper_models(data['models'], requirements=requirements)
    handles = [Line2D([], [], color=m['color'], marker=m['marker'], ls='none', label=m['plot_label']) for m in models]
    fig, axes = diffeff.plt.subplots(1, 2, figsize=(11, 5))
    for ax, selection in zip(axes, matching['selections'], strict=True):
        for i, model in enumerate(models):
            counts = [model['rates'][f'proto/{selection}/{p}']['efficiency'] for p in matching['working_points']]
            n = np.array([c['total'] for c in counts])
            y = np.array([c['accepted'] for c in counts]) / n
            ax.errorbar(
                np.arange(len(counts)) + (i - (len(models) - 1) / 2) * 0.08,
                100 * y,
                yerr=100 * np.sqrt(y * (1 - y) / n),
                fmt=model['marker'],
                color=model['color'],
                ms=4,
            )
        ax.set_xticks(
            range(len(matching['working_points'])), [plot_helpers.MATCH_LABELS[p] for p in matching['working_points']]
        )
        ax.set_ylabel('Efficiency [%]')
        ax.set_title('Inclusive physics' if selection == 'physics' else 'Hard scatter')
        low, high = ax.dataLim.intervaly
        if np.isfinite(low + high):
            span = max(high - low, 0.01)
            ax.set_ylim(low - 0.06 * span, high + 0.06 * span)
    finish_comparison(fig, handles, event_count=len(data['events']))
    fig.savefig(output)
    diffeff.plt.close(fig)


def prepare(data, *, requirements=REQUIREMENTS):
    differential = requirements['differential']
    sources = {m['label']: m for m in data['models']}
    models = []
    for spec in requirements['models']:
        label, name, family, tag = (spec[k] for k in ('source_label', 'label', 'family', 'tag'))
        source = sources[label]
        values = {}
        for key, rates in source['rates'].items():
            stage, selection, point = key.split('/')
            if stage != 'proto':
                continue
            values.setdefault(selection, {})[point] = {'rates': rates, 'bins': {}}
        if data.get('scope') != 'paper_controls' and differential['role'] in spec['roles']:
            for selection in differential['selections']:
                level = 'proto' + (f'[{selection}]' if selection != 'technical' else '')
                for point in differential['working_points']:
                    key = level + (f'@{point}' if point != 'very_loose' else '')
                    values[selection][point]['bins'] = {
                        h: efficiency_bins(source['histograms'][f'{key}/{h}']) for h in differential['histograms']
                    }
        models.append(
            dict(
                label=display_label(name),
                plot_label=checkpoint_label(spec),
                family=family,
                color=style.model_colour(spec),
                tag=tag,
                values=values,
                hollow=False,
                per_event=source['track_stats'].get('per_event', []),
            )
        )
    return models


def differential(models, selection, output, *, event_count=None, requirements=REQUIREMENTS):
    spec = requirements['differential']
    fig = render_differential(
        models,
        selection,
        event_count=event_count,
        histograms=spec['histograms'],
        working_points=tuple(zip(spec['working_points'], ('--', '-'), strict=True)),
    )
    fig.savefig(output)
    diffeff.plt.close(fig)


def multiplicity_bins(values):
    edges = np.linspace(min(map(min, values)) - 0.5, max(map(max, values)) + 0.5, 31)
    counts = [np.histogram(v, edges)[0] for v in values]
    if any(c.sum() != len(v) for c, v in zip(counts, values, strict=True)):
        raise ValueError('Multiplicity histogram lost events')
    return edges, counts


def measurement_bins(values):
    histograms = [{int(n): count for n, count in h.items()} for h in values]
    if any(not h or sum(h.values()) == 0 for h in histograms):
        raise ValueError('Cannot plot an empty measurement distribution')
    low = min(min(h) for h in histograms)
    high = max(max(h) for h in histograms)
    edges = np.arange(low, high + 2) - 0.5
    counts = [np.array([h.get(n, 0) for n in range(low, high + 1)]) for h in histograms]
    return edges, [c / c.sum() for c in counts]


def quality_panels(axes, models, data, *, requirements=REQUIREMENTS):
    quality = requirements['quality']
    sources = {m['label']: m for m in data['models']}
    labels = {m['tag']: m['source_label'] for m in requirements['models']}
    for ax, (metric, histogram) in zip(axes, quality['histograms'].items(), strict=True):
        for m in models:
            h = sources[labels[m['tag']]]['histograms'][f"{quality['level']}/{histogram}"]
            edges, y, err = map(np.asarray, (h['edges'], h['y'], h['error']))
            x = (edges[:-1] + edges[1:]) / 2
            if histogram.endswith('_vs_pT'):
                keep = edges[1:] > diffeff.PT_MIN
                x = np.sqrt(np.maximum(edges[:-1][keep], diffeff.PT_MIN) * edges[1:][keep])
                y, err = y[keep], err[keep]
            color = style.model_colour(m)
            ax.plot(x, y, color=color, lw=1.3, ls=style.model_linestyle(m))
            ax.fill_between(x, y - err, y + err, color=color, alpha=0.12, lw=0)
        coordinate = 'Seed' if quality.get('coordinate', 'truth') == 'seed' else 'Particle'
        if histogram.endswith('_vs_pT'):
            ax.set(xscale='log', xlim=(diffeff.PT_MIN, 100), xlabel=coordinate + r' $p_\mathrm{T}$ [GeV]')
            ax.xaxis.set_major_locator(FixedLocator([1, 2, 5, 10, 20, 50, 100]))
            ax.xaxis.set_major_formatter(ScalarFormatter())
            ax.xaxis.set_minor_formatter(NullFormatter())
        else:
            ax.set(xlim=(-3, 3), xlabel=coordinate + r' $\eta$')
        ax.set(ylabel='Mean fraction', title=f'Matched-track {metric}')
        ax.margins(y=0.06)


def legend_columns(handles):
    """Columns for a two-row legend."""
    return -(-len(handles) // 2)


def measurement_panel(ax, models, data, *, requirements=REQUIREMENTS):
    sources = {m['label']: m for m in data['models']}
    labels = {m['tag']: m['source_label'] for m in requirements['models']}
    values = [
        sources[labels[m['tag']]]['track_stats']['proto_measurements'][requirements['measurements']['group']]
        for m in models
    ]
    edges, counts = measurement_bins(values)
    for m, count in zip(models, counts, strict=True):
        ax.stairs(count, edges, color=style.model_colour(m), lw=1.3)
    ax.set(xlim=(edges[0], 20.5), ylim=(0, None), xlabel='Measurements per selected track', ylabel='Fraction of tracks')
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))


def detailed_figure(models, data, output, *, requirements=REQUIREMENTS, impact=False):
    """Headline PU200 figure: efficiency vs pT and eta, tracks per event, and efficiency vs |z0| or measurements per track."""
    differential = requirements['differential']
    extra = max(0, len(models) - 5)
    fig = diffeff.plt.figure(figsize=(style.PAGE, 5.6 + 0.2 * extra))
    grid = fig.add_gridspec(2, 2)
    pt = fig.add_subplot(grid[0, 0])
    eta = fig.add_subplot(grid[0, 1], sharey=pt)
    render_differential(
        models,
        'technical',
        axes=(pt, eta),
        histograms=differential['histograms'],
        working_points=tuple(zip(differential['working_points'], ('--', '-'), strict=True)),
    )
    eta.tick_params(labelleft=False)
    measurements = requirements.get('measurements')
    ax = fig.add_subplot(grid[1, 0] if measurements or impact else grid[1, :])
    edges, counts = multiplicity_bins([[r['n_prototracks'] for r in m['per_event']] for m in models])
    for m, count in zip(models, counts, strict=True):
        ax.stairs(count, edges, color=style.model_colour(m), lw=1.3)
    ax.set(xlim=(edges[0], edges[-1]), xlabel='Selected tracks per event', ylabel='Events per bin')
    if impact:
        # Tight efficiency against |z0| here; measurements per track go to pu200_quality.
        z0_panel(fig.add_subplot(grid[1, 1]))
    elif measurements:
        measurement_panel(fig.add_subplot(grid[1, 1]), models, data, requirements=requirements)
    handles = model_handles(models, markers=True, linestyles=False) + [
        Line2D([], [], color='black', ls=line, label=label)
        for line, label in (('--', 'Loose DM\n(efficiency)'), ('-', 'Tight DM\n(efficiency)'))
    ]
    fig.legend(handles=handles, loc='lower center', ncol=legend_columns(handles), columnspacing=1.0, handletextpad=0.5)
    fig.tight_layout(rect=(0, 0.12 + 0.02 * extra, 1, 1), h_pad=1.2, w_pad=0.8)
    fig.savefig(output)
    diffeff.plt.close(fig)


def quality_figure(models, data, output, *, requirements=REQUIREMENTS, measurements=False):
    """Appendix PU200 figure: completeness and purity of very-loosely matched tracks vs pT."""
    moved = bool(measurements and requirements.get('measurements'))
    fig, axes = diffeff.plt.subplots(1, 3 if moved else 2, figsize=(style.PAGE, 3.1 if moved else 3.6))
    quality_panels(axes[:2], models, data, requirements=requirements)
    if moved:
        measurement_panel(axes[2], models, data, requirements=requirements)
    handles = model_handles(models)
    fig.legend(handles=handles, loc='lower center', ncol=legend_columns(handles), columnspacing=1.0, handletextpad=0.5)
    fig.tight_layout(rect=(0, 0.19, 1, 1), w_pad=0.8)
    fig.savefig(output)
    diffeff.plt.close(fig)


def baseline_table(models, *, requirements=REQUIREMENTS):
    (selection,) = requirements['rates']['baseline']['selections']
    columns = [
        ('very_loose', 'efficiency'),
        ('very_loose', 'fake_rate'),
        ('very_loose', 'duplicate_rate'),
        ('tight', 'efficiency'),
    ]
    rows = [
        r'\begin{tabular}{lrrrrr}',
        r'\toprule',
        r' & \multicolumn{3}{c}{Loose DM [\%]} & \multicolumn{1}{c}{Tight DM [\%]} & \\',
        r'\cmidrule(lr){2-4}\cmidrule(lr){5-5}',
        r'Model & Efficiency & Fake rate & Duplicate rate & Efficiency & Tracks/event \\',
        r'\midrule',
    ]
    for m in models:
        # Model name only: every baseline has the same training events, and the training details are in the text.
        label = re.sub(r',\s*window\s*[\d,]+$', '', m['plot_label'].split('\n')[0])
        mean = np.mean([r['n_prototracks'] for r in m['per_event']])
        fields = [label]
        for point, metric in columns:
            # One rule per column (COLUMN_DIGITS), as in the selection tables.
            fields.append(
                plot_helpers.metric_cell(
                    m['values'][selection][point]['rates'], metric, digits=COLUMN_DIGITS[point, metric]
                )
            )
        rows.append(' & '.join([*fields, f'{mean:,.1f}'.replace(',', '{,}')]) + r' \\')
    return '\n'.join(rows + [r'\bottomrule', r'\end{tabular}']) + '\n'


def selections(models, output, *, event_count=None, requirements=REQUIREMENTS):
    """One axis: efficiency per truth selection; colour and marker give the model, fill gives the matching."""
    detailed = requirements['rates']['detailed']
    points = detailed['working_points']
    if len(points) != 2:
        raise ValueError('The selection comparison draws exactly two matchings')
    fills = dict(zip(points, ('white', None), strict=True))  # first (looser) matching hollow, second filled
    fig, ax = diffeff.plt.subplots(figsize=(style.PAGE, 3.4))
    names = detailed['selections']
    width = 0.7 / len(models)
    for i, m in enumerate(models):
        color, marker = style.model_colour(m), style.model_marker(m)
        x = np.arange(len(names)) + (i - (len(models) - 1) / 2) * width
        values = {}
        for point in points:
            rates = [plot_helpers.ratio(m['values'][s][point]['rates']['efficiency']) for s in names]
            values[point] = np.array(rates).T
        ax.vlines(x, values[points[1]][0], values[points[0]][0], color=color, lw=0.9, alpha=0.6)
        for point in points:
            y, err = values[point]
            ax.errorbar(
                x,
                y,
                yerr=err,
                fmt=marker,
                color=color,
                mec=color,
                mfc=fills[point] or color,
                ms=5,
                mew=1,
                capsize=0,
                lw=0.9,
            )
    ax.set_xticks(range(len(names)), [plot_helpers.SELECTIONS[s] for s in names])
    ax.set_xlim(-0.5, len(names) - 0.5)
    ax.grid(axis='x', visible=False)
    ax.set_ylabel('Track efficiency [%]')
    ax.legend(
        handles=[
            Line2D(
                [],
                [],
                color=style.model_colour(m),
                marker=style.model_marker(m),
                ls='none',
                ms=5,
                label=m['plot_label'].split('\n')[0],
            )
            for m in models
        ]
        + [Line2D([], [], ls='none', label=' ')] * (len(models) % 2)  # keeps the matchings in their own column
        + [
            Line2D(
                [],
                [],
                color='.3',
                marker='o',
                mfc=fills[p] or '.3',
                ls='none',
                ms=5,
                label=plot_helpers.MATCH_LABELS[p],
            )
            for p in points
        ],
        loc='upper center',
        bbox_to_anchor=(0.5, -0.1),
        ncol=4,
        columnspacing=1.2,
        handletextpad=0.3,
    )
    if event_count is not None:
        ax.text(
            0, 1.02, style.pu200_label(event_count).replace('\n', ' '), transform=ax.transAxes, va='bottom', fontsize=8
        )
    fig.tight_layout()
    fig.savefig(output)
    diffeff.plt.close(fig)


TABLE_LABELS = {
    'NewGNN': GNN,
    'EdgeGeo': GRAPH_MF,
    'FlexGeo': ROPE_MF,
    'DynKnn': DYNKNN,
    'MaskFormer': WINDOW_2048,
    'Published': CKF_TRACKS,
}


def pt_value(row, metric):
    _, _, targets, matched, duplicates = row
    if metric == 'efficiency':
        return f'{100 * matched / targets:.2f}' if targets else '--'
    value, _ = duplicate_rate(matched, duplicates)
    if value is None:
        return '--'
    return r'$<0.001$' if 0 < value < 0.000005 else f'{100 * value:.3f}'


def line(fields):
    return ' & '.join(fields) + r' \\'


def table(path, columns, rows):
    path.write_text(
        '\n'.join([r'\begin{tabular}{' + columns + '}', r'\toprule', *rows, r'\bottomrule', r'\end{tabular}']) + '\n'
    )


# Columns of the selection tables: (working point, metric, higher is better).
SELECTION_COLUMNS = [
    ('very_loose', 'efficiency', True),
    ('very_loose', 'fake_rate', False),
    ('very_loose', 'duplicate_rate', False),
    ('tight', 'efficiency', True),
]
# Decimals per column, shared by tab:baseline_metrics and the selection tables; the binomial error is rounded to the
# same decimal as its value.
COLUMN_DIGITS = {
    ('very_loose', 'efficiency'): 3,
    ('very_loose', 'fake_rate'): 3,
    ('very_loose', 'duplicate_rate'): 4,
    ('tight', 'efficiency'): 2,
}


def best_rows(models, sel):
    """Per column, the indices of the models with the best printed value (all of them if tied after rounding)."""
    best = []
    for point, metric, higher in SELECTION_COLUMNS:
        shown = [
            plot_helpers.shown_value(m['rates'][f'proto/{sel}/{point}'], metric, digits=COLUMN_DIGITS[point, metric])
            for m in models
        ]
        valid = [v for v in shown if v is not None]
        target = max(valid) if higher else min(valid)
        best.append({i for i, v in enumerate(shown) if v == target})
    return best


# Rows of tab:highpt_technical: the standard pT ranges of the paper, as bin ranges of the evaluator's
# trackeff_vs_LogPt axis (eleven logarithmic bins from 0.1 to 100 GeV, left-closed). The first row starts at the
# selection cut of 1 GeV, inside bin 3; the last two rows together are the high pT of Sec. 4 (8.1 to 100 GeV).
STANDARD_PT_ROWS = ((3, 5), (5, 7), (7, 8), (8, 11))
HISTOGRAM = 'trackeff_vs_LogPt'


def standard_pt_rows(histogram, *, pt_min=diffeff.PT_MIN):
    """Rows [low label, high label, targets, matched, 0] of one log-pT efficiency histogram in the standard ranges."""
    edges = np.asarray(histogram['edges'], dtype=float)
    accepted, total = (np.asarray(histogram[k], dtype=float) for k in ('accepted', 'total'))
    first = STANDARD_PT_ROWS[0][0]
    if (
        len(edges) != 12
        or not np.allclose(edges, np.logspace(-1, 2, 12))
        or total[:first].any()
        or not edges[first] < pt_min <= edges[first + 1]
    ):
        raise ValueError('Unexpected log-pT axis or selection cut')
    rows = []
    for lo, hi in STANDARD_PT_ROWS:
        low = f'{pt_min:g}' if lo == first else f'{edges[lo]:.1f}'
        high = f'{edges[hi]:g}' if hi == len(edges) - 1 else f'{edges[hi]:.1f}'
        rows.append([low, high, int(total[lo:hi].sum()), int(accepted[lo:hi].sum()), 0])
    return rows


def technical_pt_bins(data, logpt):
    """Per model tag and level ('proto', 'proto@tight'): the technical standard-pT rows. The histograms come from the
    snapshot; a model whose snapshot entry has none (VanillaMF) takes them from the log-pT companion file, which must
    be on the same events and agree with the snapshot for every other model."""
    if logpt['cohort_sha256'] != data['cohort_sha256'] or logpt['events'] != len(data['events']):
        raise ValueError('The log-pT counts are not on the events of the snapshot')
    out = {}
    for model in data['models']:
        out[model['tag']] = {}
        for level in ('proto', 'proto@tight'):
            key = f'{level}/{HISTOGRAM}'
            extra = {**logpt['models'][model['tag']][key], 'edges': logpt['edges']}
            stored = model['histograms'].get(key)
            if stored and any(stored[k] != extra[k] for k in ('accepted', 'total')):
                raise ValueError(f'{model["tag"]} {level}: log-pT counts differ from the snapshot')
            out[model['tag']][level] = standard_pt_rows(stored or extra)
    return out


def pt_range_macros(bins):
    """Numbers of the sentences built on tab:highpt_technical, with the orderings those sentences state."""

    def eff(tag, level, row):
        _, _, targets, matched, _ = bins[tag][level][row]
        return 100 * matched / targets

    ml = [tag for tag in bins if tag != 'Published']
    rows = range(len(STANDARD_PT_ROWS))
    high = [i for i, (lo, _) in enumerate(STANDARD_PT_ROWS) if lo >= 7]
    # "the CKF tracks are more efficient than every ML model at high pT" (tight DM)
    if any(eff(tag, 'proto@tight', i) >= eff('Published', 'proto@tight', i) for tag in ml for i in high):
        raise ValueError('An ML model reaches the CKF tracks at high pT')
    # "GraphMF-kNN is more efficient than the CKF tracks below high pT" (tight DM)
    if any(eff('DynKnn', 'proto@tight', i) <= eff('Published', 'proto@tight', i) for i in rows if i not in high):
        raise ValueError('GraphMF-kNN is not above the CKF tracks below high pT')
    # "the drop from loose to tight DM is larger in the lowest interval than in the highest" (CKF tracks)
    drops = [eff('Published', 'proto', i) - eff('Published', 'proto@tight', i) for i in (0, len(rows) - 1)]
    if drops[0] <= drops[1]:
        raise ValueError('The CKF loose-to-tight drop is not larger in the lowest interval')
    vanilla = [eff('MaskFormer', 'proto@tight', i) for i in rows]
    top = len(rows) - 1
    values = {
        'PtBinsCkfTightLowest': f'{eff("Published", "proto@tight", 0):.1f}',
        'PtBinsCkfTightHighest': f'{eff("Published", "proto@tight", top):.1f}',
        'PtBinsVanillaTightMin': f'{min(vanilla):.1f}',
        'PtBinsVanillaTightMax': f'{max(vanilla):.1f}',
        'PtBinsTopMin': bins['Published']['proto'][top][0],
        'PtBinsEdgeGeoLooseTop': f'{eff("EdgeGeo", "proto", top):.2f}',
        'PtBinsCkfLooseTop': f'{eff("Published", "proto", top):.2f}',
    }
    return [rf'\newcommand{{\{name}}}{{{value}}}' for name, value in values.items()]


def tables(data, out, logpt):
    models = data['models']
    if [m['tag'] for m in models] != list(TABLE_LABELS):
        raise ValueError('Unexpected PU200 table columns')
    technical_bins = technical_pt_bins(data, logpt)
    # The best value of each column is bold, decided within each selection block.
    for filename, selections, bold in [
        ('selection_metrics_technical', ['technical'], True),
        ('selection_metrics_appendix', ['physics', 'physics_hs'], True),
    ]:
        extra = ['Selection'] if len(selections) > 1 else []
        rows = [
            line([''] * (1 + len(extra)) + [r'\multicolumn{3}{c}{Loose DM [\%]}', r'Tight DM [\%]']),
            line([*extra, 'Model', 'Efficiency', 'Fake rate', 'Duplicate rate', 'Efficiency']),
            r'\midrule',
        ]
        for i, sel in enumerate(selections):
            if i:
                rows.append(r'\midrule')
            best = best_rows(models, sel) if bold else [set()] * len(SELECTION_COLUMNS)
            for j, m in enumerate(models):
                prefix = (
                    [({'physics': 'Physics', 'physics_hs': 'Hard scatter'}[sel] if j == 0 else '')] if extra else []
                )
                cells = [
                    plot_helpers.metric_cell(
                        m['rates'][f'proto/{sel}/{point}'],
                        metric,
                        digits=COLUMN_DIGITS[point, metric],
                        bold=j in winners,
                    )
                    for (point, metric, _), winners in zip(SELECTION_COLUMNS, best, strict=True)
                ]
                rows.append(line([*prefix, TABLE_LABELS[m['tag']], *cells]))
        table(out / (filename + '.tex'), 'l' * (1 + len(extra)) + 'rrrr', rows)
    for sel, filename in [('proto', 'highpt_technical'), ('proto[physics_hs]', 'highpt_hardscatter')]:
        technical = sel == 'proto'
        rows = [
            line(
                [
                    'Truth matching' if technical else 'Metric',
                    r'Truth $\pT$ [GeV]',
                    *(table_header(name) for name in TABLE_LABELS.values()),
                ]
            ),
            r'\midrule',
        ]
        for suffix, title in [('@tight', 'Tight DM'), ('', 'Loose DM')]:
            if not suffix:
                rows.append(r'\midrule')
            if not technical:
                rows.append(r'\multicolumn{8}{l}{\textit{' + title + r'}} \\')
            metrics = [('efficiency', title if technical else 'Efficiency')]
            if not technical:
                metrics.append(('duplicates', 'Duplicate rate'))
            for metric, name in metrics:
                if metric == 'duplicates':
                    rows.append(r'\addlinespace')
                # Technical table: the standard pT ranges. Hard-scatter table: the stored table bins (1, 2, 5, 15 and
                # 50 GeV); the snapshot has no hard-scatter duplicate counts on the log-pT axis.
                columns = [
                    technical_bins[m['tag']][sel + suffix] if technical else m['pt_bins'][sel + suffix] for m in models
                ]
                for j, group in enumerate(zip(*columns, strict=True)):
                    lo, hi = group[0][:2]
                    if any(r[:3] != group[0][:3] for r in group):
                        raise ValueError('Truth-pT intervals or target populations differ across models')
                    cells = [pt_value(r, metric) for r in group]
                    # the best value of each row is bold: highest efficiency, lowest duplicate rate
                    top = (min if metric == 'duplicates' else max)(cells, key=float)
                    cells = [rf'\textbf{{{c}}}' if c == top else c for c in cells]
                    rows.append(
                        line([(name if technical else name + r' [\%]') if not j else '', f'{lo}--{hi}', *cells])
                    )
        table(out / (filename + '.tex'), 'llrrrrrr', rows)
    return technical_bins


def fitted_models(models):
    return [
        {
            **m,
            'values': {
                'physics': {
                    'tight': {
                        'bins': {
                            name: efficiency_bins(m['histograms'][f'kf[physics]@tight/{name}'])
                            for name in diffeff.HISTOGRAMS
                        }
                    }
                }
            },
        }
        for m in models
    ]


def detailed_assets(data, models, output, logpt):
    technical_bins = tables(data, output, logpt)
    macros = [rf'\newcommand{{\DetailedPUEvents}}{{{PAPER_TEST_EVENTS:,}}}'.replace(',', '{,}')]
    macros += pt_range_macros(technical_bins)
    for model in data['models']:
        tag = macro_prefix(model['tag'])
        rates = model['rates']
        eff, _ = plot_helpers.ratio(rates['proto/technical/tight']['efficiency'])
        macros.append(rf'\newcommand{{\Detailed{tag}TightEfficiency}}{{{eff:.2f}}}')
        if tag in ('Acorn', 'EdgeGeo'):
            fake, _ = plot_helpers.ratio(rates['proto/technical/very_loose']['fake_rate'])
            macros.append(rf'\newcommand{{\Detailed{tag}FakeRate}}{{{fake:.2f}}}')
    (output / 'macros').mkdir(exist_ok=True)
    (output / 'macros/detailed.tex').write_text('\n'.join(macros) + '\n')
    sources = {m['tag']: m for m in data['models']}
    fitted = fitted_models([{**m, 'histograms': sources[m['tag']]['histograms']} for m in models])
    chart = render_differential(fitted, 'physics', working_points=(('tight', '-'),), event_count=len(data['events']))
    chart.savefig(output / 'fitted_physics_tight.pdf')
    diffeff.plt.close(chart)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--snapshot', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--requirements', type=Path, default=DEFAULT_PATH)
    parser.add_argument('--controls', type=Path, help='Matched historical controls for the separate filter study')
    args = parser.parse_args()
    data = load_snapshot(args.snapshot)
    requirements = load_requirements(args.requirements, detailed=bool(args.controls))
    if args.controls:
        if len(set(data['events'])) != len(data['events']) or any(
            [r['event_id'] for r in m['track_stats']['per_event']] != data['events'] for m in data['models']
        ):
            raise ValueError('Inconsistent detailed event cohort')
    else:
        validate_snapshot(data, requirements)
    models = prepare(data, requirements=requirements)
    detailed = detailed_models(models, requirements=requirements)
    args.output.mkdir(parents=True, exist_ok=True)
    differential(
        detailed,
        'physics',
        args.output / 'variations_physics.pdf',
        event_count=len(data['events']),
        requirements=requirements,
    )
    detailed_figure(detailed, data, args.output / 'pu200_comparison.pdf', requirements=requirements, impact=True)
    quality_figure(detailed, data, args.output / 'pu200_quality.pdf', requirements=requirements, measurements=True)
    matching_tolerances(data, args.output / 'matching_tolerances.pdf', requirements=requirements)
    selections(
        detailed, args.output / 'selection_comparison.pdf', event_count=len(data['events']), requirements=requirements
    )
    if args.controls:
        detailed_assets(
            data, detailed, args.output, json.loads(args.snapshot.with_name('logpt-pu200.json').read_text())
        )
    else:
        (args.output / 'selection_metrics.tabular.tex').write_text(
            plot_helpers.metrics_table(
                {'models': detailed},
                selections={s: plot_helpers.SELECTIONS[s] for s in requirements['rates']['detailed']['selections']},
                policies=[
                    (p, p.replace('_', ' ').capitalize()) for p in requirements['rates']['detailed']['working_points']
                ],
            )
        )
    baseline = {m['tag'] for m in requirements['models'] if 'baseline' in m['roles']}
    (args.output / 'baseline_metrics.tabular.tex').write_text(
        baseline_table([m for m in models if m['tag'] in baseline], requirements=requirements)
    )
    if args.controls:
        data = load_snapshot(args.controls)
        requirements = load_requirements(args.requirements)
        validate_snapshot(data, requirements)
        models = prepare(data, requirements=requirements)
    event_count = f'{len(data["events"]):,}'.replace(',', '{,}')
    macros = [
        '% Generated by paper_review_assets.py from the report snapshot; do not edit.',
        rf'\newcommand{{\NumEvaluationEventsFullPileup}}{{{event_count}}}',
    ]
    for m in models:
        if args.controls and m['family'] != 'acorn':
            continue
        macros.append(f'% {m["label"]}: efficiency percentages')
        selections_for_macros = ('technical',) if args.controls else requirements['rates']['macros']['selections']
        points_for_macros = ('tight',) if args.controls else requirements['rates']['macros']['working_points']
        for selection in selections_for_macros:
            for point in points_for_macros:
                value, _ = plot_helpers.ratio(m['values'][selection][point]['rates']['efficiency'])
                tag = (
                    macro_prefix(m['tag'])
                    + ('Technical' if selection == 'technical' else '')
                    + point.title().replace('_', '')
                    + 'Efficiency'
                )
                macros.append(rf'\newcommand{{\{tag}}}{{{value:.2f}}}')
    (args.output / 'macros').mkdir(exist_ok=True)
    (args.output / 'macros/results.tex').write_text('\n'.join(macros) + '\n')


if __name__ == '__main__':
    main()
