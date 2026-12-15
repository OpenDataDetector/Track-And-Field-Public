"""Draw one technical calibration panel."""

import numpy as np
from matplotlib.colors import to_rgb
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.ticker import MaxNLocator

from figscripts.utils import style
from figscripts.utils.calibration_zoom import choose_detail
from figscripts.utils.model_names import CKF_TRACKS, DYNKNN, GRAPH_MF, ROPE_MF, WINDOW_512, WINDOW_2048

# One marker per series, so that the EdgeGeo and FlexGeo variants differ by marker as well as by colour.
MARKERS = {
    'edgegeo': style.MARKERS['edgegeo'],
    'flexgeo': style.MARKERS['box'],
    'edgegeo_dynknn': style.MARKERS['edgegeo_dynknn'],
    'window512': style.MARKERS['window'],
    'window2048_continued': style.MARKERS['window_rope'],
    'fastwalk': style.MARKERS['acorn'],
    'ccjr': style.MARKERS['acorn_alt'],
    'cc': '*',
}


def frontier(points):
    """Indices of nondominated (efficiency, fake rate) points, retaining ties."""
    valid = [(i, e, f) for i, (e, f) in enumerate(points) if e is not None and f is not None]
    return [i for i, e, f in valid if not any(e2 >= e and f2 <= f and (e2 > e or f2 < f) for _, e2, f2 in valid)]


def rate(pair):
    n, d = pair
    return n / d if d else None


def tradeoff_data(data, stage, matching, chosen):
    """Collect the plotted series and detail bounds for one selection."""
    level = stage
    if matching != 'very_loose':
        level += '@' + matching
    series = []
    groups = list(dict.fromkeys((row['point']['model'], row['point']['decoder']) for row in data['results']))
    for model, decoder in groups:
        rows = [row for row in data['results'] if (row['point']['model'], row['point']['decoder']) == (model, decoder)]
        values = [
            (rate(row['counts'][level + '/efficiency']), rate(row['counts'][stage + '/fake_ratio'])) for row in rows
        ]
        valid = [i for i, (e, f) in enumerate(values) if e is not None and f is not None]
        if not valid:
            continue
        label = {
            'edgegeo': GRAPH_MF,
            'flexgeo': ROPE_MF,
            'edgegeo_dynknn': DYNKNN,
            'window512': WINDOW_512,
            'window2048_continued': WINDOW_2048,
            'ccjr': 'GNN CC&JR',
            'fastwalk': 'GNN FastWalkthrough',
            'cc': 'GNN pure CC',
        }[decoder if model == 'acorn' else model]
        if model != 'acorn':
            label += f" ({data['steps'][model] / 1000:g}k)"
        series.append(
            dict(
                model=model,
                rows=rows,
                values=values,
                valid=valid,
                best=frontier(values),
                marker=MARKERS[decoder if model == 'acorn' else model],
                label=label,
            )
        )
    anchors = [
        s['values'][i]
        for s in series
        if s['model'] == 'acorn'
        for i in s['valid']
        if i in s['best'] or chosen(s['rows'][i]['point'])
    ]
    expanded_first = (stage, matching) == ('proto', 'very_loose')
    if expanded_first:
        for s in series:
            if s['model'] in ('edgegeo', 'flexgeo', 'edgegeo_dynknn'):
                anchors.extend(s['values'][i] for i in s['valid'] if chosen(s['rows'][i]['point']))
    if not anchors:
        anchors = [s['values'][i] for s in series for i in s['best']]
    a = 100 * np.asarray(anchors)
    padding = 0.65 if expanded_first else 0.18
    margins = np.maximum(np.ptp(a, axis=0) * padding, [0.3, 0.08])
    zoom_y = (max(0, a[:, 0].min() - margins[0]), min(100, a[:, 0].max() + margins[0]))
    zoom_x = (max(0, a[:, 1].min() - margins[1]), a[:, 1].max() + margins[1])
    return series, zoom_x, zoom_y


def draw_panel(ax, data, stage, match, high_pt, inset_box=None):
    def chosen(point):
        return point['id'] in data['chosen']

    series, xlim, ylim = tradeoff_data(data, stage, match, chosen)
    ref = data['reference'].get(('technical', stage, match))
    if ref is not None:
        ref = [data['reference']['technical', stage, 'very_loose'][0], ref[1]]
    first_panel = (stage, match) == ('proto', 'very_loose')
    if first_panel and ref is not None and not high_pt:
        dx, dy = 0.08 * np.ptp(xlim), 0.08 * np.ptp(ylim)
        xlim = (min(xlim[0], ref[0] - dx), max(xlim[1], ref[0] + dx))
        ylim = (min(ylim[0], ref[1] - dy), min(100, max(ylim[1], ref[1] + dy)))
    extra = [] if ref is None else [ref]
    shown_ids = {s['rows'][i]['point']['id'] for s in series for i in s['valid']}
    if not data['chosen'].issubset(shown_ids):
        raise ValueError('Chosen evaluation point has no valid efficiency/fake rate in this panel')
    ax.set(xlabel='Fake rate [%]', ylabel='Efficiency [%]')
    points = np.array([s['values'][i][::-1] for s in series for i in s['valid']]) * 100
    ax.update_datalim(np.vstack([points, *extra, [xlim[0], ylim[0]], [xlim[1], ylim[1]]]))
    ax.autoscale_view()
    ax.set_ylim(top=min(100, ax.get_ylim()[1]))
    zoom = None
    if first_panel and not high_pt:
        zoom = ax.inset_axes([0.41, 0.48, 0.56, 0.48], zorder=10)
    else:
        origin = np.array([ax.get_xlim()[0], ax.get_ylim()[0]])
        span = np.array([np.ptp(ax.get_xlim()), np.ptp(ax.get_ylim())])
        anchors = [chosen(s['rows'][i]['point']) for s in series for i in s['valid']]
        detail = choose_detail(
            (np.vstack([points, *extra]) - origin) / span,
            anchors + [True] * len(extra),
            ax.get_window_extent().size * 72 / ax.figure.dpi,
        )
        if detail is not None:
            box, bounds = detail
            xlim, ylim = (bounds * span + origin).T
            zoom = ax.inset_axes(inset_box or box, zorder=10)
    if zoom is not None:
        zoom.set(xlim=xlim, ylim=ylim)
        zoom.tick_params(labelsize=6.5, pad=1)
        for axis in (zoom.xaxis, zoom.yaxis):
            axis.set_major_locator(MaxNLocator(3))
        for spine in zoom.spines.values():
            spine.set_visible(True)
            spine.set_color('.55')
    panels = [(ax, 0.5)]
    if zoom is not None:
        panels.append((zoom, 0.65))
    handles = []
    families = {
        'acorn': 'acorn',
        'edgegeo': 'edgegeo',
        'flexgeo': 'box',
        'edgegeo_dynknn': 'edgegeo_dynknn',
        'window512': 'window',
        'window2048_continued': 'window_rope',
    }
    for s in series:
        color = style.COLOURS[families[s['model']]]
        marker = s['marker']
        label = s['label']
        handles.append(Line2D([], [], marker=marker, color=color, markersize=4.6, ls='none', label=label))
        for i in s['valid']:
            row = s['rows'][i]
            e, f = np.array(s['values'][i]) * 100
            best = i in s['best']
            default = chosen(row['point'])
            face = 0.55 + 0.45 * np.array(to_rgb(color)) if not best else color
            layer = 8 if default else (4 if best else 3)
            for panel, scale in panels:
                panel.scatter(
                    f,
                    e,
                    marker=marker,
                    s=(58 if default else 42) * scale,
                    color=face,
                    edgecolors='black' if default else 'white',
                    linewidths=(1 if default else 0.35) * scale**0.5,
                    zorder=layer,
                )
    handles.append(Line2D([], [], marker='o', color='.77', ls='none', label='Pale = dominated'))
    if ref is not None:
        for panel, _ in panels:
            panel.scatter(*ref, s=32, color='black', edgecolors='white', linewidths=0.4, zorder=5)
        handles.append(Line2D([], [], marker='o', color='black', ls='none', label=CKF_TRACKS))
    handles.append(
        Line2D(
            [],
            [],
            marker='o',
            markerfacecolor='.65',
            markeredgecolor='black',
            markersize=6,
            ls='none',
            label='Chosen point',
        )
    )
    if zoom is not None:
        ax.add_patch(
            Rectangle(
                (xlim[0], ylim[0]),
                np.ptp(xlim),
                np.ptp(ylim),
                facecolor='none',
                edgecolor='.25',
                lw=0.7,
                linestyle=':',
                zorder=6,
            )
        )
    return handles
