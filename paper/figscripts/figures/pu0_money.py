"""PU0 tight efficiency vs very-loose fake rate of every ablation arm and emulation (fig/pu0_money.pdf).

Port of the paper figure of R/reports/paper-plots/money_plot/money_plot.py (paper_fig, `--only P`, very-loose fakes)
with the data of its write_data.py. Points: seed means on the 1,000 test events from
figscripts.utils.pu0_results (ablation arms and both defaults: ablation_results(), the end-of-run writer 0.3/0.5;
emulations: emulation_results('test1000'), MaskFormer emulations at the common writer 0.3/0.5). Ellipses: 68%
contours from a bootstrap over seeds and test events of the per-event counts in results/pu0-ablation/.
Run: python paper/plot.py pu0_money [--out DIR] [--ellipses-json FILE]
"""
import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.patheffects as pe  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator  # noqa: E402

from figscripts.utils import pu0_stats  # noqa: E402
from figscripts.utils.model_names import DEFAULT_MASKFORMER  # noqa: E402
from figscripts.utils.paper_paths import PAPER  # noqa: E402
from figscripts.utils.pu0_results import ablation_results, emulation_results  # noqa: E402

OURS, PUB = '#2a78d6', '#eb6834'
INK, INK2, MUTED = '#0b0b0b', '#52514e', '#898781'
GRID, AXIS = '#e1e0d9', '#c3c2b7'
RC = {
    'font.family': 'DejaVu Sans', 'font.size': 7, 'axes.labelsize': 7.5, 'xtick.labelsize': 6.5,
    'ytick.labelsize': 6.5, 'legend.fontsize': 6.3, 'axes.edgecolor': AXIS, 'axes.labelcolor': INK,
    'xtick.color': INK2, 'ytick.color': INK2, 'axes.linewidth': 0.6, 'xtick.major.width': 0.6,
    'ytick.major.width': 0.6, 'xtick.minor.width': 0.4, 'ytick.minor.width': 0.4, 'xtick.major.size': 2.5,
    'ytick.major.size': 2.5, 'xtick.minor.size': 1.5, 'ytick.minor.size': 1.5, 'axes.spines.top': False,
    'axes.spines.right': False, 'pdf.fonttype': 42, 'savefig.dpi': 150, 'axes.titlesize': 7.5,
}

EMU = {  # key: (label, graph, emulation rows to try in order)
    'edge': ('Edge classification +\nconnected components', True, ['edge']),
    'oc_o2': ('Object condensation', True, ['oc_o2']),
    'hv2': ('HEPTv2-inspired', False, ['hv2_common', 'hv2']),
    'egt': ('EGT-inspired', False, ['egt_common', 'egt']),
    'va2411': (DEFAULT_MASKFORMER, False, ['va2411']),
    'v62606_tuned': ('Dynamic-query MaskFormer', False, ['v62606_tuned_common', 'v62606_tuned']),
    'ocaux': ('Condensation readout, auxiliary head', True, ['ocaux']),
    'tok': ('TrackFormers-inspired', False, ['tok']),
}
# The paper's ellipses were drawn from one random stream over these points, in this order (the point list of
# money_plot.py on 2026-11-24, which also held three emulation rows no longer plotted: oc, v62606, enccla).
ELLIPSE_EMU = {'edge': 'edge', 'oc': 'oc', 'oc_o2': 'oc_o2', 'hv2': 'hv2_common', 'egt': 'egt_common',
               'va2411': 'va2411', 'v62606': 'v62606_common', 'v62606_tuned': 'v62606_tuned_common',
               'ocaux': 'ocaux', 'tok': 'tok', 'enccla': 'enccla'}
ARMS = {  # key: (label, graph, public inputs, aliases)
    'no_edge_features': ('no edge features', True, True, []),
    'no_mask_attention': ('no mask attention', True, True, []),
    'no_hit_update': ('no hit update', True, True, []),
    'feat_size': ('cluster size inputs†', True, False, []),
    'feat_d1nc': ('cluster size + meas. model†', True, False, []),
    'pt_weight': ('pT-weighted mask loss', True, True, []),
    'no_dice': ('no Dice loss', True, True, []),
    'no_matched_focal': ('no matched focal loss', True, True, []),
    'final_only': ('final-layer loss only', True, True, []),
    'ce_loss_only': ('per-hit CE loss only', True, True, []),
    'ignore_nontarget': ('ignore non-target hits', True, True, []),
    'shared_cost': ('cost = loss (Hungarian)', True, True, []),
    'sinkhorn': ('Sinkhorn matching', True, True, []),
    'sinkhorn_ts': ('Sinkhorn, scaled cost', True, True, []),
    'denoise': ('denoising queries', True, True, []),
    'dec4': ('4 decoder layers', True, True, []),
    'own_decoding': ('ownership decoding', True, True, []),
    'softmax_full': ('softmax + ownership', True, True, []),
    'infonce': ('InfoNCE', True, True, []),
    'hinge': ('pairwise hinge', True, True, []),
    'oc_aux': ('object condensation (auxiliary)', True, True, []),
    'influencer_aux': ('influencer loss', True, True, []),
    'dyn_knn': ('graph + dynamic kNN attention', True, True, []),
    'lr_half': ('halved LR', True, True, ['lr_quarter']),
    'no_graph': ('attention to all hits', False, True, ['no_graph_common']),
    'knn_only': ('dynamic kNN attention', False, True, []),
    'head_windows': ('per-head windows', False, True, []),
    'denoise_fg': ('denoising queries (FlexGeo)', False, True, []),
    'hinge_fg': ('pairwise hinge (FlexGeo)', False, True, []),
    'shared_cost_fg': ('cost = loss (FlexGeo)', False, True, []),
    'knn_fg': ('window + dynamic kNN (FlexGeo)', False, True, []),
}
# hypothesis id of an arm whose condition has another name (lr_half is run as lr_quarter, DEVIATIONS 2)
DEFAULTS = {'default': ('EdgeGeo default', True), 'default_flex': ('FlexGeo default', False)}


@dataclass
class Point:
    key: str
    label: str
    kind: str          # 'default' | 'default_flex' | 'arm' | 'emu'
    graph: bool
    public: bool
    eff: float
    eff_sd: float
    fake: float
    fake_sd: float
    n: int


# ---------------------------------------------------------------- data (write_data.py + load_points)
def _stat(s):
    """(mean, sd, n) as money_plot._metric: missing sd -> 0, missing or zero n -> 1, missing mean -> None."""
    if s is None or s.get('mean') is None:
        return None
    return float(s['mean']), float(s.get('sd') or 0.0), int(s.get('n') or 1)


def _point(key, label, kind, graph, public, row):
    e, f = _stat(row['tight']), _stat(row['fake_vl'])
    if e is None or f is None:
        return None
    return Point(key, label, kind, graph, public, e[0], e[1], f[0], f[1], e[2])


def load_points():
    te = ablation_results()['splits']['test1000']
    emu = emulation_results('test1000')['rows']
    pts = []
    for key, (label, graph) in DEFAULTS.items():
        pts.append(_point(key, label, key, graph, True, te['conditions'][key]))
    for key, (label, graph, names) in EMU.items():
        row = next(emu[n] for n in names if n in emu)
        pts.append(_point(key, label, 'emu', graph, True, row))
    for key, (label, graph, public, _) in ARMS.items():
        p = _point(key, label, 'arm', graph, public, te['conditions'][te['hypotheses'][key]['arm']])
        if p and p.n > 0 and not math.isnan(p.eff):
            pts.append(p)
    return [p for p in pts if p is not None]


# ---------------------------------------------------------------- uncertainty ellipses (bootstrap over seeds and events)
ELL_SCALE = math.sqrt(-2 * math.log(1 - 0.68))   # 68% contour of a 2-D Gaussian, = 1.515
N_REP = 1000


def _arm_of(run):
    import re
    m = re.match(r'ab_(.+)_(eg|fg)_s(\d+)$', run)
    if not m:
        return None
    a, bb = m.group(1), m.group(2)
    if bb == 'fg' and a not in ('default_flex', 'head_windows') and not a.endswith('_fg'):
        a = f'{a}_fg'
    alias = {al: k for k, (_, _, _, als) in ARMS.items() for al in als}
    return alias.get(a, a)


def _endpoints():
    """{point key: [endpoint names of the successful seeds]} on test1000, in the order of the run-root sources."""
    emu = emulation_results('test1000')
    out = {}
    for key, row in ELLIPSE_EMU.items():
        ok = {str(x) for x in emu['rows'][row].get('seeds_ok', [])} or {'0'}
        out[key] = [v for k, v in emu['sources'].items() if k.rsplit(':', 1)[0] == row and k.rsplit(':', 1)[1] in ok]
    for run, name in ablation_results()['splits']['test1000']['sources'].items():
        k = _arm_of(run)
        if k and (k in ARMS or k in DEFAULTS):
            out.setdefault(k, []).append(name)
    return out


def _per_event(name):
    ep = pu0_stats.load_endpoint(name, 'test1000')
    o = np.argsort(np.array(ep['order']))
    m = ep['metrics']
    f = m['fake_vl']
    return np.stack([m['tight'][0][o], m['tight'][1][o], f[0][o], f[1][o]])   # (4, E), events sorted by id


def ellipses():
    """{key: dict(cov=[[var_u, c], [c, var_y]], mode, n)} with u = log10(fake [%]), y = eff [%]. Replica: resample
    events (multinomial weights, shared by the seeds of a configuration) and seeds with replacement; recompute each
    seed's rates on the resampled events and average over the drawn seeds. Collapsed seeds (< 10% tight) dropped."""
    dirs = _endpoints()
    order = list(DEFAULTS) + list(ELLIPSE_EMU) + [k for k in ARMS if k in dirs]
    rng = np.random.default_rng(20261124)
    out = {}
    for key in order:
        arrs = []
        for name in dirs.get(key, []):
            a = _per_event(name)
            if 100 * a[0].sum() / a[1].sum() >= 10:
                arrs.append(a)
        if not arrs:
            continue
        X = np.stack(arrs)                      # (S, 4, E)
        S, _, E = X.shape
        W = rng.multinomial(E, np.full(E, 1 / E), size=N_REP).astype(float)    # (B, E)
        sums = np.einsum('be,sme->bsm', W, X)   # (B, S, 4)
        with np.errstate(invalid='ignore', divide='ignore'):
            eff = 100 * sums[..., 0] / sums[..., 1]
            fk = 100 * sums[..., 2] / sums[..., 3]
        pick = rng.integers(0, S, size=(N_REP, S)) if S > 1 else np.zeros((N_REP, 1), int)
        e_m = np.take_along_axis(eff, pick, 1).mean(1)
        f_m = np.take_along_axis(fk, pick, 1).mean(1)
        cov = np.cov(np.stack([np.log10(f_m), e_m]))
        out[key] = dict(cov=cov.tolist(), mode='seeds+events', n=S)
    return out


# ---------------------------------------------------------------- drawing helpers (money_plot.py)
YLAB = 'Technical tight efficiency [%]'


def frontier(pts):
    """Pareto frontier (max efficiency, min fake) over public-input points, sorted by fake rate."""
    cand = sorted([p for p in pts if p.public], key=lambda p: (p.fake, -p.eff))
    out, best = [], -1.0
    for p in cand:
        if p.eff > best:
            out.append(p)
            best = p.eff
    return out


def style_ax(ax):
    ax.grid(True, color=GRID, lw=0.4)
    ax.set_axisbelow(True)


def log_x(ax, lo, hi, ticks):
    ax.set_xscale('log')
    ax.set_xlim(lo, hi)
    ax.xaxis.set_major_locator(FixedLocator(ticks))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f'{v:g}'))


def draw_points(ax, pts, s_arm=9, s_emu=26, s_def=70, clip=True):
    """Colour = module-map graph (blue) or not (orange); mode 'graph' of money_plot.draw_points."""
    for p in pts:
        x, y = p.fake, p.eff
        if p.kind == 'arm':
            c = OURS if p.graph else PUB
            ax.scatter(x, y, s=s_arm, marker='o', facecolors=c if p.public else 'white', edgecolors=c,
                       linewidths=0.6, alpha=0.85 if p.public else 1, zorder=3, clip_on=clip)
        elif p.kind == 'emu':
            c = OURS if p.graph else PUB
            ax.scatter(x, y, s=s_emu, marker='D', facecolors='white', edgecolors=c, linewidths=1.1, zorder=5,
                       clip_on=clip)
        elif p.kind == 'default':
            ax.scatter(x, y, s=s_def, marker='*', color=INK, edgecolors='white', linewidths=0.5, zorder=7,
                       clip_on=clip)
        else:
            ax.scatter(x, y, s=s_def * 0.55, marker='*', facecolors='white', edgecolors=INK2, linewidths=0.7,
                       zorder=6, clip_on=clip)


def legend_handles():
    return [Line2D([], [], marker='*', ls='', color=INK, mec='white', ms=8, label='EdgeGeo default'),
            Line2D([], [], marker='*', ls='', mfc='white', mec=INK2, ms=6, mew=0.7, label='FlexGeo default'),
            Line2D([], [], marker='o', ls='', color=OURS, ms=3.6, label='one change, graph'),
            Line2D([], [], marker='o', ls='', color=PUB, ms=3.6, label='one change, no graph'),
            Line2D([], [], marker='D', ls='', mfc='white', mec=OURS, mew=1.1, ms=4.5, label='emulation, graph'),
            Line2D([], [], marker='D', ls='', mfc='white', mec=PUB, mew=1.1, ms=4.5, label='emulation, no graph')]


def place_labels(fig, ax, items, avoid_pts, fontsize=6.2, radii=(7, 11, 16, 22, 30, 40, 52), lead=True,
                 fixed=None, color=INK, prior=None, lead_min=9, halo=True, lead_color=MUTED, lead_lw=0.45, shrink_b=2.5,
                 bold=()):
    """items: list of (key, x, y, text) in data coords. Places each text near its point, avoiding earlier labels
    and the markers in avoid_pts (data coords), and inside the axes. fixed: {key: (dx_pt, dy_pt)} overrides."""
    fixed = fixed or {}
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    to_disp = ax.transData.transform
    axbb = ax.get_window_extent(rend)
    ppt = fig.dpi / 72.0
    mk = np.array([to_disp((x, y)) for x, y in avoid_pts]) if avoid_pts else np.zeros((0, 2))
    placed = list(prior or [])
    angles = [0, 180, 30, 150, -30, -150, 60, 120, -60, -120, 90, -90]
    fx, hamap = {}, {}
    for key, x, y, _ in items:      # fixed text positions: ('d', x_text, y_text) in data coords, or (dx, dy) pt
        if key in fixed:
            f = fixed[key]
            if f[0] == 'd':
                px, py = to_disp((x, y))
                tx, ty = to_disp((f[1], f[2]))
                fx[key] = ((tx - px) / ppt, (ty - py) / ppt)
                if len(f) > 3:
                    hamap[key] = f[3]
            else:
                fx[key] = tuple(f)
    fixed = fx
    items = sorted(items, key=lambda it: it[0] not in fixed)
    for key, x, y, text in items:
        px, py = to_disp((x, y))
        t = ax.text(0, 0, text, fontsize=fontsize, transform=None, weight='bold' if key in bold else 'normal')
        bb = t.get_window_extent(rend)
        w, h = bb.width, bb.height
        t.remove()
        best = None
        cands = [fixed[key]] if key in fixed else [(r * math.cos(math.radians(a)), r * math.sin(math.radians(a)))
                                                  for r in radii for a in angles]
        for dx, dy in cands:
            ox, oy = px + dx * ppt, py + dy * ppt
            left = hamap.get(key, 'left' if dx >= 0 else 'right') == 'left'
            x0 = ox if left else ox - w
            box = (x0 - 1, oy - h / 2 - 1, x0 + w + 1, oy + h / 2 + 1)
            cost = math.hypot(dx, dy) * 0.02
            if box[0] < axbb.x0 + 1 or box[2] > axbb.x1 - 1 or box[1] < axbb.y0 + 1 or box[3] > axbb.y1 - 1:
                cost += 1e4
            for pb in placed:
                ix = max(0, min(box[2], pb[2]) - max(box[0], pb[0]))
                iy = max(0, min(box[3], pb[3]) - max(box[1], pb[1]))
                cost += ix * iy * 5
            if len(mk):
                inside = ((mk[:, 0] > box[0] - 3) & (mk[:, 0] < box[2] + 3) & (mk[:, 1] > box[1] - 3)
                          & (mk[:, 1] < box[3] + 3))
                cost += inside.sum() * 300
            if best is None or cost < best[0]:
                best = (cost, dx, dy, box)
            if key in fixed:
                break
        _, dx, dy, box = best
        placed.append(box)
        ha = hamap.get(key, 'left' if dx >= 0 else 'right')
        far = math.hypot(dx, dy) > lead_min
        ax.annotate(text, (x, y), xytext=(dx, dy), textcoords='offset points', ha=ha, va='center',
                    fontsize=fontsize, color=color, zorder=9, annotation_clip=False,
                    weight='bold' if key in bold else 'normal',
                    path_effects=([pe.withStroke(linewidth=1.6, foreground='white')] if halo else None),
                    arrowprops=(dict(arrowstyle='-', color=lead_color, lw=lead_lw, shrinkA=0.5, shrinkB=shrink_b)
                                if (lead and far) else None))
    return placed


def forest_block(p):
    return 0 if p.graph else (1 if p.key in ('no_graph', 'knn_only') else 2)


def forest_order(pts):
    """Arms in the order of the ablation forest figure: module-map graph arms, then the EdgeGeo arms without the
    graph, then the FlexGeo arms; within a block by decreasing paired test difference to the matched default (or,
    for an arm that is not estimable, the difference of the plotted means)."""
    dd = {p.kind: p for p in pts if p.kind in ('default', 'default_flex')}
    hyp = ablation_results()['splits']['test1000']['hypotheses']

    def diff(p):
        h = hyp.get(p.key) or hyp.get(next((a for a in ARMS[p.key][3]), ''), {})
        t = (h or {}).get('endpoints', {}).get('tight', {})
        if h and h.get('estimable', True) and t.get('D') is not None:
            return t['D']
        ref = dd['default_flex'] if forest_block(p) == 2 else dd['default']
        return p.eff - ref.eff
    return sorted([p for p in pts if p.kind == 'arm'], key=lambda p: (forest_block(p), -diff(p)))


def draw_ellipse(ax, p, cov, color, nsig=ELL_SCALE, ls='-'):
    vals, vecs = np.linalg.eigh(np.array(cov))
    t = np.linspace(0, 2 * np.pi, 120)
    circ = np.stack([np.cos(t), np.sin(t)])
    xy = vecs @ (np.sqrt(np.clip(vals, 0, None))[:, None] * circ) * nsig
    u = math.log10(p.fake) + xy[0]
    y = p.eff + xy[1]
    ax.fill(10 ** u, y, facecolor=color, alpha=0.06, edgecolor='none', zorder=2)
    ax.plot(10 ** u, y, color=color, lw=0.55, alpha=0.9, zorder=2.1, ls=ls)


# ---------------------------------------------------------------- paper figure (money_plot.paper_fig)
PAPER_X1, PAPER_ZX, PAPER_ZY = (0.12, 16.0), (0.13, 0.66), (83.6, 96.4)
NUM_MS = 9.0      # marker diameter [pt] of the numbered arms in (b)
LAB_A = {'v62606_tuned': 'Dynamic-query\nMaskFormer', 'v62606': 'Dynamic-query\nMaskFormer',
         'ignore_nontarget': 'ignore non-target\nhits', 'no_graph': 'attention to\nall hits',
         'no_mask_attention': 'no mask\nattention', 'no_matched_focal': 'no matched\nfocal loss',
         'ocaux': 'Condensation readout,\nauxiliary head'}   # two lines in (a)
FIX_P = {'a': {'no_mask_attention': ('d', 0.45, 79.6, 'right'), 'no_matched_focal': ('d', 0.45, 72.4, 'right'),
               'ocaux': ('d', 1.25, 89.0, 'left'),
               'no_graph': ('d', 0.82, 64.6, 'right'), 'v62606': ('d', 0.95, 56.5, 'right'),
               'v62606_tuned': ('d', 1.6, 81.5, 'left'), 'va2411': ('d', 1.6, 75.5, 'left'),
               'ignore_nontarget': ('d', 3.6, 68.0, 'left'), 'no_edge_features': ('d', 6.6, 60.0, 'right'),
               'tok': ('d', 4.1, 49.0, 'right'), 'enccla': ('d', 9.0, 36.0, 'right'),
               'final_only': ('d', 5.2, 25.0, 'right')},
         'b': {'dyn_knn': ('d', 0.182, 94.75, 'left'), 'egt': ('d', 0.163, 89.45, 'left'),
               'oc_o2': ('d', 0.33, 86.6, 'right'), 'oc': ('d', 0.47, 85.25, 'right'),
               'default_flex': ('d', 0.37, 88.45, 'left'),
               'edge': ('d', 0.525, 94.05, 'right'), 'hv2': ('d', 0.335, 92.8, 'left'),
               'default': ('d', 0.335, 92.1, 'left')},
         'cov': {'feat_d1nc': ('d', 0.274, 93.75), 'shared_cost': ('d', 0.272, 92.85), 'infonce': ('d', 0.292, 93.1),
                 'hinge_fg': ('d', 0.292, 89.55, 'right'), 'shared_cost_fg': ('d', 0.322, 88.45, 'left')}}
BASELINES = set(EMU) | set(DEFAULTS)   # labels in bold: the defaults and the emulations


def paper_fig(pts, ell, out):
    """(a) all configurations, labels only for points outside the zoom box; (b) the zoom box."""
    FH, KEY_H = 4.45, 0.92                # figure height and height of the numbered key [in]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, FH), gridspec_kw=dict(width_ratios=[0.82, 1.3]))
    fig.subplots_adjust(left=0.062, right=0.99, top=1 - 0.21 / FH, bottom=(0.9 + KEY_H) / FH, wspace=0.15)
    front = frontier(pts)
    ZX, ZY = PAPER_ZX, PAPER_ZY

    def inbox(p):
        return ZX[0] <= p.fake <= ZX[1] and ZY[0] <= p.eff <= ZY[1]
    named = [p for p in front if p.kind == 'arm' and inbox(p)]
    numbered = [p for p in forest_order(pts) if inbox(p) and p not in named]
    for ax in (ax1, ax2):
        style_ax(ax)
        draw_points(ax, [p for p in pts if ax is ax1 or p not in numbered], s_arm=8 if ax is ax1 else 14,
                    s_emu=24 if ax is ax1 else 34, s_def=60 if ax is ax1 else 110)
        if ax is ax1:                           # arm circles above the open diamonds in (a)
            for p in pts:
                if p.kind == 'arm':
                    c = OURS if p.graph else PUB
                    ax.scatter(p.fake, p.eff, s=8, marker='o', facecolors=c, edgecolors=c,
                               linewidths=0.6, zorder=5.5)
        ax.set_xlabel('Fake rate, loose DM [%]')
    for p in pts:                      # ellipses in (b) for points in the box, in (a) for the points outside it
        if p.key in ell:
            c = OURS if (p.graph or p.kind == 'default') else PUB
            e = ell[p.key]
            ls = (0, (1, 1)) if (e['mode'] != 'seeds+events' or e['n'] < 2) else ('-' if p.graph else (0, (3, 1.2)))
            col = INK if p.kind == 'default' else (INK2 if p.kind == 'default_flex' else c)
            draw_ellipse(ax2 if inbox(p) else ax1, p, e['cov'], col, ls=ls)
    log_x(ax1, *PAPER_X1, [0.2, 0.5, 1, 2, 5, 10])
    from matplotlib.ticker import LogLocator
    ax1.xaxis.set_minor_locator(LogLocator(subs=np.arange(2, 10)))
    ax1.xaxis.set_minor_formatter(FuncFormatter(lambda v, _: ''))
    ax1.set_ylim(20, 100)
    ax1.set_ylabel(YLAB)
    log_x(ax2, *ZX, [0.15, 0.2, 0.3, 0.4, 0.5, 0.6])
    ax2.set_ylim(*ZY)
    ax2.yaxis.set_major_locator(FixedLocator([84, 86, 88, 90, 92, 94, 96]))
    box_ls = (0, (3, 1.5))
    ax1.add_patch(plt.Rectangle((ZX[0], ZY[0]), ZX[1] - ZX[0], ZY[1] - ZY[0], fill=False, ls=box_ls, lw=0.7,
                                ec=INK2, zorder=6))
    ax1.text(ZX[1], ZY[1] + 0.6, '(b)', fontsize=6.5, color=INK2, va='bottom', ha='right')
    for sp in ax2.spines.values():
        sp.set_visible(True)
        sp.set_linestyle(box_ls)
        sp.set_color(INK2)
        sp.set_linewidth(0.7)
    ax1.set_title('(a) all configurations', loc='left', color=INK)
    ax2.set_title('(b) dashed box of (a)', loc='left', color=INK)
    outside = [p for p in pts if not inbox(p) and p.kind in ('emu', 'arm')]
    place_labels(fig, ax1, [(p.key, p.fake, p.eff, LAB_A.get(p.key, p.label)) for p in outside],
                 [(p.fake, p.eff) for p in pts],
                 fontsize=5.8, radii=(6, 9, 13, 18, 24), fixed=FIX_P['a'], lead_min=4, bold=BASELINES)
    # numbered arms in (b): filled circle at the data position, white bold number on it; higher efficiency on top.
    # A marker whose centre is covered by a later-drawn marker is drawn at its data position, its number beside it.
    fig.canvas.draw()
    num = {p.key: i + 1 for i, p in enumerate(numbered)}
    order = sorted(numbered, key=lambda p: p.eff)
    disp = {p.key: ax2.transData.transform((p.fake, p.eff)) for p in order}
    rad = NUM_MS / 2 * fig.dpi / 72
    covered = []
    above = [ax2.transData.transform((q.fake, q.eff)) for q in pts if inbox(q) and q not in numbered]
    clear = rad + 2.2 * fig.dpi / 72          # a marker on top this close covers part of the number
    for j, p in enumerate(order):
        c = OURS if p.graph else PUB
        z = 4.2 + 0.01 * j                      # under the named markers (defaults, emulations, frontier arm)
        ax2.scatter(p.fake, p.eff, s=NUM_MS ** 2, marker='o', color=c, edgecolors='white', linewidths=0.5,
                    zorder=z)
        tops = [disp[q.key] for q in order[j + 1:]] + above
        hidden = any(np.hypot(*(t - disp[p.key])) < clear for t in tops)
        if hidden:
            covered.append(p)
        else:
            ax2.text(p.fake, p.eff, str(num[p.key]), color='white', fontsize=5.3, weight='bold',
                     ha='center', va='center_baseline', zorder=z + 0.005)
    lab2 = [p for p in pts if inbox(p) and p.kind in ('emu', 'default', 'default_flex')] + named
    lab2.sort(key=lambda p: {'default': 0, 'emu': 1, 'default_flex': 2, 'arm': 3}[p.kind])
    placed = place_labels(fig, ax2, [(p.key, p.fake, p.eff, p.label) for p in lab2],
                          [(p.fake, p.eff) for p in pts if inbox(p)], fontsize=6.0, fixed=FIX_P['b'], bold=BASELINES)
    # numbered key below the legend, column-major
    heads = ['graph, vs EdgeGeo default', 'no graph, vs EdgeGeo default', 'no graph, vs FlexGeo default']
    rows = []                                   # (kind, block, point)
    for b in range(3):
        grp = [p for p in numbered if forest_block(p) == b]
        if grp:
            rows.append(('h', b, None))
            rows += [('a', b, p) for p in grp]
    ncol = 4
    nrow = math.ceil(len(rows) / ncol)
    for _ in range(3):                         # no heading as the last row of a column
        out_rows = []
        for r in rows:
            if r[0] == 'h' and len(out_rows) % nrow == nrow - 1:
                out_rows.append(('blank', 0, None))
            out_rows.append(r)
        if math.ceil(len(out_rows) / ncol) == nrow:
            break
        nrow += 1
    rows = out_rows
    y0, dy = (KEY_H - 0.07) / FH, min(0.1, (KEY_H - 0.12) / max(nrow, 1)) / FH
    fig.text(0.012, y0 + 0.02 / FH, 'Numbered arms in (b), in the order of the ablation forest figure:', fontsize=6.0,
             color=INK2, va='bottom', ha='left')
    for i, (kind, b, p) in enumerate(rows):
        cc, r = divmod(i, nrow)
        x, yy = 0.012 + cc * 0.25, y0 - (r + 0.5) * dy
        if kind == 'blank':
            continue
        if kind == 'h':
            ids = [num[q.key] for q in numbered if forest_block(q) == b]
            rng = f'{min(ids)}' if len(ids) == 1 else f'{min(ids)}–{max(ids)}'
            fig.text(x, yy, f'{rng}: {heads[b]}', fontsize=5.9, color=INK, ha='left', va='center', weight='bold')
            continue
        fig.text(x + 0.02, yy, f'{num[p.key]}', fontsize=6.0, color=INK, ha='right', va='center', weight='bold')
        fig.text(x + 0.027, yy, p.label.replace(' (FlexGeo)', '').replace('†', ''), fontsize=6.0, color=INK, ha='left',
                 va='center')
    if covered:
        place_labels(fig, ax2, [(p.key, p.fake, p.eff, str(num[p.key])) for p in covered],
                     [(p.fake, p.eff) for p in pts if inbox(p)], fontsize=6.0, radii=(6.5, 8, 10),
                     fixed=FIX_P.get('cov', {}), prior=placed, lead_min=0, halo=True, lead_color=INK, lead_lw=0.6,
                     shrink_b=0.5)
    from matplotlib.legend_handler import HandlerPatch
    from matplotlib.patches import Ellipse
    h = legend_handles()
    h.append(Ellipse((0, 0), 1, 0.5, facecolor=(0.54, 0.53, 0.51, 0.12), edgecolor=INK2, lw=0.55,
                     label='68% contour of the mean, graph'))
    h.append(Ellipse((0, 0), 1, 0.5, facecolor=(0.54, 0.53, 0.51, 0.12), edgecolor=INK2, lw=0.55,
                     ls=(0, (3, 1.2)), label='68% contour of the mean, no graph'))

    def _ell(legend, orig_handle, xdescent, ydescent, width, height, fontsize):
        return Ellipse((0.5 * width - xdescent, 0.5 * height - ydescent), width * 0.9, height * 0.9)
    fig.legend(handler_map={Ellipse: HandlerPatch(patch_func=_ell)}, handles=h, loc='lower center', ncol=5,
               frameon=False, bbox_to_anchor=(0.5, (KEY_H + 0.02) / FH), handletextpad=0.3, columnspacing=1.3)
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / 'pu0_money.pdf')
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out', type=Path, default=PAPER, help='paper root (writes fig/)')
    ap.add_argument('--ellipses-json', type=Path, help='also write the ellipse covariances to this file')
    args = ap.parse_args()
    plt.rcParams.update(RC)
    pts = load_points()
    if args.ellipses_json:
        ell = ellipses()
        args.ellipses_json.write_text(json.dumps(ell, indent=1) + '\n')
    else:
        ell = json.loads((pu0_stats.RESULTS / 'ellipse_covariances.json').read_text())
    paper_fig(pts, ell, args.out / 'fig')


if __name__ == '__main__':
    main()
