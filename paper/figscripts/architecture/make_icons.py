"""Write pipeline_icons.tex: the stage icons of the pipeline figures as TikZ macros.

Every icon is drawn in local coordinates, about x in [-0.95, 0.95] and y in [-0.6, 0.6], around (0, 0).
One toy event is shared by all icons: six detector layers (x = layer position, y = phi), three particles
(colours tA, tB, tC) and background hits (bg). Colour inside icons is track identity only.

    python3 make_icons.py [OUT]    (default: pipeline_icons.tex in the current directory)
"""

import math
import random
import sys

OUT = sys.argv[1] if len(sys.argv) > 1 else 'pipeline_icons.tex'

LAYERS = [-0.85 + 0.34 * i for i in range(6)]
TRACKS = {
    'tA': lambda x: 0.32 + 0.12 * x - 0.10 * x * x,
    'tB': lambda x: -0.06 - 0.08 * x,
    'tC': lambda x: -0.36 - 0.14 * x + 0.06 * x * x,
}
# background hits per layer (phi only), kept clear of the tracks
BG = {
    0: [0.44, -0.42],
    1: [0.50, -0.10, -0.52],
    2: [0.50, 0.12, -0.15, -0.54],
    3: [0.53, 0.14, -0.20, -0.56],
    4: [0.52, 0.18, -0.24, -0.58],
    5: [0.55, 0.12, -0.25],
}
R_HIT = 0.05


def f(v):
    return f'{v:.3f}'


def track_hits(name):
    return [(x, TRACKS[name](x)) for x in LAYERS]


def bg_hits():
    return [(LAYERS[i], y) for i, ys in BG.items() for y in ys]


def dot(x, y, col, r=R_HIT, extra=''):
    return f'\\fill[{col}{extra}, draw=white, line width=0.25pt] ({f(x)},{f(y)}) circle ({f(r)});'


def hollow(x, y, r=R_HIT):
    return f'\\draw[black!32, line width=0.4pt] ({f(x)},{f(y)}) circle ({f(r * 0.8)});'


def poly(points, style):
    return f'\\draw[{style}] ' + ' -- '.join(f'({f(x)},{f(y)})' for x, y in points) + ';'


def smooth(points, style):
    return (
        f'\\draw[{style}] plot[smooth, tension=0.6] coordinates {{'
        + ' '.join(f'({f(x)},{f(y)})' for x, y in points)
        + '};'
    )


def cross(x, y, s=0.055):
    return (
        f'\\draw[black!65, line width=0.7pt] ({f(x - s)},{f(y - s)}) -- ({f(x + s)},{f(y + s)}) '
        f'({f(x - s)},{f(y + s)}) -- ({f(x + s)},{f(y - s)});'
    )


def layers():
    return [f'\\draw[black!10, line width=0.5pt] ({f(x)},-0.64) -- ({f(x)},0.64);' for x in LAYERS]


def all_dots(bg_style='bg', sig_extra=''):
    out = [dot(x, y, bg_style) for x, y in bg_hits()]
    for t in TRACKS:
        out += [dot(x, y, t, extra=sig_extra) for x, y in track_hits(t)]
    return out


def faint_dots():
    out = [dot(x, y, 'bg!45') for x, y in bg_hits()]
    for t in TRACKS:
        out += [dot(x, y, f'{t}!35') for x, y in track_hits(t)]
    return out


def icon_hits():
    return layers() + all_dots()


def icon_filter(keep_every, edges=False):
    """Background hits removed (hollow); keep_every = n keeps every n-th background hit, 0 keeps none."""
    out = layers() + ([poly([p, q], "black!11, line width=0.4pt") for p, q, _ in candidate_edges()] if edges else [])
    for k, (x, y) in enumerate(bg_hits()):
        kept = keep_every and k % keep_every == 0
        out.append(dot(x, y, 'bg') if kept else hollow(x, y))
    for t in TRACKS:
        out += [dot(x, y, t) for x, y in track_hits(t)]
    return out


def icon_seeding():
    out = layers() + faint_dots()
    for t in TRACKS:
        pts = track_hits(t)[:3]
        out.append(poly(pts, f'{t}, line width=1.1pt'))
        out += [dot(x, y, t) for x, y in pts]
    return out


def icon_ckf():
    out = layers() + faint_dots()
    a = track_hits('tA')
    c = track_hits('tC')
    # branches: candidates that pick a background hit and die one layer later
    br_a = [a[2], (LAYERS[3], 0.53), (LAYERS[4], 0.52)]
    br_c = [c[3], (LAYERS[4], -0.24)]
    out.append(poly(br_a, 'tA, line width=0.7pt, dash pattern=on 1.6pt off 1.1pt'))
    out.append(poly(br_c, 'tC, line width=0.7pt, dash pattern=on 1.6pt off 1.1pt'))
    for x, y in br_a[1:] + br_c[1:]:
        out.append(dot(x, y, 'bg'))
    out.append(cross(br_a[-1][0] + 0.11, br_a[-1][1]))
    out.append(cross(br_c[-1][0] + 0.11, br_c[-1][1]))
    for t in TRACKS:
        pts = track_hits(t)
        x5, y5 = pts[-1]
        x4, y4 = pts[-2]
        tip = (x5 + 0.17, y5 + (y5 - y4) / (x5 - x4) * 0.17)
        out.append(smooth(pts, f'{t}, line width=1.1pt'))
        out.append(poly([pts[-1], tip], f'{t}, line width=1.1pt, -{{Latex[length=1.5mm, width=1.4mm]}}'))
        out += [dot(x, y, t) for x, y in pts]
    return out


def icon_ambiguity():
    out = layers()
    a = track_hits('tA')
    dup = a[:3] + [(LAYERS[3], 0.53), (LAYERS[4], 0.52), (LAYERS[5], 0.55)]
    out.append(smooth(dup, 'black!45, line width=0.8pt, dash pattern=on 2pt off 1.4pt'))
    for x, y in dup[3:]:
        out.append(dot(x, y, 'bg'))
    out.append(cross(LAYERS[5] + 0.12, 0.55))
    for t in TRACKS:
        pts = track_hits(t)
        out.append(smooth(pts, f'{t}, line width=1.1pt'))
        out += [dot(x, y, t) for x, y in pts]
    return out


def hits_by_layer():
    by = {i: [] for i in range(6)}
    for t in TRACKS:
        for i, (x, y) in enumerate(track_hits(t)):
            by[i].append((x, y, t))
    for i, ys in BG.items():
        by[i] += [(LAYERS[i], y, 'bg') for y in ys]
    return by


def candidate_edges(cut=0.15):
    by = hits_by_layer()
    edges = []
    for i in range(5):
        for x0, y0, c0 in by[i]:
            for x1, y1, c1 in by[i + 1]:
                if abs(y1 - y0) < cut:
                    edges.append(((x0, y0), (x1, y1), c0 if c0 == c1 and c0 != 'bg' else None))
    return edges


def icon_graph():
    out = layers()
    for p, q, _ in candidate_edges():
        out.append(poly([p, q], 'black!45, line width=0.4pt'))
    return out + all_dots()


def icon_gnn():
    out = layers()
    edges = candidate_edges()
    for p, q, t in edges:
        if t is None:
            out.append(poly([p, q], 'black!25, line width=0.3pt'))
    for p, q, t in edges:
        if t is not None:
            out.append(poly([p, q], f'{t}, line width=1.4pt'))
    return out + all_dots()


def icon_walk():
    out = layers() + [dot(x, y, 'bg!45') for x, y in bg_hits()]
    for t in TRACKS:
        pts = track_hits(t)
        for p, q in zip(pts[:-1], pts[1:]):  # noqa: B905 (runs on any python3)
            # shorten each step so the arrow head sits before the next hit
            dx, dy = q[0] - p[0], q[1] - p[1]
            n = math.hypot(dx, dy)
            q2 = (q[0] - dx / n * 0.07, q[1] - dy / n * 0.07)
            out.append(poly([p, q2], f'{t}, line width=0.9pt, -{{Latex[length=1.1mm, width=1.1mm]}}'))
        out += [dot(x, y, t) for x, y in pts]
    return out


SHARED = (LAYERS[0], 0.075)


def icon_tracks(shared=False):
    out = []
    for t in TRACKS:
        pts = track_hits(t)
        if shared and t in ('tA', 'tB'):
            pts = [SHARED] + pts[1:]
        out.append(smooth(pts, f'{t}, line width=1.2pt'))
        out += [dot(x, y, t) for x, y in (pts[1:] if shared and t in ('tA', 'tB') else pts)]
    if shared:
        x, y = SHARED
        r = R_HIT * 1.15
        out.append(f"\\fill[tA] ({f(x)},{f(y)}) ++({f(r)},0) arc (0:180:{f(r)}) -- cycle;")
        out.append(f"\\fill[tB] ({f(x)},{f(y)}) ++({f(-r)},0) arc (180:360:{f(r)}) -- cycle;")
        out.append(f'\\draw[black!70, line width=0.4pt] ({f(x)},{f(y)}) circle ({f(r + 0.035)});')
    return out


# ---- encoder neighbourhoods in the (phi, eta) plane -------------------------------------------------
rng = random.Random(7)
PE_BG = []
while len(PE_BG) < 46:
    p = (rng.uniform(-0.82, 0.82), rng.uniform(-0.5, 0.5))
    if all(math.hypot(p[0] - q[0], p[1] - q[1]) > 0.11 for q in PE_BG):
        PE_BG.append(p)
PE_TRACK = {
    'tA': [(-0.40 + 0.20 * i, 0.06 + 0.035 * i - 0.006 * i * i) for i in range(6)],
    'tB': [(-0.70 + 0.07 * i, -0.33 - 0.015 * i) for i in range(6)],
    'tC': [(0.40 + 0.08 * i, -0.30 + 0.035 * i) for i in range(6)],
}
PE_BG = [p for p in PE_BG if all(math.hypot(p[0] - q[0], p[1] - q[1]) > 0.09 for pts in PE_TRACK.values() for q in pts)]
QUERY = PE_TRACK['tA'][2]


def pe_axes(horizontal=r'\phi', vertical=r'\eta'):
    return [
        '\\draw[black!55, line width=0.4pt, -{Latex[length=1mm, width=1mm]}] (-0.92,-0.6) -- (0.92,-0.6);',
        '\\draw[black!55, line width=0.4pt, -{Latex[length=1mm, width=1mm]}] (-0.92,-0.6) -- (-0.92,0.6);',
        '\\node[annot, anchor=west, inner sep=1pt] at (0.92,-0.6) {$' + horizontal + '$};',
        '\\node[annot, anchor=south, inner sep=1pt] at (-0.92,0.6) {$' + vertical + '$};',
    ]


def pe_dots(inside):
    out = []
    for x, y in PE_BG:
        out.append(dot(x, y, 'bg' if inside(x, y) else 'bg!40', r=0.04))
    for t, pts in PE_TRACK.items():
        for x, y in pts:
            if (x, y) == QUERY:
                continue
            out.append(dot(x, y, t if inside(x, y) else f'{t}!35', r=0.045))
    qx, qy = QUERY
    out.append(
        f'\\node[star, star points=5, star point ratio=2.3, fill=tA, draw=white, line width=0.3pt, '
        f'inner sep=0pt, minimum size=2.3mm] at ({f(qx)},{f(qy)}) {{}};'
    )
    return out


def icon_attn_window(half=0.13):
    qx = QUERY[0]
    out = [
        f'\\fill[attentionregion] ({f(qx - half)},-0.56) rectangle ({f(qx + half)},0.56);',
        f'\\draw[black!35, line width=0.35pt] ({f(qx - half)},-0.56) -- ({f(qx - half)},0.56) '
        f'({f(qx + half)},-0.56) -- ({f(qx + half)},0.56);',
    ]
    return pe_axes() + out + pe_dots(lambda x, y: abs(x - qx) < half)


def icon_attn_box(hx=0.5, hy=0.17):
    qx, qy = QUERY
    out = [
        f'\\fill[attentionregion] ({f(qx - hx)},{f(qy - hy)}) rectangle ({f(qx + hx)},{f(qy + hy)});',
        f'\\draw[black!35, line width=0.35pt] ({f(qx - hx)},{f(qy - hy)}) rectangle ({f(qx + hx)},{f(qy + hy)});',
    ]
    return pe_axes() + out + pe_dots(lambda x, y: abs(x - qx) < hx and abs(y - qy) < hy)


def icon_attn_graph():
    qx, qy = QUERY
    a = PE_TRACK['tA']

    def d(p, q):
        return math.hypot(p[0] - q[0], p[1] - q[1])

    # module-map neighbours of the query: its own particle's hits on the adjacent layers plus wrong ones
    def ang(p):
        return math.degrees(math.atan2(p[1] - qy, p[0] - qx)) % 360

    picked = [ang(a[1]), ang(a[3])]
    wrong = []
    for p in sorted(PE_BG, key=lambda p: d(p, QUERY)):
        if 0.17 < d(p, QUERY) < 0.42 and all(min(abs(ang(p) - g), 360 - abs(ang(p) - g)) > 50 for g in picked):
            wrong.append(p)
            picked.append(ang(p))
        if len(wrong) == 3:
            break
    nbrs = [a[1], a[3]] + wrong
    every = PE_BG + [p for pts in PE_TRACK.values() for p in pts]
    out = []
    # the rest of the graph around the neighbours, faint
    for n in nbrs:
        for p in sorted((p for p in every if p != n and p != QUERY), key=lambda p: d(p, n))[:2]:
            out.append(poly([n, p], 'black!22, line width=0.35pt'))
    out += [poly([QUERY, p], 'black!70, line width=0.65pt') for p in nbrs]
    sel = set(nbrs)
    return pe_axes() + out + pe_dots(lambda x, y: (x, y) in sel)


def icon_attn_all():
    """Attention to every hit: the whole (phi, eta) plane shaded."""
    out = ['\\fill[attentionregion] (-0.86,-0.56) rectangle (0.88,0.56);']
    return pe_axes() + out + pe_dots(lambda x, y: True)


# ---- hidden (embedding) space: the particles' hits cluster, background spreads -----------------------
HS_CENTRE = {'tA': (-0.42, 0.24), 'tB': (0.02, -0.26), 'tC': (0.46, 0.22)}
hs_rng = random.Random(11)
HS_TRACK = {
    t: [(cx + 0.11 * math.cos(2.4 * i + k), cy + 0.09 * math.sin(2.4 * i + k)) for i in range(6)]
    for k, (t, (cx, cy)) in enumerate(HS_CENTRE.items())
}
HS_BG = []
while len(HS_BG) < 16:
    p = (hs_rng.uniform(-0.82, 0.82), hs_rng.uniform(-0.52, 0.52))
    if all(math.hypot(p[0] - c[0], p[1] - c[1]) > 0.24 for c in HS_CENTRE.values()) and all(
        math.hypot(p[0] - q[0], p[1] - q[1]) > 0.14 for q in HS_BG
    ):
        HS_BG.append(p)


def hs_axes():
    return [
        '\\draw[black!55, line width=0.4pt, -{Latex[length=1mm, width=1mm]}] (-0.92,-0.6) -- (0.92,-0.6);',
        '\\draw[black!55, line width=0.4pt, -{Latex[length=1mm, width=1mm]}] (-0.92,-0.6) -- (-0.92,0.6);',
        '\\node[annot, rotate=90, anchor=south, inner sep=1pt] at (-0.93,0) {hidden state};',
    ]


def hs_dots(faint=False):
    out = [dot(x, y, 'bg!60' if faint else 'bg', r=0.04) for x, y in HS_BG]
    for t, pts in HS_TRACK.items():
        out += [dot(x, y, t, r=0.045) for x, y in pts]
    return out


def icon_attn_knn():
    """Nearest neighbours of one hit in the hidden state."""
    q = HS_TRACK['tA'][0]
    every = HS_BG + [p for t, pts in HS_TRACK.items() for p in pts if p != q]
    nbrs = sorted(every, key=lambda p: math.hypot(p[0] - q[0], p[1] - q[1]))[:4]
    out = [
        f'\\draw[black!30, line width=0.35pt, dashed] ({f(q[0])},{f(q[1])}) circle '
        f'({f(math.hypot(nbrs[-1][0] - q[0], nbrs[-1][1] - q[1]) + 0.04)});'
    ]
    out += [poly([q, p], 'black!70, line width=0.65pt') for p in nbrs]
    out += hs_dots(faint=True)
    out.append(
        f'\\node[star, star points=5, star point ratio=2.3, fill=tA, draw=white, line width=0.3pt, '
        f'inner sep=0pt, minimum size=2.3mm] at ({f(q[0])},{f(q[1])}) {{}};'
    )
    return hs_axes() + out


def icon_condensation():
    """Condensation points (large) with a radius; hits inside become one track."""
    out = []
    for t, (cx, cy) in HS_CENTRE.items():
        out.append(f'\\draw[{t}, line width=0.6pt, dashed] ({f(cx)},{f(cy)}) circle (0.19);')
    out += hs_dots()
    for t in HS_CENTRE:
        x, y = HS_TRACK[t][2]
        out.append(f'\\fill[{t}, draw=black!70, line width=0.5pt] ({f(x)},{f(y)}) circle (0.075);')
    return hs_axes() + out


def icon_bins():
    """Per-hit classes: a grid of track-parameter bins, each hit's predicted bin filled in its particle colour."""
    nx, ny, w, h = 8, 5, 0.19, 0.19
    x0, y0 = -0.76, -0.44
    cells = {(1, 3): 'tA', (4, 1): 'tB', (6, 3): 'tC'}
    out = []
    for (i, j), t in cells.items():
        out.append(f'\\fill[{t}!55] ({f(x0 + i * w)},{f(y0 + j * h)}) rectangle ++({f(w)},{f(h)});')
    for i in range(nx + 1):
        out.append(f'\\draw[black!25, line width=0.3pt] ({f(x0 + i * w)},{f(y0)}) -- ++(0,{f(ny * h)});')
    for j in range(ny + 1):
        out.append(f'\\draw[black!25, line width=0.3pt] ({f(x0)},{f(y0 + j * h)}) -- ++({f(nx * w)},0);')
    for (i, j), t in cells.items():
        cx, cy = x0 + (i + 0.5) * w, y0 + (j + 0.5) * h
        for dx, dy in ((-0.045, 0.04), (0.045, 0.04), (0, -0.045)):
            out.append(dot(cx + dx, cy + dy, t, r=0.032))
    out.append(f'\\node[annot, anchor=north] at ({f(x0 + nx * w / 2)},{f(y0 - 0.01)}) {{$\\phi$ bin}};')
    out.append(
        f'\\node[annot, rotate=90, anchor=south] at ({f(x0 - 0.02)},{f(y0 + ny * h / 2)}) '
        f'{{$\\eta$, $q/p_\\mathrm{{T}}$}};'
    )
    return out


def icon_components():
    """Connected components of the kept edges: one component per particle, background hits isolated."""
    out = layers() + [dot(x, y, 'bg!45') for x, y in bg_hits()]
    for p, q, t in candidate_edges():
        if t is not None:
            out.append(poly([p, q], f'{t}, line width=1.4pt'))
    for t in TRACKS:
        pts = track_hits(t)
        xs, ys = [p[0] for p in pts], [p[1] for p in pts]
        out.append(
            f'\\draw[{t}, line width=0.4pt, rounded corners=2pt, dashed] ({f(min(xs) - 0.08)},'
            f'{f(min(ys) - 0.08)}) rectangle ({f(max(xs) + 0.08)},{f(max(ys) + 0.08)});'
        )
        out += [dot(x, y, t) for x, y in pts]
    return out


# ---- decoder mask matrix -----------------------------------------------------------------------------
def icon_decoder():
    ncol, nrow, w, h = 12, 6, 0.115, 0.13
    x0, y0 = -0.72, -0.40
    rows = {5: ('tA', [0, 2, 4, 7, 9, 11]), 3: ('tB', [0, 3, 5, 6, 8, 10]), 1: ('tC', [1, 3, 5, 6, 8, 10])}
    rows[3] = ('tB', [0, 1, 4, 6, 8, 10])
    rows[1] = ('tC', [2, 3, 5, 7, 9, 11])
    out = []
    for r, (t, cols) in rows.items():
        for c in cols:
            out.append(f'\\fill[{t}] ({f(x0 + c * w)},{f(y0 + r * h)}) rectangle ++({f(w)},{f(h)});')
    for c in range(ncol + 1):
        out.append(f'\\draw[black!18, line width=0.25pt] ({f(x0 + c * w)},{f(y0)}) -- ++(0,{f(nrow * h)});')
    for r in range(nrow + 1):
        out.append(f'\\draw[black!18, line width=0.25pt] ({f(x0)},{f(y0 + r * h)}) -- ++({f(ncol * w)},0);')
    out.append(f'\\draw[black!50, line width=0.4pt] ({f(x0)},{f(y0)}) rectangle ++({f(ncol * w)},{f(nrow * h)});')
    # object score per query: filled = valid track, open = null
    xs = x0 + ncol * w + 0.12
    for r in range(nrow):
        y = y0 + (r + 0.5) * h
        if r in rows:
            out.append(f'\\fill[{rows[r][0]}] ({f(xs)},{f(y)}) circle (0.045);')
        else:
            out.append(f'\\draw[black!40, line width=0.35pt] ({f(xs)},{f(y)}) circle (0.04);')
    out.append(f'\\node[annot, rotate=90, anchor=south] at ({f(x0 - 0.02)},{f(y0 + nrow * h / 2)}) {{queries}};')
    out.append(f'\\node[annot, anchor=north] at ({f(x0 + ncol * w / 2)},{f(y0 - 0.01)}) {{hits}};')
    return out


# ---- transverse event display for the input panel --------------------------------------------------
def icon_event(radius=1.0):
    radii = [radius * (0.22 + 0.156 * i) for i in range(6)]
    out = [f'\\draw[black!12, line width=0.5pt] (0,0) circle ({f(r)});' for r in radii]
    rr = random.Random(3)
    for r in radii:
        n = int(10 + 9 * r / radius)
        for _ in range(n):
            a = rr.uniform(0, 2 * math.pi)
            out.append(dot(r * math.cos(a), r * math.sin(a), 'bg', r=0.04))
    for t, theta, big_r, s in (('tA', 35, 1.5, 1), ('tB', 150, 2.6, -1), ('tC', 265, 1.1, 1)):
        for r in radii:
            phi = math.radians(theta) + s * math.asin(min(1.0, r / (2 * big_r)))
            out.append(dot(r * math.cos(phi), r * math.sin(phi), t, r=0.05))
    out.append('\\fill[black!70] (0,0) circle (0.03);')
    return out


# ---- loss icons (Fig. C) ----------------------------------------------------------------------------
def icon_hit_bce():
    kinds = ['tA', 'bg', 'tB', 'bg', 'bg', 'tC', 'bg', 'tA', 'bg', 'tB']
    score = [0.62, 0.12, 0.55, 0.20, 0.08, 0.66, 0.15, 0.50, 0.26, 0.58]
    out, base = [], -0.45
    for k, (t, h) in enumerate(zip(kinds, score)):  # noqa: B905
        x = -0.72 + 0.16 * k
        out.append(f'\\fill[{t}] ({f(x - 0.05)},{f(base)}) rectangle ({f(x + 0.05)},{f(base + h)});')
        out.append(dot(x, 0.42, t))
    out.append(f'\\draw[black!50, line width=0.4pt] (-0.84,{f(base)}) -- (0.84,{f(base)});')
    out.append(
        f'\\draw[black!60, line width=0.5pt, dash pattern=on 1.5pt off 1pt] (-0.84,{f(base + 0.36)}) -- (0.84,{f(base + 0.36)});'
    )
    out.append(f'\\node[annot, anchor=west] at (0.9,{f(base + 0.36)}) {{cut}};')
    return out


QUERY_ROWS = [0.45, 0.27, 0.09, -0.09, -0.27, -0.45]
MATCH = {0: 'tA', 2: 'tB', 3: 'tC'}


def icon_matching():
    xq, xp = -0.5, 0.5
    parts = {'tA': 0.3, 'tB': 0.0, 'tC': -0.3}
    out = []
    for r, t in MATCH.items():
        out.append(poly([(xq, QUERY_ROWS[r]), (xp, parts[t])], f'{t}, line width=0.9pt'))
    for r, y in enumerate(QUERY_ROWS):
        if r in MATCH:
            out.append(dot(xq, y, MATCH[r]))
        else:
            out.append(f'\\draw[black!45, line width=0.4pt] ({f(xq)},{f(y)}) circle (0.045);')
    for t, y in parts.items():
        out.append(
            f'\\node[star, star points=5, star point ratio=2.3, fill={t}, inner sep=0pt, minimum size=2.4mm] '
            f'at ({f(xp)},{f(y)}) {{}};'
        )
    out.append(f'\\node[annot, anchor=north] at ({f(xq)},-0.53) {{queries}};')
    out.append(f'\\node[annot, anchor=north] at ({f(xp)},-0.53) {{particles}};')
    return out


def icon_object_bce():
    pred = [0.92, 0.10, 0.84, 0.75, 0.22, 0.06]
    out, x0 = [], -0.45
    for r, (y, p) in enumerate(zip(QUERY_ROWS, pred)):  # noqa: B905
        if r in MATCH:
            out.append(dot(x0 - 0.18, y, MATCH[r]))
            col = MATCH[r]
            tgt = '1'
        else:
            out.append(f'\\draw[black!45, line width=0.4pt] ({f(x0 - 0.18)},{f(y)}) circle (0.045);')
            col = 'bg'
            tgt = '0'
        out.append(f'\\fill[black!7] ({f(x0)},{f(y - 0.055)}) rectangle ({f(x0 + 0.9)},{f(y + 0.055)});')
        out.append(f'\\fill[{col}] ({f(x0)},{f(y - 0.055)}) rectangle ({f(x0 + 0.9 * p)},{f(y + 0.055)});')
        out.append(f'\\node[annot] at ({f(x0 + 1.08)},{f(y)}) {{{tgt}}};')
    return out


def icon_mask_loss():
    true = [1, 0, 1, 0, 0, 1, 0, 1, 0, 1, 0, 1]
    pred = [0.9, 0.15, 0.75, 0.05, 0.3, 0.85, 0.1, 0.6, 0.2, 0.95, 0.05, 0.7]
    w, h, x0 = 0.11, 0.2, -0.55
    out = []
    for y, vals in ((0.1, pred), (-0.3, true)):
        for c, v in enumerate(vals):
            if v > 0:
                out.append(f'\\fill[tA, opacity={v:.2f}] ({f(x0 + c * w)},{f(y)}) rectangle ++({f(w)},{f(h)});')
        for c in range(len(vals) + 1):
            out.append(f'\\draw[black!18, line width=0.25pt] ({f(x0 + c * w)},{f(y)}) -- ++(0,{f(h)});')
        out.append(f'\\draw[black!50, line width=0.4pt] ({f(x0)},{f(y)}) rectangle ++({f(len(vals) * w)},{f(h)});')
    out.append(f'\\node[annot, anchor=east] at ({f(x0 - 0.04)},{f(0.1 + h / 2)}) {{predicted}};')
    out.append(f'\\node[annot, anchor=east] at ({f(x0 - 0.04)},{f(-0.3 + h / 2)}) {{true}};')
    return out


graph_knn = r"""\path[latent region] plot[smooth cycle,tension=.78] coordinates
    {(-.52,.08) (-.41,.27) (-.24,.38) (-.08,.30) (.11,.24) (.14,.07)
     (.09,-.10) (-.08,-.13) (-.26,-.24) (-.43,-.14)};
  \foreach \p in {(.70,.44),(.65,-.38),(-.68,-.34)}
    \draw[black!70,line width=.65pt] (-.20,.07) -- \p;
  \foreach \p in {(-.60,.43),(.10,-.39),(.52,.05),(-.78,-.04),(.22,.49),
                  (-.76,.24),(-.29,-.43),(.39,-.31),(.48,.40)}
    \filldraw[fill=bg!40,draw=white,line width=.25pt] \p circle (.040);
  \foreach \p in {(.70,.44),(-.68,-.34)}
    \filldraw[fill=tA,draw=white,line width=.25pt] \p circle (.045);
  \foreach \p in {(-.39,.18),(-.21,.27),(.02,-.03),(-.26,-.14)}
    \filldraw[fill=tA,draw=white,line width=.25pt] \p circle (.045);
  \foreach \p in {(.65,-.38),(.01,.19),(-.42,-.04)}
    \filldraw[fill=bg,draw=white,line width=.30pt] \p circle (.040);
  \node[star,star points=5,star point ratio=2.3,fill=tA,draw=white,line width=.3pt,inner sep=0pt,minimum size=2.3mm] at (-.20,.07) {};""".splitlines()


ICONS = {
    'IconHitBCE': icon_hit_bce(),
    'IconMatching': icon_matching(),
    'IconObjectBCE': icon_object_bce(),
    'IconMaskLoss': icon_mask_loss(),
    'IconHits': icon_hits(),
    'IconFilter': icon_filter(2),
    'IconFilterTight': icon_filter(6),
    'IconFilterEdge': icon_filter(6, edges=True),
    'IconSeeding': icon_seeding(),
    'IconCKF': icon_ckf(),
    'IconAmbiguity': icon_ambiguity(),
    'IconGraph': icon_graph(),
    'IconGNN': icon_gnn(),
    'IconWalk': icon_walk(),
    'IconTracks': icon_tracks(),
    'IconTracksShared': icon_tracks(shared=True),
    'IconAttnWindow': icon_attn_window(),
    'IconAttnBox': icon_attn_box(),
    'IconAttnGraph': icon_attn_graph(),
    'IconGraphKNN': pe_axes('u', 'v') + graph_knn,
    'IconDecoder': icon_decoder(),
    'IconEvent': icon_event(),
    'IconAttnAll': icon_attn_all(),
    'IconAttnKNN': icon_attn_knn(),
    'IconCondensation': icon_condensation(),
    'IconBins': icon_bins(),
    'IconComponents': icon_components(),
}

with open(OUT, 'w') as fh:
    fh.write('% Generated by make_icons.py: do not edit by hand.\n')
    for name, lines in ICONS.items():
        fh.write(f'\\newcommand{{\\{name}}}{{%\n  ' + '\n  '.join(lines) + '}\n')
print(f'wrote {OUT}: {len(ICONS)} icons')
