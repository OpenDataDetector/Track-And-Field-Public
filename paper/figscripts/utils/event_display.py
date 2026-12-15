"""Front-page event display (paper/results/frontpage): loading, helix trajectories and ink compositing.

Ported from $SCRATCH/event-displays/twenty/scripts (raw3174.py, stack.py, light.py,
03_charge_refine.py, 03_charge_bal.py and jets_render.py). Display only: the paths are not a track fit.

Trajectory: production vertex, then the particle's true hits ordered by time. Between consecutive points the path is
a helix arc in x-y with radius R = pT / (0.3 B |q|) (B = 3 T), or the radius of the circle through the segment and the
next point when that is smaller (energy loss). The arc turns in the direction set by the charge, the short or the long
arc is chosen for tangent continuity, and the flight time between the two points adds at most one whole turn, so
loopers that circle between layers keep their loop. z is linear along the arc.
"""

import hashlib
import json
from pathlib import Path

import numpy as np
import polars as pl

RESULTS = Path(__file__).resolve().parents[2] / 'results/frontpage'
FILES = ('dijet-scan.csv', 'dijet-top5.csv', 'event6709.npz', 'frontpage.json')
C_MM_NS = 299.792458
B_T = 3.0
PT_EDGES = np.array([0, 0.01, 0.03, 0.06, 0.1, 0.2, 0.35, 0.5, 0.8, 1.2, 2.0, 4.0, 1e9])
ETA_EDGES = np.array([0, 0.5, 1.0, 1.5, 2.5, np.inf])
ETA_CENTRES = np.array([0.25, 0.75, 1.25, 2.0, 3.0])
# ink weight per pT bin (03_charge_bal.ALPHA); bins >= HIGH_PT_BIN (pT > 1.2 GeV) get the halo
ALPHA = [0.01, 0.2, 0.2, 0.18, 0.12, 0.055, 0.04, 0.04, 0.07, 0.16, 0.3, 0.6]
HIGH_PT_BIN = 9
ETA_WEIGHT = np.maximum(np.exp(-(ETA_CENTRES**2)), 0.15)


def verify(results=RESULTS):
    expected = {}
    for line in (results / 'SHA256SUMS').read_text().splitlines():
        digest, name = line.split()
        expected[name] = digest
    if sorted(expected) != sorted(FILES):
        raise ValueError(f'{results}/SHA256SUMS lists {sorted(expected)}')
    for name, digest in expected.items():
        if hashlib.sha256((results / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f'{results}/{name}: sha256 differs from SHA256SUMS')


def load(results=RESULTS):
    """(meta, hits, particles) of the displayed event, as polars frames in the source dtypes; checks SHA256SUMS."""
    verify(results)
    meta = json.loads((results / 'frontpage.json').read_text())
    with np.load(results / meta['extract']['file']) as z:
        p = pl.DataFrame({c: z[f'particle_{c}'] for c in meta['extract']['particle_columns']})
        h = pl.DataFrame({c: z[f'hit_{c}'] for c in meta['extract']['hit_columns']})
    p = p.with_columns(pt=(pl.col('px') ** 2 + pl.col('py') ** 2).sqrt())
    return meta, h, p


# ------------------------------------------------------------------ trajectories
def field_sign(h, p):
    """+1 if positive particles turn counter-clockwise in x-y, measured on primaries with >= 3 hits."""
    q = p.filter(pl.col('primary') & (pl.col('charge').abs() == 1) & (pl.col('pt') > 0.3))
    hh = h.join(q.select('particle_id', 'charge'), on='particle_id').sort(['particle_id', 'time'])
    s = []
    for (_,), g in hh.group_by(['particle_id'], maintain_order=True):
        if len(g) < 3:
            continue
        a = g.select('true_x', 'true_y').to_numpy()[:3]
        u_, w_ = a[1] - a[0], a[2] - a[1]
        cr = u_[0] * w_[1] - u_[1] * w_[0]
        s.append(np.sign(cr) * g['charge'][0])
        if len(s) > 400:
            break
    return int(np.sign(np.sum(s)))


def trajectories(h, p, min_pt=0.0, step_mm=0.4, max_turns=1.0):
    """Sampled helix paths in x-y (z linear). Returns (pts (N,3), particle index (N,), particle table in index order)."""
    q = p.filter((pl.col('charge') != 0) & (pl.col('pt') > min_pt))
    hh = h.select('particle_id', 'true_x', 'true_y', 'true_z', 'time').join(
        q.select('particle_id'), on='particle_id', how='semi'
    )
    q = q.join(hh.group_by('particle_id').agg(nh=pl.len()), on='particle_id', how='inner').sort('particle_id')
    sgn = field_sign(h, p)
    vtx = q.select(particle_id='particle_id', true_x='vx', true_y='vy', true_z='vz', time='time')
    hh = pl.concat([vtx.with_columns(pl.col('time') - 1e-6), hh.select(vtx.columns)])
    hh = hh.join(q.select('particle_id', pl.int_range(pl.len()).alias('k')), on='particle_id').sort(['k', 'time'])
    k = hh['k'].to_numpy()
    X = hh.select('true_x', 'true_y', 'true_z').to_numpy().astype(np.float64)
    t = hh['time'].to_numpy().astype(np.float64)
    same = k[1:] == k[:-1]
    i0 = np.nonzero(same)[0]
    i1 = i0 + 1
    kk = k[i0]
    pt = q['pt'].to_numpy().astype(np.float64)
    qa = np.abs(q['charge'].to_numpy().astype(np.float64))
    E = q['energy'].to_numpy().astype(np.float64)
    R0 = pt[kk] * 1000.0 / (0.3 * B_T * qa[kk])
    s = sgn * np.sign(q['charge'].to_numpy()[kk])  # +1: counter-clockwise
    P0, P1 = X[i0, :2], X[i1, :2]
    d = P1 - P0
    c = np.hypot(d[:, 0], d[:, 1])
    # local radius from the circle through this segment and the next point (energy loss shrinks R below R0)
    nxt = np.zeros(len(i0), bool)
    has2 = i1 + 1 < len(k)
    nxt[has2] = k[np.minimum(i1 + 1, len(k) - 1)][has2] == kk[has2]
    P2 = X[np.minimum(i1 + 1, len(k) - 1), :2]
    a_, b_, c_ = c, np.hypot(*(P2 - P1).T), np.hypot(*(P2 - P0).T)
    area2 = np.abs((P1[:, 0] - P0[:, 0]) * (P2[:, 1] - P0[:, 1]) - (P1[:, 1] - P0[:, 1]) * (P2[:, 0] - P0[:, 0]))
    Rtri = np.where(nxt & (area2 > 1e-6) & (b_ > 0.5) & (c_ > 0.5), a_ * b_ * c_ / np.maximum(2 * area2, 1e-12), np.inf)
    R = np.minimum(R0, Rtri)
    Rs = np.maximum(R, 0.5 * c * 1.000001)
    th_short = 2 * np.arcsin(np.clip(c / (2 * Rs), 0, 1))
    nrm = np.column_stack([-d[:, 1], d[:, 0]]) / np.maximum(c, 1e-12)[:, None]
    h0 = np.sqrt(np.maximum(Rs**2 - 0.25 * c**2, 0))
    Cs = 0.5 * (P0 + P1) + (s * h0)[:, None] * nrm  # centre of the short arc
    Cl = 0.5 * (P0 + P1) - (s * h0)[:, None] * nrm  # centre of the long arc

    def tangent(P, Cc):  # direction of motion at P for rotation sense s around Cc
        v = P - Cc
        tng = s[:, None] * np.column_stack([-v[:, 1], v[:, 0]])
        return tng / np.maximum(np.hypot(*tng.T), 1e-12)[:, None]

    ts0, tl0, ts1, tl1 = tangent(P0, Cs), tangent(P0, Cl), tangent(P1, Cs), tangent(P1, Cl)
    # tangent continuity: choose short or long arc, walking each particle's segments in order
    first = np.r_[True, kk[1:] != kk[:-1]]
    rank = np.arange(len(i0)) - np.maximum.accumulate(np.where(first, np.arange(len(i0)), 0))
    mom = q.select('px', 'py').to_numpy().astype(np.float64)
    prev = mom[kk] / np.maximum(np.hypot(*mom[kk].T), 1e-12)[:, None]
    longarc = np.zeros(len(i0), bool)
    order = np.argsort(rank, kind='stable')
    bounds = np.searchsorted(rank[order], np.arange(rank.max() + 2 if len(rank) else 1))
    endt = np.zeros_like(prev)
    for j in range(len(bounds) - 1):
        idx = order[bounds[j] : bounds[j + 1]]
        if j > 0:
            prev[idx] = endt[idx - 1]
        use_long = (np.sum(tl0[idx] * prev[idx], 1) > np.sum(ts0[idx] * prev[idx], 1)) & (R[idx] > 0.5 * c[idx] * 1.02)
        longarc[idx] = use_long
        endt[idx] = np.where(use_long[:, None], tl1[idx], ts1[idx])
    vt = C_MM_NS * np.clip(pt[kk] / np.maximum(E[kk], 1e-9), 0, 1)
    th = np.where(longarc, 2 * np.pi - th_short, th_short)
    th_dt = vt * np.maximum(t[i1] - t[i0], 0) / Rs
    turns = np.clip(np.floor((th_dt - th) / (2 * np.pi) + 0.25), 0, max_turns)
    th = th + 2 * np.pi * turns
    C = np.where(longarc[:, None], Cl, Cs)
    a0 = np.arctan2(P0[:, 1] - C[:, 1], P0[:, 0] - C[:, 0])
    L = Rs * th
    n = np.clip(np.ceil(np.maximum(L, c) / step_mm), 1, 20000).astype(np.int64)
    seg = np.repeat(np.arange(len(i0)), n)
    u = (np.arange(n.sum()) - np.repeat(np.cumsum(n) - n, n)) / np.repeat(n, n)
    ang = a0[seg] + s[seg] * th[seg] * u
    x = C[seg, 0] + Rs[seg] * np.cos(ang)
    y = C[seg, 1] + Rs[seg] * np.sin(ang)
    straight = R[seg] > 1e6
    x = np.where(straight, P0[seg, 0] + d[seg, 0] * u, x)
    y = np.where(straight, P0[seg, 1] + d[seg, 1] * u, y)
    z = X[i0[seg], 2] + (X[i1[seg], 2] - X[i0[seg], 2]) * u
    return np.column_stack([x, y, z]), kk[seg], q


# ------------------------------------------------------------------ image
def accumulate(xs, ys, w, extent, shape):
    """Bilinear splat of weights w (N,) or (N,C) onto an image of shape (H, W); extent = (x0, x1, y0, y1)."""
    H, W = shape
    x0, x1, y0, y1 = extent
    fx = (xs - x0) / (x1 - x0) * W - 0.5
    fy = (y1 - ys) / (y1 - y0) * H - 0.5
    ix, iy = np.floor(fx).astype(np.int64), np.floor(fy).astype(np.int64)
    ax, ay = fx - ix, fy - iy
    w = w if w.ndim == 2 else w[:, None]
    out = np.zeros((H * W, w.shape[1]))
    for dx, dy, ww in ((0, 0, (1 - ax) * (1 - ay)), (1, 0, ax * (1 - ay)), (0, 1, (1 - ax) * ay), (1, 1, ax * ay)):
        jx, jy = ix + dx, iy + dy
        ok = (jx >= 0) & (jx < W) & (jy >= 0) & (jy < H)
        idx = jy[ok] * W + jx[ok]
        for ch in range(w.shape[1]):
            out[:, ch] += np.bincount(idx, weights=w[ok, ch] * ww[ok], minlength=H * W)
    return out.reshape(H, W, w.shape[1])


def blur(img, sigma):
    from scipy.ndimage import gaussian_filter

    if sigma <= 0:
        return img
    return np.stack([gaussian_filter(img[..., c], sigma) for c in range(img.shape[-1])], -1)


def radial_mask(n, lim=1060.0, rmax=1040.0, soft=8.0):
    c = (np.arange(n) + 0.5) / n * 2 * lim - lim
    r = np.hypot(c[None, :], c[:, None])
    return np.clip((rmax - r) / soft + 0.5, 0, 1)


# ------------------------------------------------------------------ colour
def hexrgb(hx):
    hx = hx.lstrip('#')
    return np.array([int(hx[i : i + 2], 16) / 255 for i in (0, 2, 4)])


def srgb_to_lin(c):
    c = np.asarray(c, np.float64)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def oklab(rgb):
    lin = srgb_to_lin(rgb)
    M1 = np.array(
        [
            [0.4122214708, 0.5363325363, 0.0514459929],
            [0.2119034982, 0.6806995451, 0.1073969566],
            [0.0883024619, 0.2817188376, 0.6299787005],
        ]
    )
    M2 = np.array(
        [
            [0.2104542553, 0.7936177850, -0.0040720468],
            [1.9779984951, -2.4285922050, 0.4505937099],
            [0.0259040371, 0.7827717662, -0.8086757660],
        ]
    )
    return np.cbrt(lin @ M1.T) @ M2.T


def absorb(rgb):
    return -np.log(np.clip(rgb, 0.02, 1.0))


def lum_scale(a, target):
    """Scale s so that one unit of absorbance a, exp(-a s), has OKLab lightness 'target' (bisection)."""
    lo, hi = 1e-3, 50.0
    for _ in range(50):
        s = 0.5 * (lo + hi)
        if oklab(np.exp(-a * s))[0] > target:
            lo = s
        else:
            hi = s
    return s


def pair_absorb(cp, cn):
    """Equal-lightness absorbances, calibrated to the pair's mean unit-density lightness after mean normalisation."""
    ap, an = absorb(cp), absorb(cn)
    t = 0.5 * (oklab(np.exp(-ap / ap.mean()))[0] + oklab(np.exp(-an / an.mean()))[0])
    return ap * lum_scale(ap, t), an * lum_scale(an, t), t
