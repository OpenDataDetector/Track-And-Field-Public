"""Front-page event display (fig/frontpage_event6709.jpg) from paper/results/frontpage only.

Port of jets_render.py version b ($SCRATCH/event-displays/twenty/scripts): ttbar PU200 event 6709 of
the 1,000 diagnostic events, the hardest central dijet pair of the scan in dijet-scan.csv. Every charged particle with
a hit is drawn as a helix through its true hits in x-y (|z| < 1,100 mm, |x|, |y| < 1,060 mm, 0.35 mm samples) and
splatted into four channels: positive and negative charge, each below and above pT 1.2 GeV.

Weights per particle: ink weight of its pT bin; eta weight g = max(exp(-eta_c^2), 0.15) of its |eta| bin; a charge
balance per pT bin that gives positive and negative particles equal eta-weighted ink inside the image; for
hard-scatter particles a jet weight 1 + A exp(-(dR/s)^2), A = 2, s = 0.1, dR to the nearer jet axis. Above 1.2 GeV the
line gets a halo: 0.5 x the line plus a Gaussian blur with sigma 0.6 px. Inks #A0522D (positive) and #1C3F6D
(negative) are absorbances scaled to equal OKLab lightness per unit density; pixel = exp(-0.8 D^0.7) on white.
Writes the 3,600 px PNG (--png) and the paper JPEG: 2,400 px, LANCZOS, quality 93, 4:4:4, optimized Huffman tables.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from figscripts.utils import event_display as ed

NPT, NE = len(ed.PT_EDGES) - 1, len(ed.ETA_EDGES) - 1


def render(meta, h, p):
    """uint8 RGB image (size x size x 3) and a record of the per-bin balance and the jet-core counts."""
    r = meta['render']
    size, lim, A, s = r['size_px'], r['half_width_mm'], r['jet_weight']['A'], r['jet_weight']['s']
    pts, k, q = ed.trajectories(h, p, min_pt=0.0, step_mm=r['step_mm'])
    keep = np.abs(pts[:, 2]) < r['zmax_mm']
    xs, ys, k = pts[keep, 0], pts[keep, 1], k[keep]
    del pts, keep
    pt = q['pt'].to_numpy()
    ptb = np.clip(np.searchsorted(ed.PT_EDGES, pt, side='right') - 1, 0, NPT - 1)
    neg = q['charge'].to_numpy() < 0
    eta = np.arcsinh(q['pz'].to_numpy() / np.maximum(pt, 1e-9))
    phi = np.arctan2(q['py'].to_numpy(), q['px'].to_numpy())
    eb = np.clip(np.searchsorted(ed.ETA_EDGES, np.abs(eta), side='right') - 1, 0, NE - 1)
    hs = q['vertex_primary'].to_numpy() == 1
    jets = meta['jets']
    dr = np.minimum(*[np.hypot(eta - jets[f'eta{j}'], np.angle(np.exp(1j * (phi - jets[f'phi{j}'])))) for j in (1, 2)])
    inside = (np.abs(xs) < lim) & (np.abs(ys) < lim)
    ge = ed.ETA_WEIGHT[eb] * np.bincount(k[inside], minlength=len(q)).astype(float)
    wp = np.bincount(ptb[~neg], weights=ge[~neg], minlength=NPT)
    wn = np.bincount(ptb[neg], weights=ge[neg], minlength=NPT)
    with np.errstate(divide='ignore', invalid='ignore'):  # empty pT bins are never indexed
        fp, fn, ratio = (wp + wn) / (2 * wp), (wp + wn) / (2 * wn), wp / wn
    hj = np.where(hs, 1 + A * np.exp(-((dr / s) ** 2)), 1.0)
    w = np.asarray(ed.ALPHA)[ptb] * ed.ETA_WEIGHT[eb] * np.where(neg, fn[ptb], fp[ptb]) * hj
    ch = neg.astype(int) + 2 * (ptb >= ed.HIGH_PT_BIN)
    W = np.zeros((len(k), 4), np.float32)
    W[np.arange(len(k)), ch[k]] = w[k]
    out = ed.accumulate(xs, ys, W, (-lim, lim, -lim, lim), (size, size)).astype(np.float32)
    del W
    P, N = out[..., 0], out[..., 1]
    for c, lo in ((2, P), (3, N)):
        hi = out[..., c]
        lo += 0.5 * hi + ed.blur(hi[..., None], r['high_pt_halo_sigma_px'])[..., 0]
    ap, an, _ = ed.pair_absorb(ed.hexrgb(r['inks']['positive']), ed.hexrgb(r['inks']['negative']))
    m = ed.radial_mask(size, lim)
    D = (P * m)[..., None] * ap.astype(np.float32) + (N * m)[..., None] * an.astype(np.float32)
    img = np.clip(np.exp(-r['k'] * np.maximum(D, 0) ** r['comp']), 0, 1)
    record = {
        'samples': len(k),
        'particles': len(q),
        'pos_over_neg_per_pt_bin': ratio.tolist(),
        'hard_scatter_within_dr': {'0.1': int((hs & (dr < 0.1)).sum()), '0.2': int((hs & (dr < 0.2)).sum())},
    }
    return (img * 255 + 0.5).astype(np.uint8), record


def paper_jpeg(im, settings, path):
    small = im.resize((settings['size_px'], settings['size_px']), getattr(Image, settings['resample']))
    small.save(
        path,
        settings['format'],
        quality=settings['quality'],
        subsampling=settings['subsampling'],
        optimize=settings['optimize'],
    )
    return small


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--results', type=Path, default=ed.RESULTS)
    parser.add_argument('--out', type=Path, required=True, help='output directory')
    parser.add_argument('--png', action='store_true', help='also write the full-size PNG')
    args = parser.parse_args()
    meta, h, p = ed.load(args.results)
    pixels, record = render(meta, h, p)
    im = Image.fromarray(pixels)
    args.out.mkdir(parents=True, exist_ok=True)
    stem = f'frontpage_event{meta["event_id"]}'
    if args.png:
        im.save(args.out / f'{stem}.png', compress_level=3)
    paper_jpeg(im, meta['render']['paper'], args.out / f'{stem}.jpg')
    (args.out / f'{stem}.json').write_text(json.dumps({'event_id': meta['event_id'], **record}, indent=1) + '\n')
    print('wrote', args.out / f'{stem}.jpg', record['samples'], 'samples', flush=True)


if __name__ == '__main__':
    main()
