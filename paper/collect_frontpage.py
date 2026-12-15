"""Condense the front-page event display inputs into paper/results/frontpage/.

Port of scan_dijets.py, dijet_top5.py and the extraction step of jets_render.py
($SCRATCH/event-displays/twenty/scripts). Reads the raw ColliderML particle and hit tables of the
1,000 diagnostic PU200 events (paper1000_raw_chunks) and writes:

- dijet-scan.csv: the two leading hard-scatter cone jets of every event (the scan that chose the event);
- dijet-top5.csv: the five events with both jets at |eta| < 1 and the highest softer-jet pT, with the charged
  hard-scatter content of each jet cone;
- event<ID>.npz: the charged particles of the displayed event that have at least one hit, and their true hit
  positions and times, which is all the figure needs;
- frontpage.json: the event, its chunk, the jet axes, the source files with their sha256, and the render settings;
- SHA256SUMS.

Jet inputs: hard-scatter (vertex_primary == 1) primary particles, charged and neutral, that are leaves of the listed
record (no listed primary daughter), neutrinos removed. Jets: iterative cone R = 0.4 seeded by the highest-pT
remaining particle (seed pT > 5 GeV); the axis is the pT-weighted (eta, phi) centroid of the cone after 3
iterations; members are removed and the next seed is taken. No inference or evaluation is run.

    uv run --locked --only-group dataset-analysis python paper/collect_frontpage.py \
        [--raw-chunks DIR] [--event 6709] [--output DIR]
"""

import argparse
import csv
import hashlib
import json
import os
import zipfile
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

RAW = Path(os.path.expandvars('$SCRATCH/newgraphs/paper1000_raw_chunks'))
OUTPUT = Path(__file__).resolve().parent / 'results/frontpage'
EVENT = 6709
SCAN_COLS = ['event_id', 'particle_id', 'parent_id', 'pdg_id', 'px', 'py', 'pz', 'vertex_primary', 'primary']
PARTICLE_COLS = [
    'particle_id',
    'charge',
    'px',
    'py',
    'pz',
    'vx',
    'vy',
    'vz',
    'time',
    'energy',
    'primary',
    'vertex_primary',
]
HIT_COLS = ['particle_id', 'true_x', 'true_y', 'true_z', 'time']
SCAN_FIELDS = ['event_id', 'chunk', 'n_in', 'pt1', 'eta1', 'phi1', 'n1', 'pt2', 'eta2', 'phi2', 'n2', 'dphi']
# Render settings of the paper figure (version b of jets_render.py); read by figscripts/figures/frontpage_event.py.
RENDER = {
    'jet_weight': {'A': 2.0, 's': 0.1, 'apply_to': 'hard_scatter'},
    'eta_weight': 'g = max(exp(-eta_c^2), 0.15) at the |eta| bin centres 0.25, 0.75, 1.25, 2.0, 3.0',
    'charge_balance': 'per pT bin, on the eta-weighted samples inside the image',
    'inks': {'positive': '#A0522D', 'negative': '#1C3F6D', 'lightness': 'equal OKLab lightness per unit density'},
    'k': 0.8,
    'comp': 0.7,
    'high_pt_halo_sigma_px': 0.6,
    'high_pt_min_gev': 1.2,
    'size_px': 3600,
    'half_width_mm': 1060.0,
    'zmax_mm': 1100.0,
    'step_mm': 0.35,
    'paper': {
        'size_px': 2400,
        'resample': 'LANCZOS',
        'format': 'JPEG',
        'quality': 93,
        'subsampling': '4:4:4',
        'optimize': True,
    },
}


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as stream:
        for block in iter(lambda: stream.read(1 << 24), b''):
            h.update(block)
    return h.hexdigest()


def dphi(a, b):
    return np.angle(np.exp(1j * (a - b)))


def cone_jets(pt, eta, phi, R=0.4, n=3, min_seed=5.0):
    left = np.ones(len(pt), bool)
    jets = []
    for _ in range(n):
        cand = np.flatnonzero(left)
        if len(cand) == 0:
            break
        s = cand[np.argmax(pt[cand])]
        if pt[s] < min_seed:
            break
        ae, ap = eta[s], phi[s]
        for _ in range(3):
            dr = np.hypot(eta - ae, dphi(phi, ap))
            m = left & (dr < R)
            w = pt[m]
            ae = np.sum(w * eta[m]) / w.sum()
            ap = np.angle(np.sum(w * np.exp(1j * phi[m])))
        dr = np.hypot(eta - ae, dphi(phi, ap))
        m = left & (dr < R)
        px, py = np.sum(pt[m] * np.cos(phi[m])), np.sum(pt[m] * np.sin(phi[m]))
        jets.append((float(np.hypot(px, py)), float(ae), float(ap), int(m.sum())))
        left &= ~m
    return jets


def scan(raw):
    rows = []
    for chunk in sorted(p for p in raw.iterdir() if p.is_dir()):
        t = pq.read_table(chunk / 'particles/events.parquet', columns=SCAN_COLS)
        for i in range(t.num_rows):
            eid = int(t.column('event_id')[i].as_py())
            g = {c: np.asarray(t.column(c)[i].values) for c in SCAN_COLS[1:]}
            hs = g['primary'] & (g['vertex_primary'] == 1)
            pid = g['particle_id'][hs]
            parents = set(g['parent_id'][hs].tolist())
            leaf = ~np.isin(pid, np.fromiter(parents, dtype=pid.dtype, count=len(parents)))
            nu = np.isin(np.abs(g['pdg_id'][hs]), [12, 14, 16])
            sel = leaf & ~nu
            px, py, pz = g['px'][hs][sel], g['py'][hs][sel], g['pz'][hs][sel]
            pt = np.hypot(px, py)
            eta = np.arcsinh(pz / np.maximum(pt, 1e-9))
            phi = np.arctan2(py, px)
            j = cone_jets(pt, eta, phi)
            j += [(0.0, 0.0, 0.0, 0)] * (2 - len(j))
            (p1, e1, f1, n1), (p2, e2, f2, n2) = j[0], j[1]
            rows.append(
                dict(
                    event_id=eid,
                    chunk=chunk.name,
                    n_in=int(sel.sum()),
                    pt1=p1,
                    eta1=e1,
                    phi1=f1,
                    n1=n1,
                    pt2=p2,
                    eta2=e2,
                    phi2=f2,
                    n2=n2,
                    dphi=float(abs(dphi(f1, f2))),
                )
            )
        print(chunk.name, flush=True)
    return rows


def top5(raw, rows):
    central = [r for r in rows if abs(r['eta1']) < 1 and abs(r['eta2']) < 1]
    central.sort(key=lambda r: -min(r['pt1'], r['pt2']))
    out = []
    cols = ['event_id', 'charge', 'px', 'py', 'pz', 'vertex_primary', 'primary']
    for r in central[:5]:
        t = pq.read_table(
            raw / r['chunk'] / 'particles/events.parquet', columns=cols, filters=[('event_id', '=', r['event_id'])]
        )
        g = {c: np.asarray(t.column(c)[0].values) for c in cols[1:]}
        pt = np.hypot(g['px'], g['py'])
        eta = np.arcsinh(g['pz'] / np.maximum(pt, 1e-9))
        phi = np.arctan2(g['py'], g['px'])
        ch = (g['charge'] != 0) & (g['vertex_primary'] == 1) & g['primary']
        row = {k: r[k] for k in ('event_id', 'pt1', 'eta1', 'phi1', 'pt2', 'eta2', 'phi2', 'dphi')}
        for j, (e, f) in enumerate(((r['eta1'], r['phi1']), (r['eta2'], r['phi2'])), 1):
            m = ch & (np.hypot(eta - e, dphi(phi, f)) < 0.4)
            row[f'jet{j}_nch_pt_gt_1'] = int((m & (pt > 1)).sum())
            row[f'jet{j}_lead_ch_pt'] = float(pt[m].max()) if m.any() else 0.0
            row[f'jet{j}_ch_sum_pt'] = float(pt[m].sum())
        out.append(row)
    return out


def extract(raw, chunk, eid):
    """Charged particles of the event with at least one hit, and their hits, in the source dtypes and order."""
    t = pq.read_table(
        raw / chunk / 'particles/events.parquet', columns=['event_id', *PARTICLE_COLS], filters=[('event_id', '=', eid)]
    )
    assert t.num_rows == 1, (chunk, eid, t.num_rows)
    p = {c: np.asarray(t.column(c)[0].values) for c in PARTICLE_COLS}
    t = pq.read_table(
        raw / chunk / 'hits/events.parquet', columns=['event_id', *HIT_COLS], filters=[('event_id', '=', eid)]
    )
    assert t.num_rows == 1, (chunk, eid, t.num_rows)
    h = {c: np.asarray(t.column(c)[0].values) for c in HIT_COLS}
    charged = p['particle_id'][p['charge'] != 0]
    hk = np.isin(h['particle_id'], charged)
    pk = (p['charge'] != 0) & np.isin(p['particle_id'], h['particle_id'][hk])
    stats = {
        'particles': len(p['particle_id']),
        'charged_particles': int((p['charge'] != 0).sum()),
        'kept_particles': int(pk.sum()),
        'hits': len(h['particle_id']),
        'kept_hits': int(hk.sum()),
    }
    return ({f'particle_{c}': p[c][pk] for c in PARTICLE_COLS} | {f'hit_{c}': h[c][hk] for c in HIT_COLS}), stats


def write_npz(path, arrays):
    """np.savez_compressed with fixed zip timestamps, so the same arrays give the same bytes."""
    with zipfile.ZipFile(path, 'w', compression=zipfile.ZIP_DEFLATED) as zf:
        for name, arr in arrays.items():
            info = zipfile.ZipInfo(f'{name}.npy', date_time=(1980, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            with zf.open(info, 'w', force_zip64=True) as stream:
                np.lib.format.write_array(stream, np.ascontiguousarray(arr), allow_pickle=False)


def write_csv(path, rows, fields):
    with open(path, 'w', newline='') as stream:
        w = csv.DictWriter(stream, fieldnames=fields, lineterminator='\n')
        w.writeheader()
        for r in rows:
            w.writerow({k: repr(v) if isinstance(v, float) else v for k, v in r.items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--raw-chunks', type=Path, default=RAW)
    parser.add_argument('--event', type=int, default=EVENT)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    args = parser.parse_args()
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    rows = scan(args.raw_chunks)
    if len(rows) != 1000:
        raise ValueError(f'expected the 1,000 diagnostic events, found {len(rows)}')
    write_csv(out / 'dijet-scan.csv', sorted(rows, key=lambda r: r['event_id']), SCAN_FIELDS)
    best = top5(args.raw_chunks, rows)
    write_csv(out / 'dijet-top5.csv', best, list(best[0]))
    ev = next(r for r in rows if r['event_id'] == args.event)
    arrays, stats = extract(args.raw_chunks, ev['chunk'], args.event)
    npz = f'event{args.event}.npz'
    write_npz(out / npz, arrays)
    chunk = args.raw_chunks / ev['chunk']
    sources = {
        str(p.relative_to(args.raw_chunks)): {'bytes': p.stat().st_size, 'sha256': sha256(p)}
        for p in sorted(args.raw_chunks.glob('chunk-*/particles/events.parquet'))
    }
    for p in (chunk / 'hits/events.parquet', chunk / 'event_mapping.json'):
        sources[str(p.relative_to(args.raw_chunks))] = {'bytes': p.stat().st_size, 'sha256': sha256(p)}
    meta = {
        'description': 'Front-page event display (fig/frontpage_event6709.jpg): ttbar PU200 event of the 1,000 '
        'diagnostic events (pu200-newcuts-paper1000-v1) with the hardest central dijet pair.',
        'event_id': args.event,
        'chunk': ev['chunk'],
        'rank_in_top5': [r['event_id'] for r in best].index(args.event) + 1,
        'jets': {k: ev[k] for k in ('pt1', 'eta1', 'phi1', 'pt2', 'eta2', 'phi2', 'dphi', 'n1', 'n2')},
        'extract': {'file': npz, **stats, 'particle_columns': PARTICLE_COLS, 'hit_columns': HIT_COLS},
        'render': RENDER,
        'source_root': str(args.raw_chunks),
        'sources': sources,
        'ported_from': '$SCRATCH/event-displays/twenty/scripts/{scan_dijets,dijet_top5,jets_render,'
        'raw3174,stack,light,03_charge_bal,03_charge_refine}.py',
    }
    (out / 'frontpage.json').write_text(json.dumps(meta, indent=1) + '\n')
    files = sorted(['dijet-scan.csv', 'dijet-top5.csv', npz, 'frontpage.json'])
    (out / 'SHA256SUMS').write_text(''.join(f'{sha256(out / f)}  {f}\n' for f in files))
    print('wrote', out, stats, flush=True)


if __name__ == '__main__':
    main()
