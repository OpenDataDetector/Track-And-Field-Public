import copy
import csv
import json
from pathlib import Path

import numpy as np
import polars as pl
from figscripts.figures import frontpage_event
from figscripts.utils import event_display as ed

RESULTS = Path(__file__).resolve().parents[1]/'results'


def test_scan_covers_the_diagnostic_events_and_ranks_6709_first():
    meta, h, p = ed.load()
    scan = list(csv.DictReader((RESULTS/'frontpage/dijet-scan.csv').read_text().splitlines()))
    groups = json.loads((RESULTS/'highpt/event-ids.json').read_text())
    paper = {e for k, v in groups.items() if k.startswith('paper/') for e in v}
    assert {int(r['event_id']) for r in scan} == paper and len(scan) == 1000
    top = list(csv.DictReader((RESULTS/'frontpage/dijet-top5.csv').read_text().splitlines()))
    assert [int(r['event_id']) for r in top] == [6709, 6969, 6474, 2204, 5930]
    central = [r for r in scan if abs(float(r['eta1'])) < 1 and abs(float(r['eta2'])) < 1]
    best = max(central, key=lambda r: min(float(r['pt1']), float(r['pt2'])))
    assert int(best['event_id']) == meta['event_id'] == 6709
    assert meta['jets']['eta1'] == float(best['eta1']) and meta['jets']['phi2'] == float(best['phi2'])
    assert (p['charge'] != 0).all() and h.height == meta['extract']['kept_hits'] == 234991
    assert p.height == meta['extract']['kept_particles'] == 47318
    assert h['particle_id'].is_in(p['particle_id'].implode()).all()


def test_inks_have_equal_lightness():
    r = ed.load()[0]['render']
    ap, an, t = ed.pair_absorb(ed.hexrgb(r['inks']['positive']), ed.hexrgb(r['inks']['negative']))
    assert abs(ed.oklab(np.exp(-ap))[0] - t) < 1e-6 and abs(ed.oklab(np.exp(-an))[0] - t) < 1e-6


def test_small_render_of_a_subset(tmp_path):
    meta, h, p = ed.load()
    meta = copy.deepcopy(meta)
    meta['render'].update(size_px=240, step_mm=2.0)
    keep = p.filter(pl.col('pt') > 1.0)['particle_id']
    pixels, record = frontpage_event.render(meta, h.filter(pl.col('particle_id').is_in(keep.implode())),
                                            p.filter(pl.col('particle_id').is_in(keep.implode())))
    assert pixels.shape == (240, 240, 3) and pixels.dtype == np.uint8
    assert pixels.min() < 128 and pixels.max() == 255
    assert record['particles'] > 0 and record['hard_scatter_within_dr']['0.1'] > 0
    from PIL import Image
    im = Image.fromarray(pixels)
    frontpage_event.paper_jpeg(im, {**meta['render']['paper'], 'size_px': 120}, tmp_path/'x.jpg')
    assert Image.open(tmp_path/'x.jpg').size == (120, 120)
