"""Sum the re-score counts of every calibration point (current evaluator) into results/calibration/<cohort>.csv.

python collect_all.py <repo checkout> [--check]
Every one of the 329 points of points.csv must have its five counts files (inclusive: chunk 0; high pT: chunks 0-3).
MaskFormer points come from the shared-scan pairs (calib84k_shared/infer/<tag>), GNN points from gnn_labels/<point>.
Writes the CSVs in place (same columns and point order as before) and prints old vs new for the chosen points.
"""
import os
import csv
import json
import sys
from pathlib import Path

OUT = Path(os.path.expandvars('$SCRATCH/scratch/sprint_1204/calib_rescore'))
NAMES = {'edgegeo': 'EG_ext84k', 'flexgeo': 'FG_ext84k', 'window2048_continued': 'A_va_w2048_published',
         'window512': 'VA_69k', 'edgegeo_dynknn': 'DK_ft84k', 'acorn': 'acorn'}
CHUNKS = {'inclusive': (0,), 'highpt': (0, 1, 2, 3)}
COLUMNS = ['proto_very_loose_matched', 'truth', 'proto_very_loose_fakes', 'proto_tracks', 'proto_tight_matched',
           'proto_tight_fakes', 'kf_very_loose_matched', 'kf_very_loose_fakes', 'kf_tracks', 'kf_tight_matched',
           'kf_tight_fakes']


def fmt(v):
    return f'{float(v):g}'


def counts(point, cohort):
    if point['model'] == 'acorn':
        key = f"o{point['id']}_m-"
    else:
        key = f"o{fmt(point['object_threshold'])}_m{fmt(point['mask_threshold'])}"
    total, events = {}, []
    for c in CHUNKS[cohort]:
        d = json.loads((OUT / 'counts' / NAMES[point['model']] / cohort / f'{key}_c{c}.json').read_text())
        events += d['events']
        for k, v in d.items():
            if '/' in k:
                a, b = total.get(k, [0, 0])
                total[k] = [a + v[0], b + v[1]]
    assert total['proto@tight/fake_rate'][1] == total['proto/fake_rate'][1]
    assert total['kf@tight/fake_rate'][1] == total['kf/fake_rate'][1]
    row = {'proto_very_loose_matched': total['proto/efficiency'][0], 'truth': total['proto/efficiency'][1],
           'proto_very_loose_fakes': total['proto/fake_rate'][0], 'proto_tracks': total['proto/fake_rate'][1],
           'proto_tight_matched': total['proto@tight/efficiency'][0],
           'proto_tight_fakes': total['proto@tight/fake_rate'][0],
           'kf_very_loose_matched': total['kf/efficiency'][0], 'kf_very_loose_fakes': total['kf/fake_rate'][0],
           'kf_tracks': total['kf/fake_rate'][1], 'kf_tight_matched': total['kf@tight/efficiency'][0],
           'kf_tight_fakes': total['kf@tight/fake_rate'][0]}
    return row, events


def main():
    repo = Path(sys.argv[1])
    data = repo / 'paper/results/calibration'
    points = {p['id']: p for p in csv.DictReader((data / 'points.csv').open())}
    chosen = __import__('yaml').safe_load((data / 'figures.yaml').read_text())['chosen']
    for cohort in ('inclusive', 'highpt'):
        meta = json.loads((data / f'{cohort}.json').read_text())
        old = list(csv.DictReader((data / f'{cohort}.csv').open()))
        rows = []
        for r in old:
            row, events = counts(points[r['point']], cohort)
            assert events == meta['events'], (r['point'], cohort)
            assert row['truth'] == int(r['truth']), (r['point'], cohort)
            rows.append({'point': r['point'], **row})
        assert len(rows) == len(points)
        for pid in chosen:
            o = next(r for r in old if r['point'] == pid)
            n = next(r for r in rows if r['point'] == pid)
            t = int(o['truth'])
            print(cohort, pid, 'tight eff %.3f -> %.3f' % (100 * int(o['proto_tight_matched']) / t,
                                                         100 * n['proto_tight_matched'] / t),
                  'loose eff %.3f -> %.3f' % (100 * int(o['proto_very_loose_matched']) / t,
                                              100 * n['proto_very_loose_matched'] / t),
                  'loose fake %.3f -> %.3f' % (100 * int(o['proto_very_loose_fakes']) / int(o['proto_tracks']),
                                               100 * n['proto_very_loose_fakes'] / n['proto_tracks']))
        if '--check' in sys.argv:
            continue
        with (data / f'{cohort}.csv').open('w') as f:
            w = csv.DictWriter(f, fieldnames=['point', *COLUMNS], lineterminator='\n')
            w.writeheader()
            w.writerows(rows)


if __name__ == '__main__':
    main()
