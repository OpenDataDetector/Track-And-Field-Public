"""Condense the evaluator outputs of the PU0 ablation and emulation readouts into results/pu0-ablation/.

Reads every endpoint (evaluator output directory) that the run-root analyses used: the `sources` of
runs/ablation-appendix/results-final/results.json (analyze_final.py, ablation arms and both defaults, test1000 and
eval1000 = dev1000) and of runs/ablation-appendix/litemu3/results_{test1000,eval1000}.json (analyze3.py, emulations),
and the endpoints of the added variations listed in results/pu0-ablation/configurations.json (e.g. no RoPE,
DEVIATIONS 43). Writes, per split and endpoint, the per-event counts that analyze.py's load_endpoint derives
(pu0_stats.endpoint_counts), plus fine pT bins for the cluster-shape figure:

  event_counts.parquet   split, endpoint, event_index, event_id, one column per numerator, tracks
  event_targets.parquet  split, event_index, event_id, one column per denominator (identical for every endpoint)
  endpoints.json         per split: event order, endpoint -> source directory, sha256 of the four evaluator files
                         read, perfect and inclusive-DM counts

Run (CPU, reads the evaluator outputs under $SCRATCH and the run root):
  R/envs/eval/bin/python paper/collect_pu0_ablation.py [--check-analyze] [--add-added]
--check-analyze also loads every endpoint with the run-root analyze.py and asserts identical counts.
--add-added writes emulations/ADDED.json and only appends the endpoints of the added variations and emulation rows that are
not yet in the tables (the other rows are kept as
they are; their event order and denominators must equal the new endpoints'). With --prune it also removes the
endpoints that no row or configuration reads any more (a row of REFINER_ROWS replaced by a retrained one); without
it they are listed and kept.
--recondense rewrites both count tables from the endpoints already in endpoints.json, after a change of the count
columns: it checks the recorded sha256 of every evaluator file and that every existing column is unchanged.
"""

import argparse
import hashlib
import importlib.util
import json
import os
import sys
from pathlib import Path

import numpy as np
import polars as pl

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))
from figscripts.utils import pu0_stats as st  # noqa: E402

R = Path(os.path.expandvars('$RUN_ROOT'))
A = R / 'runs/ablation-appendix'
OUT = TOOLS / 'results/pu0-ablation'
SPLITS = ('test1000', 'eval1000')
FILES = ('acts/summary.json', 'acts/events.parquet', 'acts/targets.parquet', 'fake/classes.json')
NUM_COLS = st.target_metrics() + st.FINE_PT + st.STD_PT + list(st.TRACK_METRICS)
DEN_COLS = st.target_metrics() + st.FINE_PT + st.STD_PT


def endpoint_name(path):
    """Endpoint key: the run (or run@readout) directory name of the evaluator output."""
    p = Path(path)
    if p.parent.name.startswith('step-') and p.parent.parent.name == 'eval':
        return p.parent.parent.parent.name
    return p.parent.name


def _lsh_addition():
    """HEPTv2-inspired with LSH attention (DEVIATIONS 26), from runs/ablation-appendix/lsh/FREEZE.json."""
    src = A / 'lsh/FREEZE.json'
    f = json.loads(src.read_text())
    rows = {k: f['rows'][k] for k in ('lsh', 'lsh_common')}
    rows['lsh']['label'] = 'HEPTv2-inspired, LSH attention'
    rows['lsh_common']['label'] = 'HEPTv2-inspired, LSH attention (common writer 0.3, 0.5)'
    block = dict(
        rows=list(rows),
        source=str(src),
        source_sha256=sha(src),
        deviations_entry=f.get('deviations_entry'),
        deviations_sha256=f.get('deviations_sha256'),
        sources_from={s: str(A / f'lsh/results_{s}.json') for s in SPLITS},
    )
    return block, rows, [c for c in f['comparisons'] if c[0].startswith('lsh')]


# The two rows with the Refiner stage (decoder-free, seeds 1001-1003), in the order of their comparisons. Per row:
# the key of the row in the run-root rows file and in its results files, the paper label, the rows file, the freeze
# file of the readout point (or None: the checkpoint sha256 is in the rows file), the results files of the two
# splits, and the DEVIATIONS entry with its pre-registration hash file (or None).
# To replace a row by a retrained one, change its entry here, then run --add-added --prune.
REFINER_ROWS = [
    # AlphaHits-inspired tracker + Refiner trained with the shared recipe (Lion, 60,000 updates; DEVIATIONS 44,
    # alphahits/RLION60_NOTES.md), readout point frozen in FREEZE_RLION60.json
    dict(
        key='ahr_rlion60',
        label='AlphaHits-inspired, with Refiner',
        rows=A / 'alphahits/rows_rlion60.json',
        freeze=A / 'alphahits/FREEZE_RLION60.json',
        results='alphahits/results_rlion60_{split}.json',
        notes=A / 'alphahits/RLION60_NOTES.md',
        deviations_entry=44,
        prereg=A / 'alphahits/DEVIATIONS.entry44.sha256',
    ),
    # TrackFormers-inspired tracker + Refiner trained with the shared recipe (Lion, 60,000 updates; DEVIATIONS 45),
    # readout point frozen in refiner/FREEZE_LION60.json
    dict(
        key='ref_lion60',
        label='TrackFormers-inspired, with Refiner',
        rows=A / 'refiner/rows_lion60.json',
        freeze=A / 'refiner/FREEZE_LION60.json',
        results='alphahits/results_lion60_{split}.json',
        notes=A / 'alphahits/RLION60_NOTES.md',
        deviations_entry=45,
        prereg=A / 'refiner/DEVIATIONS.entry45.sha256',
    ),
]
REFINER_KEYS = tuple(r['key'] for r in REFINER_ROWS)


def _refiner_addition(row):
    """One row with the Refiner stage: (block of emulations/ADDED.json, {key: row}, comparisons). The runs, the
    endpoints and the update count come from the run-root rows file; the readout point and the checkpoint sha256 from
    the freeze file when the row has one, and the two must agree. The results files must hold the row's sources."""
    key = row['key']
    r = json.loads(row['rows'].read_text())['rows'][key]
    out = dict(
        label=row['label'],
        run_root_label=r['label'],
        kind='decoder_free',
        graph=False,
        runs=r['runs'],
        failed={},
        step=r['step'],
        endpoint=r['endpoint'],
        checkpoint_sha256=r.get('checkpoint_sha256'),
    )
    block = dict(rows=[key], source=str(row['rows']), source_sha256=sha(row['rows']))
    if row['freeze']:
        frz = json.loads(row['freeze'].read_text())
        assert frz['row'] == key and frz['runs'] == r['runs'] and frz['endpoint'] == r['endpoint'], key
        assert frz['step'] == r['step'] and frz['checkpoint_sha256'] == r['checkpoint_sha256'], key
        assert set(frz['endpoint']) == set(SPLITS), key
        for template in frz['endpoint'].values():  # the endpoints are read at the frozen point
            assert template.endswith(frz['point']), (key, template)
        out.update(checkpoint_sha256=frz['checkpoint_sha256'], readout=frz['readout'], lr_scale=frz['lr_scale'])
        block.update(freeze=str(row['freeze']), freeze_sha256=sha(row['freeze']))
    assert out['checkpoint_sha256'] and sorted(out['checkpoint_sha256']) == sorted(r['runs']), key
    if row['notes']:
        block.update(notes=str(row['notes']), notes_sha256=sha(row['notes']))
    block.update(
        deviations_entry=row['deviations_entry'],
        deviations_sha256=row['prereg'].read_text().split()[0] if row['prereg'] else None,
    )
    block['sources_from'] = {s: str(A / row['results'].format(split=s)) for s in SPLITS}
    for split, path in block['sources_from'].items():  # the results file read the endpoints of this row
        src = json.loads(Path(path).read_text())['sources']
        for seed, run in r['runs'].items():
            assert endpoint_name(src[f'{key}:{seed}']) == r['endpoint'][split].format(run=run), (key, split, seed)
    return block, {key: out}, [[key, 'eg_default']]


def write_added_emulations():
    """emulations/ADDED.json: the emulation rows added after the emulation freeze, with the comparisons that involve
    them, in the order they were added: HEPTv2-inspired with LSH attention (DEVIATIONS 26), then the AlphaHits-inspired
    and TrackFormers-inspired trackers with the Refiner (REFINER_ROWS)."""
    blocks, rows, comps = [], {}, []
    for b, r, c in [_lsh_addition()] + [_refiner_addition(row) for row in REFINER_ROWS]:
        blocks.append(b)
        rows.update(r)
        comps += c
    out = dict(
        note=(
            'Emulation rows added after the emulation freeze: the HEPTv2-inspired model with LSH attention in place '
            'of the box attention, block 1024, five paired seeds 1001-1005 (DEVIATIONS 26, runs/ablation-appendix/'
            'lsh/FREEZE.json); the AlphaHits-inspired tracker with the Refiner and the TrackFormers-inspired '
            'tracker with the Refiner, seeds 1001-1003 (rows ' + ', '.join(REFINER_KEYS) + '; the run-root rows, '
            'freeze and results files of each row are in its block of `additions`). The endpoints are condensed '
            'into event_counts.parquet by collect_pu0_ablation.py --add-added. pu0_results computes these '
            'comparisons after every frozen comparison and in the order listed, so every earlier number is '
            'unchanged.'
        ),
        additions=blocks,
        rows=rows,
        comparisons=comps,
    )
    (OUT / 'emulations/ADDED.json').write_text(json.dumps(out, indent=1) + '\n')


def added_sources():
    """{split: {endpoint: directory}} of the added variations of configurations.json and of the added emulation rows
    of emulations/ADDED.json."""
    spec = json.loads((OUT / 'configurations.json').read_text())['added']
    out = {s: {} for s in SPLITS}
    for arm in spec.values():
        for split in SPLITS:
            out[split].update(arm['endpoints'][split])
    emu = json.loads((OUT / 'emulations/ADDED.json').read_text())
    for block in emu['additions']:
        for split in SPLITS:
            src = json.loads(Path(block['sources_from'][split]).read_text())['sources']
            for key, d in src.items():
                if key.split(':')[0] in block['rows']:
                    out[split][endpoint_name(d)] = d
    return out


def sources():
    res = json.loads((A / 'results-final/results.json').read_text())
    extra = added_sources()
    out = {s: {} for s in SPLITS}
    for split in SPLITS:
        lists = [res['splits'][split]['sources']]
        lists.append(json.loads((A / f'litemu3/results_{split}.json').read_text())['sources'])
        lists.append(extra[split])
        for src in lists:
            for d in src.values():
                name = endpoint_name(d)
                assert out[split].get(name, d) == d, (split, name, d, out[split][name])
                out[split][name] = d
    return out


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def load_analyze():
    spec = importlib.util.spec_from_file_location('analyze_w2', A / 'results-wave2/scripts/analyze.py')
    an = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(an)
    return an


def condense(split, name, d, order, den0, an):
    """Counts of one endpoint: (count rows, endpoints.json entry, order, denominators). order/den0 None = first."""
    c = st.endpoint_counts(d)
    if order is None:
        order, den0 = c['order'], c['den']
    assert c['order'] == order, (split, name)
    for k in DEN_COLS:
        assert np.array_equal(c['den'][k], den0[k]), (split, name, k)
    if an is not None:
        ref = an.load_endpoint(Path(d))
        assert ref['order'] == order
        for k, (num, den) in ref['metrics'].items():
            mine = c['num'].get(k)
            assert mine is not None and np.array_equal(mine, num), (name, k)
            if k in st.TRACK_METRICS:
                assert np.array_equal(c['tracks'], den), (name, k)
            else:
                assert np.array_equal(den0[k], den), (name, k)
        assert ref['perfect_pct'] == 100 * c['perfect'][0] / c['perfect'][1]
    row = {k: c['num'][k] for k in NUM_COLS}
    row['tracks'] = c['tracks']
    df = pl.DataFrame(
        {
            'split': [split] * len(order),
            'endpoint': [name] * len(order),
            'event_index': np.arange(len(order)),
            'event_id': order,
            **{k: v.astype(np.int32) for k, v in row.items()},
        }
    )
    entry = dict(
        source=str(d),
        files={f: sha(Path(d) / f) for f in FILES},
        perfect=[int(x) for x in c['perfect']],
        dm_inclusive=[int(x) for x in c['dm_inclusive']],
    )
    print(split, name, flush=True)
    return df, entry, order, den0


def write_counts(df):
    df.write_parquet(OUT / 'event_counts.parquet', compression='zstd', compression_level=19, statistics=False)


def superseded(meta):
    """{split: [endpoints of endpoints.json that no row or configuration reads any more]}: the endpoints of a row
    that REFINER_ROWS has replaced by a retrained one."""
    src = sources()
    return {s: sorted(set(meta['splits'][s]['endpoints']) - set(src[s])) for s in SPLITS}


def add_added(an, prune=False):
    counts = pl.read_parquet(OUT / 'event_counts.parquet')
    targets = pl.read_parquet(OUT / 'event_targets.parquet')
    meta = json.loads((OUT / 'endpoints.json').read_text())
    new = []
    old = superseded(meta)
    for split, names in old.items():
        print(
            f"{split}: {len(names)} endpoints no longer read ({'removed' if prune else 'kept; --prune removes them'}):",
            names,
            flush=True,
        )
        if prune and names:
            for name in names:
                del meta['splits'][split]['endpoints'][name]
            before = counts.height
            counts = counts.filter(~((pl.col('split') == split) & pl.col('endpoint').is_in(names)))
            assert before - counts.height == len(names) * len(meta['splits'][split]['event_order']), split
    pruned = prune and any(old.values())
    for split, src in added_sources().items():
        m = meta['splits'][split]
        t = targets.filter(pl.col('split') == split).sort('event_index')
        order = m['event_order']
        assert t['event_id'].to_list() == order
        den0 = {k: t[k].to_numpy() for k in DEN_COLS}
        for name, d in sorted(src.items()):
            if name in m['endpoints']:
                assert m['endpoints'][name]['source'] == str(d), (split, name)
                continue
            df, entry, _, _ = condense(split, name, d, order, den0, an)
            new.append(df.select(counts.columns))
            m['endpoints'][name] = entry
        m['endpoints_in_split'] = sorted(m['endpoints'])
    if new or pruned:
        write_counts(pl.concat([counts, *new]))
        (OUT / 'endpoints.json').write_text(json.dumps(meta, indent=1) + '\n')


def recondense(an):
    """Rewrite both count tables from the endpoints of endpoints.json, after a change of the count columns
    (pu0_stats). The endpoint list, event order and sources stay; the four evaluator files of every endpoint must
    have the recorded sha256, and every column that the old tables had must come out unchanged."""
    old_counts = pl.read_parquet(OUT / 'event_counts.parquet')
    old_targets = pl.read_parquet(OUT / 'event_targets.parquet')
    meta = json.loads((OUT / 'endpoints.json').read_text())
    count_rows, target_rows = [], []
    for split in SPLITS:
        m = meta['splits'][split]
        order, den0 = None, None
        for name in m['endpoints_in_split']:
            df, entry, order, den0 = condense(split, name, m['endpoints'][name]['source'], order, den0, an)
            assert entry == m['endpoints'][name], (split, name)
            count_rows.append(df)
        assert order == m['event_order'], split
        target_rows.append(
            pl.DataFrame(
                {
                    'split': [split] * len(order),
                    'event_index': np.arange(len(order)),
                    'event_id': order,
                    **{k: den0[k].astype(np.int32) for k in DEN_COLS},
                }
            )
        )
    counts, targets = pl.concat(count_rows), pl.concat(target_rows)
    for new, old, keys in (
        (counts, old_counts, ['split', 'endpoint', 'event_index']),
        (targets, old_targets, ['split', 'event_index']),
    ):
        assert new.height == old.height
        shared = [c for c in old.columns if c in new.columns]
        assert set(old.columns) <= set(new.columns), set(old.columns) - set(new.columns)
        assert new.sort(keys).select(shared).equals(old.sort(keys).select(shared)), 'an existing column changed'
    write_counts(counts)
    targets.write_parquet(OUT / 'event_targets.parquet', compression='zstd', compression_level=19, statistics=False)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--check-analyze', action='store_true')
    ap.add_argument('--add-added', action='store_true')
    ap.add_argument('--recondense', action='store_true')
    ap.add_argument(
        '--prune',
        action='store_true',
        help='with --add-added: remove the endpoints that no row or configuration reads any more',
    )
    args = ap.parse_args()
    an = load_analyze() if args.check_analyze else None
    if args.recondense:
        recondense(an)
        return
    if args.add_added:
        write_added_emulations()
        add_added(an, args.prune)
        return
    src = sources()
    count_rows, target_rows = [], []
    meta = dict(note=__doc__.split('\n')[0], splits={})
    for split in SPLITS:
        order, den0, eps = None, None, {}
        for name, d in sorted(src[split].items()):
            df, eps[name], order, den0 = condense(split, name, d, order, den0, an)
            count_rows.append(df)
        target_rows.append(
            pl.DataFrame(
                {
                    'split': [split] * len(order),
                    'event_index': np.arange(len(order)),
                    'event_id': order,
                    **{k: den0[k].astype(np.int32) for k in DEN_COLS},
                }
            )
        )
        meta['splits'][split] = dict(event_order=order, endpoints_in_split=sorted(eps), endpoints=eps)
    OUT.mkdir(parents=True, exist_ok=True)
    write_counts(pl.concat(count_rows))
    pl.concat(target_rows).write_parquet(
        OUT / 'event_targets.parquet', compression='zstd', compression_level=19, statistics=False
    )
    (OUT / 'endpoints.json').write_text(json.dumps(meta, indent=1) + '\n')


if __name__ == '__main__':
    main()
