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

Run (CPU, reads /pscratch and the run root):
  R/envs/eval/bin/python paper/collect_pu0_ablation.py [--check-analyze] [--add-added]
--check-analyze also loads every endpoint with the run-root analyze.py and asserts identical counts.
--add-added writes emulations/ADDED.json and only appends the endpoints of the added variations and emulation rows that are
not yet in the tables (the other rows are kept as
they are; their event order and denominators must equal the new endpoints').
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
NUM_COLS = st.target_metrics() + st.FINE_PT + list(st.TRACK_METRICS)
DEN_COLS = st.target_metrics() + st.FINE_PT


def endpoint_name(path):
    """Endpoint key: the run (or run@readout) directory name of the evaluator output."""
    p = Path(path)
    if p.parent.name.startswith('step-') and p.parent.parent.name == 'eval':
        return p.parent.parent.parent.name
    return p.parent.name


def write_added_emulations():
    """emulations/ADDED.json: the emulation rows added after the emulation freeze (HEPTv2-inspired with LSH attention,
    DEVIATIONS 26), copied from runs/ablation-appendix/lsh/FREEZE.json with the comparisons that involve them."""
    src = A / 'lsh/FREEZE.json'
    f = json.loads(src.read_text())
    rows = {k: f['rows'][k] for k in ('lsh', 'lsh_common')}
    rows['lsh']['label'] = 'HEPTv2-inspired, LSH attention'
    rows['lsh_common']['label'] = 'HEPTv2-inspired, LSH attention (common writer 0.3, 0.5)'
    out = dict(
        note=('Emulation rows added after the emulation freeze (DEVIATIONS 26): the HEPTv2-inspired model with LSH '
              'attention in place of the box attention, block 1024, five paired seeds 1001-1005. Rows, writers and '
              'comparisons are copied from runs/ablation-appendix/lsh/FREEZE.json; the endpoints are condensed into '
              'event_counts.parquet by collect_pu0_ablation.py --add-added. pu0_results computes these comparisons '
              'after every frozen comparison, so the frozen numbers are unchanged.'),
        source=str(src), source_sha256=sha(src), deviations_entry=f.get('deviations_entry'),
        deviations_sha256=f.get('deviations_sha256'),
        sources_from={s: str(A / f'lsh/results_{s}.json') for s in SPLITS},
        rows=rows, comparisons=[c for c in f['comparisons'] if c[0].startswith('lsh')])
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
    for split in SPLITS:
        src = json.loads(Path(emu['sources_from'][split]).read_text())['sources']
        for key, d in src.items():
            if key.split(':')[0] in emu['rows']:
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
    df = pl.DataFrame({'split': [split] * len(order), 'endpoint': [name] * len(order),
                       'event_index': np.arange(len(order)), 'event_id': order,
                       **{k: v.astype(np.int32) for k, v in row.items()}})
    entry = dict(source=str(d), files={f: sha(Path(d) / f) for f in FILES},
                 perfect=[int(x) for x in c['perfect']], dm_inclusive=[int(x) for x in c['dm_inclusive']])
    print(split, name, flush=True)
    return df, entry, order, den0


def write_counts(df):
    df.write_parquet(OUT / 'event_counts.parquet', compression='zstd', compression_level=19, statistics=False)


def add_added(an):
    counts = pl.read_parquet(OUT / 'event_counts.parquet')
    targets = pl.read_parquet(OUT / 'event_targets.parquet')
    meta = json.loads((OUT / 'endpoints.json').read_text())
    new = []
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
    if new:
        write_counts(pl.concat([counts, *new]))
        (OUT / 'endpoints.json').write_text(json.dumps(meta, indent=1) + '\n')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--check-analyze', action='store_true')
    ap.add_argument('--add-added', action='store_true')
    args = ap.parse_args()
    an = load_analyze() if args.check_analyze else None
    if args.add_added:
        write_added_emulations()
        add_added(an)
        return
    src = sources()
    count_rows, target_rows = [], []
    meta = dict(note=__doc__.split('\n')[0], splits={})
    for split in SPLITS:
        order, den0, eps = None, None, {}
        for name, d in sorted(src[split].items()):
            df, eps[name], order, den0 = condense(split, name, d, order, den0, an)
            count_rows.append(df)
        target_rows.append(pl.DataFrame({'split': [split] * len(order), 'event_index': np.arange(len(order)),
                                         'event_id': order, **{k: den0[k].astype(np.int32) for k in DEN_COLS}}))
        meta['splits'][split] = dict(event_order=order, endpoints_in_split=sorted(eps), endpoints=eps)
    OUT.mkdir(parents=True, exist_ok=True)
    write_counts(pl.concat(count_rows))
    pl.concat(target_rows).write_parquet(OUT / 'event_targets.parquet', compression='zstd', compression_level=19,
                                         statistics=False)
    (OUT / 'endpoints.json').write_text(json.dumps(meta, indent=1) + '\n')


if __name__ == '__main__':
    main()
