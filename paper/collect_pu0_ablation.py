"""Condense the evaluator outputs of the PU0 ablation and emulation readouts into results/pu0-ablation/.

Reads every endpoint (evaluator output directory) that the run-root analyses used: the `sources` of
runs/ablation-appendix/results-final/results.json (analyze_final.py, ablation arms and both defaults, test1000 and
eval1000 = dev1000) and of runs/ablation-appendix/litemu3/results_{test1000,eval1000}.json (analyze3.py, emulations).
Writes, per split and endpoint, the per-event counts that analyze.py's load_endpoint derives (pu0_stats.endpoint_counts),
plus fine pT bins for the cluster-shape figure:

  event_counts.parquet   split, endpoint, event_index, event_id, one column per numerator, tracks
  event_targets.parquet  split, event_index, event_id, one column per denominator (identical for every endpoint)
  endpoints.json         per split: event order, endpoint -> source directory, sha256 of the four evaluator files
                         read, perfect and inclusive-DM counts

Run (CPU, reads /pscratch and the run root):
  R/envs/eval/bin/python paper/collect_pu0_ablation.py [--check-analyze]
--check-analyze also loads every endpoint with the run-root analyze.py and asserts identical counts.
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


def endpoint_name(path):
    """Endpoint key: the run (or run@readout) directory name of the evaluator output."""
    p = Path(path)
    if p.parent.name.startswith('step-') and p.parent.parent.name == 'eval':
        return p.parent.parent.parent.name
    return p.parent.name


def sources():
    res = json.loads((A / 'results-final/results.json').read_text())
    out = {s: {} for s in SPLITS}
    for split in SPLITS:
        lists = [res['splits'][split]['sources']]
        lists.append(json.loads((A / f'litemu3/results_{split}.json').read_text())['sources'])
        for src in lists:
            for d in src.values():
                name = endpoint_name(d)
                assert out[split].get(name, d) == d, (split, name, d, out[split][name])
                out[split][name] = d
    return out


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--check-analyze', action='store_true')
    args = ap.parse_args()
    an = None
    if args.check_analyze:
        spec = importlib.util.spec_from_file_location('analyze_w2', A / 'results-wave2/scripts/analyze.py')
        an = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(an)
    src = sources()
    count_rows, target_rows = [], []
    meta = dict(note=__doc__.split('\n')[0], splits={})
    num_cols = st.target_metrics() + st.FINE_PT + list(st.TRACK_METRICS)
    den_cols = st.target_metrics() + st.FINE_PT
    for split in SPLITS:
        order, den0, eps = None, None, {}
        for name, d in sorted(src[split].items()):
            c = st.endpoint_counts(d)
            if order is None:
                order, den0 = c['order'], c['den']
            assert c['order'] == order, (split, name)
            for k in den_cols:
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
            row = {k: c['num'][k] for k in num_cols}
            row['tracks'] = c['tracks']
            count_rows.append(pl.DataFrame({'split': [split] * len(order), 'endpoint': [name] * len(order),
                                            'event_index': np.arange(len(order)), 'event_id': order,
                                            **{k: v.astype(np.int32) for k, v in row.items()}}))
            eps[name] = dict(source=str(d), files={f: sha(Path(d) / f) for f in FILES},
                             perfect=[int(x) for x in c['perfect']], dm_inclusive=[int(x) for x in c['dm_inclusive']])
            print(split, name, flush=True)
        target_rows.append(pl.DataFrame({'split': [split] * len(order), 'event_index': np.arange(len(order)),
                                         'event_id': order, **{k: den0[k].astype(np.int32) for k in den_cols}}))
        meta['splits'][split] = dict(event_order=order, endpoints_in_split=sorted(eps), endpoints=eps)
    OUT.mkdir(parents=True, exist_ok=True)
    pl.concat(count_rows).write_parquet(OUT / 'event_counts.parquet', compression='zstd', compression_level=19,
                                        statistics=False)
    pl.concat(target_rows).write_parquet(OUT / 'event_targets.parquet', compression='zstd', compression_level=19,
                                         statistics=False)
    (OUT / 'endpoints.json').write_text(json.dumps(meta, indent=1) + '\n')


if __name__ == '__main__':
    main()
