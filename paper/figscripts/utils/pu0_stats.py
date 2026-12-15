"""Statistics of the PU0 ablation and emulation readouts (PROTOCOL.md section 4.2).

Port of the run-root module `runs/ablation-appendix/results-wave2/scripts/analyze.py` (load_endpoint, rate, Boot,
holm, signflip_median_ci, paired, seedstats, cp_upper, sign_test). The statistical functions (`rate` to `sign_test`)
are copied unchanged. `load_endpoint` reads the per-event counts from the condensed tables in `results/pu0-ablation/`
instead of the evaluator outputs. `endpoint_counts` reads one evaluator output directory; `collect_pu0_ablation.py`
uses it to write the condensed tables.
"""

import json
from functools import cache
from pathlib import Path

import numpy as np
import polars as pl
from scipy import stats

RESULTS = Path(__file__).resolve().parents[2] / 'results/pu0-ablation'
B = 10_000
PT_BINS = [(1, 2), (2, 5), (5, 10), (10, 20), (20, None)]
ETA_BINS = [(i * 0.5, (i + 1) * 0.5) for i in range(6)]
VL_FAKE = ('target_fake', 'other_fake', 'no_truth')
# fine pT bins of the cluster-shape figure (np.digitize, left-closed); targets outside [1, 100) GeV are not counted
FINE_PT_EDGES = (1, 1.5, 2, 3, 5, 7, 10, 15, 20, 30, 50, 100)
# pT axis of the ACTS evaluator (trackeff_vs_LogPt): eleven logarithmic bins from 0.1 to 100 GeV
LOG_PT_EDGES = np.logspace(-1, 2, 12)
# standard pT bins of the paper: the selection cut at 1 GeV, then the evaluator edges 1.23, 2.31, 4.33, 8.11, 15.2,
# 28.5, 53.4 and 100 GeV (np.digitize, left-closed); targets outside [1, 100) GeV are not counted
STD_PT_EDGES = (1.0, *LOG_PT_EDGES[4:].tolist())
# high pT of the paper (Sec. 4): the top four evaluator bins, 8.11 <= pT < 100 GeV
HIGH_PT_RANGE = (float(LOG_PT_EDGES[7]), float(LOG_PT_EDGES[11]))


def target_metrics():
    """Names of the target-efficiency metrics: those of analyze.py's load_endpoint, in its order, then tight_highpt
    (tight efficiency in HIGH_PT_RANGE), which analyze.py does not have."""
    names = ['tight', 'dm', 'tight_gt10']
    names += [f'tight_pt_{lo}-{hi or "inf"}' for lo, hi in PT_BINS]
    names += [f'tight_eta_{lo:.1f}-{hi:.1f}' for lo, hi in ETA_BINS]
    names += ['tight_highpt']
    return names


TRACK_METRICS = ('fake_vl', 'fake_tight', 'dup_vl')
FINE_PT = [f'fine_pt_{i}' for i in range(len(FINE_PT_EDGES) - 1)]
STD_PT = [f'std_pt_{i}' for i in range(len(STD_PT_EDGES) - 1)]


# ---------------------------------------------------------------- evaluator outputs -> per-event counts
def endpoint_counts(d):
    """Per-event counts of one evaluator output directory (acts/ and fake/), as in analyze.py's load_endpoint.

    Returns dict(order=[event ids], num={metric: int array}, den={metric: int array}, tracks=int array,
    perfect=(accepted, total), dm_inclusive=(accepted, total)); arrays follow `order` (acts/events.parquet)."""
    d = Path(d)
    s = json.loads((d / 'acts/summary.json').read_text())
    cls = json.loads((d / 'fake/classes.json').read_text())
    ev = pl.read_parquet(d / 'acts/events.parquet')
    order = ev['event_id'].to_list()
    idx = {e: i for i, e in enumerate(order)}
    E = len(order)
    t = pl.read_parquet(d / 'acts/targets.parquet', columns=['event_id', 'pt', 'eta', 'tight', 'very_loose'])
    ei = np.array([idx[e] for e in t['event_id'].to_list()])
    tight = t['tight'].to_numpy().astype(float)
    vl = t['very_loose'].to_numpy().astype(float)
    pt = t['pt'].to_numpy()
    aeta = np.abs(t['eta'].to_numpy())

    def per_event(w):
        return np.bincount(ei, weights=w, minlength=E)

    ones = np.ones_like(tight)
    num, den = {}, {}
    num['tight'], den['tight'] = per_event(tight), per_event(ones)
    num['dm'], den['dm'] = per_event(vl), per_event(ones)
    sel = pt > 10
    num['tight_gt10'], den['tight_gt10'] = per_event(tight * sel), per_event(ones * sel)
    for lo, hi in PT_BINS:
        sel = (pt > lo) & ((pt <= hi) if hi else True)
        k = f'tight_pt_{lo}-{hi or "inf"}'
        num[k], den[k] = per_event(tight * sel), per_event(ones * sel)
    for lo, hi in ETA_BINS:
        sel = (aeta >= lo) & (aeta < hi)
        k = f'tight_eta_{lo:.1f}-{hi:.1f}'
        num[k], den[k] = per_event(tight * sel), per_event(ones * sel)
    b = np.digitize(pt, FINE_PT_EDGES) - 1
    for i, k in enumerate(FINE_PT):
        sel = b == i
        num[k], den[k] = per_event(tight * sel), per_event(ones * sel)
    sel = (pt >= HIGH_PT_RANGE[0]) & (pt < HIGH_PT_RANGE[1])
    num['tight_highpt'], den['tight_highpt'] = per_event(tight * sel), per_event(ones * sel)
    b = np.digitize(pt, STD_PT_EDGES) - 1
    for i, k in enumerate(STD_PT):
        sel = b == i
        num[k], den[k] = per_event(tight * sel), per_event(ones * sel)
    tracks = np.zeros(E)
    fvl, ft, dvl = np.zeros(E), np.zeros(E), np.zeros(E)
    for e, c in cls['per_event'].items():
        i = idx[int(e)]
        tracks[i] = c['tracks']
        fvl[i] = sum(c['very_loose'].get(k, 0) for k in VL_FAKE)
        ft[i] = sum(c['tight'].get(k, 0) for k in VL_FAKE)
        dvl[i] = c['very_loose'].get('target_duplicate', 0)
    num['fake_vl'], num['fake_tight'], num['dup_vl'] = fvl, ft, dvl
    c = s['inclusive_metrics']['input']['proto@tight']['trackeff_vs_eta']
    assert num['tight'].sum() == c['accepted'] and den['tight'].sum() == c['total'], d
    assert tracks.sum() == cls['tracks'] == s['prefit_classification']['input']['proto@tight']['tracks'], d
    assert np.isclose(fvl.sum(), sum(cls['totals']['very_loose'].get(k, 0) for k in VL_FAKE))
    pf = s['inclusive_metrics']['input']['proto@perfect']['trackeff_vs_eta']
    dmi = s['inclusive_metrics']['input']['proto']['trackeff_vs_eta']
    as_int = {k: v.astype(np.int64) for k, v in num.items()}
    for k, v in as_int.items():
        assert np.array_equal(v, num[k]), (d, k)
    return dict(
        order=order,
        num=as_int,
        den={k: v.astype(np.int64) for k, v in den.items()},
        tracks=tracks.astype(np.int64),
        perfect=(pf['accepted'], pf['total']),
        dm_inclusive=(dmi['accepted'], dmi['total']),
    )


# ---------------------------------------------------------------- condensed table -> analyze.py endpoints
@cache
def _tables(results=RESULTS):
    counts = pl.read_parquet(Path(results) / 'event_counts.parquet')
    targets = pl.read_parquet(Path(results) / 'event_targets.parquet')
    meta = json.loads((Path(results) / 'endpoints.json').read_text())
    return counts, targets, meta


@cache
def _split_tables(split, results=RESULTS):
    counts, targets, meta = _tables(results)
    c = counts.filter(pl.col('split') == split).sort(['endpoint', 'event_index'])
    t = targets.filter(pl.col('split') == split).sort('event_index')
    groups = {k[0]: g for k, g in c.group_by(['endpoint'], maintain_order=True)}
    return groups, t, meta['splits'][split]


def load_endpoint(name, split, results=RESULTS):
    """analyze.load_endpoint of one endpoint (evaluator output) from the condensed table: dict(order, metrics,
    perfect_pct, dm_check_pct), metrics[k] = (numerator per event, denominator per event) as float arrays."""
    groups, t, meta = _split_tables(split, results)
    g = groups[name]
    order = meta['event_order']
    assert g['event_index'].to_list() == list(range(len(order))), name
    m = {}
    for k in target_metrics():
        m[k] = (g[k].to_numpy().astype(float), t[k].to_numpy().astype(float))
    tracks = g['tracks'].to_numpy().astype(float)
    for k in TRACK_METRICS:
        m[k] = (g[k].to_numpy().astype(float), tracks)
    e = meta['endpoints'][name]
    pa, pt_ = e['perfect']
    da, dt = e['dm_inclusive']
    return dict(order=list(order), metrics=m, perfect_pct=100 * pa / pt_, dm_check_pct=100 * da / dt)


def fine_pt_counts(name, split, results=RESULTS):
    """(2, nbins, E) accepted and total technical targets per fine pT bin (FINE_PT_EDGES), events in id order."""
    groups, t, meta = _split_tables(split, results)
    g = groups[name]
    o = np.argsort(np.array(meta['event_order']))
    acc = np.stack([g[k].to_numpy().astype(float)[o] for k in FINE_PT])
    tot = np.stack([t[k].to_numpy().astype(float)[o] for k in FINE_PT])
    return np.stack([acc, tot])


def std_pt_counts(name, split, results=RESULTS):
    """(2, nbins) accepted and total technical targets per standard pT bin (STD_PT_EDGES), summed over the events."""
    groups, t, _ = _split_tables(split, results)
    g = groups[name]
    return np.array([[g[k].sum() for k in STD_PT], [t[k].sum() for k in STD_PT]], dtype=float)


def endpoint_names(split, results=RESULTS):
    return list(_split_tables(split, results)[2]['endpoints_in_split'])


# ---------------------------------------------------------------- statistics (protocol 4.2), unchanged from analyze.py
def rate(m):
    num, den = m
    return 100 * num.sum() / den.sum() if den.sum() else None


class Boot:
    def __init__(self, E, seed):
        rng = np.random.default_rng(seed)
        self.W = rng.multinomial(E, np.full(E, 1 / E), size=B).astype(np.float64)
        self.seed_rng = np.random.default_rng(seed + 1)

    def rates(self, m):
        num, den = m
        with np.errstate(invalid='ignore', divide='ignore'):
            return 100 * (self.W @ num) / (self.W @ den)


def holm(pvals, m):
    """pvals: dict id -> p (tested ones); untested/not-estimable hypotheses count as p = 1 up to family size m."""
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    adj, running = {}, 0.0
    for k, (h, p) in enumerate(items):
        running = max(running, min(1.0, (m - k) * p))
        adj[h] = running
    return adj


def signflip_median_ci(d, alpha=0.05):
    """Distribution-free interval for the median from inverting the exact sign test: [d_(k), d_(n-k+1)] with the
    largest k whose coverage 1 - 2 P(Bin(n, 0.5) < k) is at least 1 - alpha. Returns (interval, coverage)."""
    d = np.sort(np.asarray(d))
    n = len(d)
    best = None
    for k in range(1, n // 2 + 1):
        cov = 1 - 2 * stats.binom.cdf(k - 1, n, 0.5)
        if cov >= 1 - alpha:
            best = (k, cov)
    if best is None:
        return None
    k, cov = best
    return dict(interval=[float(d[k - 1]), float(d[n - k])], coverage=float(cov))


def paired(runs_a, runs_0, seeds, metric, boot, crossed=True):
    """runs_x: seed -> endpoint dict (or None for a failed run scored as zero tight). Returns protocol 4.2 stats."""
    ds, drates = [], []
    if not seeds:
        return dict(n=0, seeds=[])
    for s in seeds:
        ra, r0 = runs_a[s], runs_0[s]
        ma = ra['metrics'][metric] if ra else (np.zeros_like(r0['metrics'][metric][0]), r0['metrics'][metric][1])
        m0 = r0['metrics'][metric]
        if ra is None and r0 is None:
            raise ValueError
        ra_rate, r0_rate = rate(ma), rate(m0)
        if ra_rate is None or r0_rate is None:
            return dict(n=len(seeds), undefined=True)
        ds.append(ra_rate - r0_rate)
        drates.append(boot.rates(ma) - boot.rates(m0))
    n = len(ds)
    ds = np.array(ds)
    Dmat = np.vstack(drates)  # n x B
    D = float(ds.mean())
    vE = float(np.nanvar(Dmat.mean(axis=0), ddof=1))
    var_s = float(ds.var(ddof=1)) if n > 1 else float('nan')
    se = float(np.sqrt(var_s / n + vE))
    df = n - 1
    out = dict(
        n=n, seeds=list(seeds), d_s=[float(x) for x in ds], D=D, sd_pairs=float(np.sqrt(var_s)), v_E=vE, se=se, df=df
    )
    if df >= 1 and se > 0:
        t = D / se
        q95, q90 = stats.t.ppf(0.975, df), stats.t.ppf(0.95, df)
        out.update(
            t=float(t),
            p=float(2 * stats.t.sf(abs(t), df)),
            ci95=[D - q95 * se, D + q95 * se],
            ci90=[D - q90 * se, D + q90 * se],
        )
        out['tost_within_1pt'] = bool(out['ci90'][0] > -1 and out['ci90'][1] < 1)
    if crossed and n >= 2:
        si = boot.seed_rng.integers(0, n, size=(B, n))
        Db = np.nanmean(Dmat[si, np.arange(B)[:, None]], axis=1)
        out['crossed_ci95'] = [float(np.nanpercentile(Db, 2.5)), float(np.nanpercentile(Db, 97.5))]
        out['median_d'] = float(np.median(ds))
        out['median_signflip_ci95'] = signflip_median_ci(ds)
    return out


def seedstats(vals):
    v = [x for x in vals if x is not None]
    return dict(n=len(v), mean=float(np.mean(v)) if v else None, sd=float(np.std(v, ddof=1)) if len(v) > 1 else None)


def cp_upper(k, n):
    return 1.0 if k >= n else float(stats.beta.ppf(0.95, k + 1, n - k))


def sign_test(b, c):
    return 1.0 if b + c == 0 else float(stats.binom.sf(b - 1, b + c, 0.5))
