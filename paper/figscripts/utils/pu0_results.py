"""Readout statistics of the PU0 ablation and emulations, regenerated from results/pu0-ablation/.

ablation_results(): port of runs/ablation-appendix/results-final/scripts/analyze_final.py (DEVIATIONS 20), the final
  readout of every ablation arm on test1000 (the protocol's single test readout) and eval1000 (the 1,000 development events).
emulation_results(split): port of runs/ablation-appendix/litemu3/analyze3.py, the emulation rows of FREEZE.json.
The computation is copied from the run-root scripts. The inputs are the copies in results/pu0-ablation/: the census,
the hypothesis designs, the frozen rows, and the per-event tables read by pu0_stats.load_endpoint. The
returned dicts have the layout of the run-root results.json and results_<split>.json, without the file hashes.
Each split of ablation_results() also has `added`: the variations added after the test readout with the protocol's
seed count (configurations.json, e.g. no RoPE, DEVIATIONS 43 and its six-seed addendum), normal configurations of
their family paired against their default with the same estimator and pair minimum, outside the Holm families; they
are computed after every registered comparison, so the registered numbers are unchanged.

configurations(), configuration_ids(), configuration_counts(): the registry of PU0 configurations
(results/pu0-ablation/configurations.json), the single list behind the counts in the text and the arm lists of the
figures and tables.
"""

import json
from functools import cache

import numpy as np
import zstandard
from scipy import stats

from figscripts.utils import pu0_stats as an
from figscripts.utils.pu0_stats import RESULTS

ALIAS = {'lr_half': 'lr_quarter'}
SPLITS = ('test1000', 'eval1000')
FAILED = {('no_matched_focal', s) for s in (1004, 1005, 1007, 1008)}
MISSING = {('sinkhorn', 1007)}
FG_KEEP = {'default_flex', 'head_windows'}
EMU_METRICS = ('tight', 'dm', 'fake_vl', 'fake_tight', 'dup_vl', 'tight_gt10')
# Rows of emulations/ADDED.json with the Refiner stage (collect_pu0_ablation.REFINER_ROWS): the AlphaHits-inspired and
# the TrackFormers-inspired tracker with the Refiner, each a row of tab:litemu_final, a point of the summary figure and
# a curve of the histories figure. The single place where the figure scripts and tests name these rows.
AHR_ROW = 'ahr_rlion60'
REF_ROW = 'ref_lion60'


def read(name):
    return json.loads((RESULTS / name).read_text())


KINDS = ('variation', 'composite', 'emulation', 'published')
# Configurations with failed or collapsed seeds are not in the paper (a collapse is an
# implementation error, not a result). They stay in the registry and in the Holm families of the readout.
NOT_SHOWN = {'no_matched_focal', 'final_only', 'sinkhorn'}


def configurations():
    """The PU0 configurations of the paper, in registry order (configurations.json)."""
    return read('configurations.json')['configurations']


def configuration_ids(kind=None, block=None, registered=None):
    return [
        c['id']
        for c in configurations()
        if c['id'] not in NOT_SHOWN
        and (kind is None or c['kind'] == kind)
        and (block is None or c.get('block') == block)
        and (registered is None or c.get('registered', True) == registered)
    ]


def configuration_counts(registered_only=False):
    """{'total', 'variation', 'composite', 'emulation', 'published'}: number of PU0 configurations of each kind;
    registered_only drops the added variations (the count before DEVIATIONS 43)."""
    confs = [
        c for c in configurations() if c['id'] not in NOT_SHOWN and (not registered_only or c.get('registered', True))
    ]
    counts = {k: sum(c['kind'] == k for c in confs) for k in KINDS}
    counts['total'] = len(confs)
    assert counts['total'] == sum(counts[k] for k in KINDS)
    return counts


def arm_key(arm, bb):
    if bb == 'fg' and arm not in FG_KEEP:
        return arm + '_fg' if arm != 'knn' else 'knn_fg'
    return arm


def hypotheses():
    core = read('design/design_core.json')['hypotheses']
    w3 = read('design/design_w3.json')['hypotheses']
    hyps = [
        dict(
            id=h['id'], family=h['family'], conditions=h['conditions'], planned_pairs=h['planned_pairs'], scope='study'
        )
        for h in core
    ]
    hyps.append(
        dict(
            id='sinkhorn_ts',
            family='F4',
            conditions=['sinkhorn_ts', 'default'],
            planned_pairs=7,
            scope='study',
            note='added by DEVIATIONS 8, counted in addition to sinkhorn (DEVIATIONS 20)',
        )
    )
    hyps += [
        dict(
            id=h['id'], family=h['family'], conditions=h['conditions'], planned_pairs=h['planned_pairs'], scope='wave3'
        )
        for h in w3
    ]
    return hyps


def compute_ablation_results():
    census = read('census_final.json')
    runs_meta = {}
    for r in census:
        key = (arm_key(r['arm'], r['backbone']), r['seed'])
        if (r['arm'], r['seed']) in MISSING:
            continue
        runs_meta[key] = dict(
            name=r['run'],
            state=r['state'],
            step=r['step'],
            skipped=r['skipped'] or 0,
            applied=r['applied'],
            rollbacks=r['rollbacks'],
            failed=(r['arm'], r['seed']) in FAILED,
        )
        assert r['state'] == 'complete' or (r['arm'], r['seed']) in FAILED, r['run']
    for s in range(1001, 1009):
        d = runs_meta[('default', s)]
        runs_meta[('own_decoding', s)] = dict(d, name=f'ab_own_decoding_eg_s{s}')
    HYPS = hypotheses()
    results = dict(
        splits={}, note='final readout: test1000 = the protocol single test readout (DEVIATIONS 20); eval1000 = dev1000'
    )
    for split in SPLITS:
        runs, status, order, sources = {}, {}, None, {}
        for key, m in runs_meta.items():
            if m['failed']:
                runs[key] = None
                continue
            ep = an.load_endpoint(m['name'], split)
            if order is None:
                order = ep['order']
            assert ep['order'] == order, m['name']
            runs[key] = ep
            sources[m['name']] = m['name']
        ref = next(v for v in runs.values() if v)
        for v in runs.values():
            if v:
                assert np.array_equal(v['metrics']['tight'][1], ref['metrics']['tight'][1])
        metrics_list = list(ref['metrics'])
        for key, ep in runs.items():
            m = runs_meta[key]
            if ep is None:
                st = (
                    'failure: guard termination before budget'
                    if m['state'] == 'failed'
                    else 'failure: stopped before budget (DEVIATIONS 3)'
                )
                status[key] = dict(success=False, state=st, step=m['step'], tight=None)
            else:
                t = an.rate(ep['metrics']['tight'])
                st = 'collapsed' if t < 10 else ('degraded' if m['skipped'] / 60000 > 0.25 else 'completed')
                status[key] = dict(
                    success=t >= 10,
                    state=st,
                    step=60000,
                    tight=t,
                    skipped=m['skipped'],
                    applied=m['applied'],
                    rollbacks=m['rollbacks'],
                )
        boot = an.Boot(len(order), 20261116)
        arms = sorted({a for a, _ in runs})
        seeds_of = {a: sorted(s for x, s in runs if x == a) for a in arms}
        cond = {}

        def condition_row(a, seeds_of=seeds_of, status=status, runs=runs, metrics_list=metrics_list):
            ok = [s for s in seeds_of[a] if status[(a, s)]['success']]
            row = dict(
                seeds=seeds_of[a],
                successes=ok,
                failures=[s for s in seeds_of[a] if not status[(a, s)]['success']],
                per_seed={str(s): status[(a, s)] for s in seeds_of[a]},
            )
            for k in metrics_list:
                row[k] = an.seedstats([an.rate(runs[(a, s)]['metrics'][k]) for s in ok])
            row['perfect'] = an.seedstats([runs[(a, s)]['perfect_pct'] for s in ok])
            row['per_seed_rates'] = {
                str(s): {
                    k: an.rate(runs[(a, s)]['metrics'][k]) for k in ('tight', 'fake_tight', 'fake_vl', 'dm', 'dup_vl')
                }
                for s in seeds_of[a]
                if runs[(a, s)] is not None
            }
            return row

        for a in arms:
            cond[a] = condition_row(a)

        def compare(
            a,
            ref_arm,
            seeds,
            planned=None,
            runs=runs,
            status=status,
            metrics_list=metrics_list,
            boot=boot,
            minimum=None,
        ):
            ra = {s: runs[(a, s)] for s in seeds}
            r0 = {s: runs[(ref_arm, s)] for s in seeds}
            fa = [s for s in seeds if not status[(a, s)]['success']]
            f0 = [s for s in seeds if not status[(ref_arm, s)]['success']]
            b = len([s for s in fa if s not in f0])
            c = len([s for s in f0 if s not in fa])
            ok = [s for s in seeds if s not in fa and s not in f0]
            planned = planned or len(seeds)
            minimum = minimum or max(5, planned - 2)
            out = dict(
                arm=a,
                reference=ref_arm,
                seeds_present=seeds,
                planned_pairs=planned,
                min_pairs=minimum,
                n_prime=len(ok),
                estimable=len(ok) >= minimum,
                endpoint_F=dict(
                    arm_failures=len(fa),
                    ref_failures=len(f0),
                    n=len(seeds),
                    b=b,
                    c=c,
                    p_one_sided=an.sign_test(b, c),
                    flagged=an.sign_test(b, c) < 0.05,
                    arm_fail_upper95=an.cp_upper(len(fa), len(seeds)),
                ),
                endpoints={},
            )
            for k in metrics_list:
                out['endpoints'][k] = an.paired(ra, r0, ok, k, boot, crossed=(k == 'tight'))
            dp = [runs[(a, s)]['perfect_pct'] - runs[(ref_arm, s)]['perfect_pct'] for s in ok]
            if len(dp) > 1:
                se = np.std(dp, ddof=1) / np.sqrt(len(dp))
                q = stats.t.ppf(0.975, len(dp) - 1)
                out['endpoints']['perfect'] = dict(
                    n=len(dp),
                    D=float(np.mean(dp)),
                    se_seed_only=float(se),
                    ci95=[float(np.mean(dp) - q * se), float(np.mean(dp) + q * se)],
                )
            if fa:
                inc = {s: runs[(a, s)] for s in seeds}
                out['inclusive_tight_descriptive'] = an.paired(
                    inc, r0, [s for s in seeds if s not in f0], 'tight', boot, crossed=False
                )
            return out

        hyps = {}
        for h in HYPS:
            c1, c2 = (ALIAS.get(c, c) for c in h['conditions'])
            seeds = sorted(set(seeds_of[c1]) & set(seeds_of[c2]))
            hyps[h['id']] = compare(c1, c2, seeds, h['planned_pairs'])
            hyps[h['id']].update(family=h['family'], scope=h['scope'])
        extra = {
            'composite - default': compare('composite', 'default', seeds_of['composite']),
            'default_repeat - default': compare('default_repeat', 'default', seeds_of['default']),
        }
        vs_eg = {
            a: compare(a, 'default', sorted(set(seeds_of[a]) & set(seeds_of['default'])))
            for a in arms
            if a != 'default'
        }
        fam_sizes = {}
        for h in HYPS:
            fam_sizes[h['family']] = fam_sizes.get(h['family'], 0) + 1
        tested = {
            k: v['endpoints']['tight']['p']
            for k, v in hyps.items()
            if v['estimable'] and 'p' in v['endpoints']['tight']
        }
        for fam, m in fam_sizes.items():
            for k, p in an.holm({k: p for k, p in tested.items() if hyps[k]['family'] == fam}, m).items():
                hyps[k]['holm_family_p'] = p
        for scope in ('study', 'wave3'):
            ids = [h['id'] for h in HYPS if h['scope'] == scope]
            for k, p in an.holm({k: p for k, p in tested.items() if k in ids}, len(ids)).items():
                hyps[k]['holm_scope_p'] = p
        for v in hyps.values():
            t = v['endpoints']['tight']
            if not v['estimable']:
                v['decision'] = f"not estimable ({v['n_prime']} of min {v['min_pairs']} successful pairs)"
            elif v.get('holm_family_p', 1) < 0.05:
                v['decision'] = 'gain' if t['D'] > 0 else 'loss'
            else:
                v['decision'] = f"not resolved: 95% interval [{t['ci95'][0]:.2f}, {t['ci95'][1]:.2f}]"
        # added variations (configurations.json): after every registered comparison, so the shared bootstrap
        # streams of the registered numbers are unchanged; same estimator and pair minimum, no Holm family
        added = {}
        for a, spec in read('configurations.json')['added'].items():
            for r in spec['census']:
                assert r['state'] == 'complete' and r['step'] == 60000, r['run']
                ep = an.load_endpoint(r['run'], split)
                assert ep['order'] == order, r['run']
                assert np.array_equal(ep['metrics']['tight'][1], ref['metrics']['tight'][1])
                t = an.rate(ep['metrics']['tight'])
                runs[(a, r['seed'])] = ep
                status[(a, r['seed'])] = dict(
                    success=t >= 10,
                    state='collapsed' if t < 10 else ('degraded' if r['skipped'] / 60000 > 0.25 else 'completed'),
                    step=60000,
                    tight=t,
                    skipped=r['skipped'],
                    applied=r['applied'],
                    rollbacks=r['rollbacks'],
                )
                sources[r['run']] = r['run']
            seeds_of[a] = sorted(spec['seeds'])
            cond[a] = condition_row(a)
            v = compare(a, spec['reference'], seeds_of[a])
            v.update(
                family=next(c['family'] for c in configurations() if c['id'] == a),
                scope='added',
                deviations_entry=spec['deviations_entry'],
            )
            t = v['endpoints']['tight']
            v['decision'] = (
                f"no Holm family: 95% interval [{t['ci95'][0]:.2f}, {t['ci95'][1]:.2f}]"
                if v['estimable']
                else f"not estimable ({v['n_prime']} of {v['min_pairs']} pairs)"
            )
            added[a] = v
        results['splits'][split] = dict(
            events=len(order),
            conditions=cond,
            hypotheses=hyps,
            descriptive=extra,
            vs_eg_default=vs_eg,
            family_sizes=fam_sizes,
            sources=sources,
            added=added,
        )
    return results


def compute_emulation_results(split):
    # the run-root readouts: test1000 from FREEZE.json, eval1000 from rows_final.json (same rows and comparisons)
    spec_rows = read('emulations/FREEZE.json' if split == 'test1000' else 'emulations/rows_final.json')
    # rows added after the freeze (emulations/ADDED.json: HEPTv2-inspired with LSH attention, DEVIATIONS 26; then the
    # AlphaHits-inspired and TrackFormers-inspired trackers with the Refiner, DEVIATIONS 44 and 45): their comparisons come
    # after the frozen ones, in the order added, so every earlier number and its bootstrap draws are unchanged
    # Reproducibility of the added rows against the run-root lsh/results_<split>.json: the means, the paired
    # differences D and the published 95% intervals (ci95, Student t over seeds with the event variance) are identical.
    # The secondary crossed_ci95 (seed x event bootstrap) differs, because the bootstrap draws are consumed in
    # comparison order and the run-root script ran the LSH comparisons first. The paper quotes ci95 only.
    added = read('emulations/ADDED.json')
    rows = {**spec_rows['rows'], **added['rows']}
    comps = list(spec_rows['comparisons']) + list(added['comparisons'])
    loaded, sources = {}, {}
    for key, row in rows.items():
        loaded[key] = {}
        for s, run in row['runs'].items():
            name = row['endpoint'][split].format(run=run)
            loaded[key][int(s)] = an.load_endpoint(name, split)
            sources[f'{key}:{s}'] = name
    order = next(ep for r in loaded.values() for ep in r.values() if ep)['order']
    boot = an.Boot(len(order), 20261116)
    out = {'split': split, 'rows': {}, 'paired': {}, 'sources': sources}
    for key, row in rows.items():
        eps = loaded[key]
        for ep in eps.values():
            assert ep['order'] == order, key
        r = {k: an.seedstats([an.rate(ep['metrics'][k]) for ep in eps.values()]) for k in EMU_METRICS}
        r['per_seed'] = {str(s): {k: an.rate(ep['metrics'][k]) for k in EMU_METRICS} for s, ep in eps.items()}
        r['perfect'] = an.seedstats([ep['perfect_pct'] for ep in eps.values()])
        n_ok, n_fail = len(eps), len(row.get('failed', {}))
        r['seeds_ok'], r['seeds_failed'] = sorted(eps), sorted(int(s) for s in row.get('failed', {}))
        r['failure_fraction'] = f'{n_fail}/{n_ok + n_fail}'
        out['rows'][key] = r
    for a, b in comps:
        ra, rb = loaded[a], loaded[b]
        seeds = sorted(s for s in ra if s in rb)
        res = {k: an.paired(ra, rb, seeds, k, boot, crossed=(k == 'tight')) for k in ('tight', 'fake_vl', 'dm')}
        failed = [int(s) for s in rows[a].get('failed', {}) if int(s) in rb]
        if failed:
            inc = {**ra, **{s: None for s in failed}}
            res['tight_inclusive'] = an.paired(inc, rb, sorted(seeds + failed), 'tight', boot, crossed=False)
        out['paired'][f'{a} - {b}'] = res
    return out


READOUTS = RESULTS / 'readouts.json.zst'


@cache
def readouts():
    return json.loads(zstandard.ZstdDecompressor().decompress(READOUTS.read_bytes()))


def ablation_results():
    return readouts()['ablation']


def emulation_results(split):
    return readouts()['emulations'][split]


if __name__ == '__main__':
    result = dict(
        ablation=compute_ablation_results(), emulations={split: compute_emulation_results(split) for split in SPLITS}
    )
    data = json.dumps(result, separators=(',', ':'), default=np.generic.item).encode()
    READOUTS.write_bytes(zstandard.ZstdCompressor(level=12).compress(data))
