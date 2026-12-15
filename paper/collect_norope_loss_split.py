"""Add the high-pT selection to results/pu0-ablation/norope_loss_split.json.

Port of the run-root runs/ablation-appendix/norope/loss_split.py (split_counts and shares copied unchanged): where the
tight matches lost without RoPE go, on the 1,000 PU0 test events. The stored selections `inclusive` and `pt_gt10` are
recomputed and must equal the file; `highpt` (pu0_stats.HIGH_PT_RANGE, 8.11 <= pT < 100 GeV, the high pT of the paper)
is added. Reads the ACTS targets.parquet of every no-RoPE run and of its paired RopeMF default under $SCRATCH.

    python paper/collect_norope_loss_split.py
"""

import hashlib
import json
import os
import statistics
import sys
from pathlib import Path

import polars as pl

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))
from figscripts.utils.pu0_stats import HIGH_PT_RANGE, RESULTS  # noqa: E402

NR = Path(os.path.expandvars('$SCRATCH/ablation-norope/endpoints'))
DF = Path(os.path.expandvars('$SCRATCH/ablation-final/endpoints'))
COLS = ['event_id', 'particle_key', 'pt', 'tight', 'very_loose', 'purity', 'completeness']
THR = 0.9
SELECTIONS = {
    'inclusive': None,
    'pt_gt10': pl.col('pt_d') > 10.0,
    'highpt': (pl.col('pt_d') >= HIGH_PT_RANGE[0]) & (pl.col('pt_d') < HIGH_PT_RANGE[1]),
}


def load(path):
    return pl.read_parquet(path / 'test1000/acts/targets.parquet', columns=COLS)


def split_counts(j):
    lost = j.filter(pl.col('tight_d') & ~pl.col('tight_n'))
    p, c = pl.col('purity_n').fill_null(0.0), pl.col('completeness_n').fill_null(0.0)
    out = dict(
        targets=j.height,
        default_tight=int(j['tight_d'].sum()),
        norope_tight=int(j['tight_n'].sum()),
        lost=lost.height,
        gained=j.filter(~pl.col('tight_d') & pl.col('tight_n')).height,
        lost_vl_kept=int(lost['very_loose_n'].sum()),
        completeness_only=lost.filter((p >= THR) & (c < THR)).height,
        purity_only=lost.filter((p < THR) & (c >= THR)).height,
        both=lost.filter((p < THR) & (c < THR)).height,
        other=lost.filter((p >= THR) & (c >= THR)).height,
    )
    assert out['completeness_only'] + out['purity_only'] + out['both'] + out['other'] == out['lost']
    kept = lost.filter(pl.col('very_loose_n'))
    out.update(
        kept_completeness_only=kept.filter((p >= THR) & (c < THR)).height,
        kept_purity_only=kept.filter((p < THR) & (c >= THR)).height,
        kept_both=kept.filter((p < THR) & (c < THR)).height,
    )
    return out


def shares(c):
    n = c['lost']
    out = {k: 100 * c[k] / n for k in ('lost_vl_kept', 'completeness_only', 'purity_only', 'both', 'other')}
    out.update({k: 100 * c[k] / c['lost_vl_kept'] for k in ('kept_completeness_only', 'kept_purity_only', 'kept_both')})
    return out


def selection(seeds, cut):
    per_seed = {}
    for s in seeds:
        n, d = load(NR / f'ab_norope_fg_s{s}'), load(DF / f'ab_default_flex_fg_s{s}')
        j = d.join(n, on=['event_id', 'particle_key'], how='inner', suffix='_n').rename(
            {k: f'{k}_d' for k in ('pt', 'tight', 'very_loose', 'purity', 'completeness')}
        )
        assert n.height == d.height == j.height, s
        if cut is not None:
            j = j.filter(cut)
        c = split_counts(j)
        per_seed[str(s)] = dict(counts=c, shares_of_lost_pct=shares(c))
    first = next(iter(per_seed.values()))
    pooled = {k: sum(v['counts'][k] for v in per_seed.values()) for k in first['counts']}
    mean = {
        k: statistics.mean(v['shares_of_lost_pct'][k] for v in per_seed.values()) for k in first['shares_of_lost_pct']
    }
    rng = {
        k: [
            min(v['shares_of_lost_pct'][k] for v in per_seed.values()),
            max(v['shares_of_lost_pct'][k] for v in per_seed.values()),
        ]
        for k in mean
    }
    return dict(
        per_seed=per_seed,
        pooled_counts=pooled,
        pooled_shares_of_lost_pct=shares(pooled),
        seed_mean_shares_of_lost_pct=mean,
        seed_range_shares_of_lost_pct=rng,
    )


def main():
    path = RESULTS / 'norope_loss_split.json'
    result = json.loads(path.read_text())
    for name, cut in SELECTIONS.items():
        new = selection(result['seeds'], cut)
        if name in result['selections'] and name != 'highpt' and new != result['selections'][name]:
            raise ValueError(f'{name}: the stored selection is not reproduced')
        result['selections'][name] = new
    path.write_text(json.dumps(result, indent=1) + '\n')
    sums = RESULTS / 'SHA256SUMS'
    lines = [line for line in sums.read_text().splitlines() if line.split()[-1] != path.name]
    lines.append(f'{hashlib.sha256(path.read_bytes()).hexdigest()}  {path.name}')
    sums.write_text('\n'.join(lines) + '\n')


if __name__ == '__main__':
    main()
