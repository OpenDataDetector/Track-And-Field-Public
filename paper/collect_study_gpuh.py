"""Total GPU-hours of the PU0 building-block study and of the PU200 trainings, into paper/results/study-gpuh/.

PU0 (sections/lego.tex, appendix "ablation"): every run of the study directory runs/ablation-appendix/runs of the
pilot run root, with the attribution of collect_emulation_gpuh.py (A100 GPU-hours charged in the GPU ledger
gpu_budget.json, split over the runs of each job by log wall time and GPU sharing; see that script). Each run is
classified by name: its group, the paper configuration of results/pu0-ablation/configurations.json (or none), and its
stage (final: seeds 10xx; screen: dev seeds 9xx, learning-rate and setting screens; smoke: smoke, timing and
calibration runs). The five charged jobs without a run log that collect_emulation_gpuh.py adds by hand are added here
too.

PU200 (sections/pu200.tex):
- the hit filters, from the ledger: the charged GPU-hours of every training job of the three filters;
- the appendix trackers (filter-swap and high-pT fine-tunes, hard-scatter overlay), from the logged update times of
  their metrics.jsonl, with the rule of results/training-cost (first record of a step, every 50th update, x 4 GPUs);
  the four trackers of Sec. 7 are in results/training-cost/logged-step-seconds.csv already.

Writes pu0-runs.csv, pu200-filter-jobs.csv, pu200-appendix-logged.csv, SOURCES.json and SHA256SUMS. Nothing is run
on a GPU. The walk of the run tree takes about 15 minutes on a login node.

    python paper/collect_study_gpuh.py [--run-root R] [--until 2026-12-13T12:00:00Z] [--output DIR]
"""

import argparse
import csv
import json
import re
from pathlib import Path

import collect_emulation_gpuh as ce

OUTPUT = Path(__file__).resolve().parent / 'results/study-gpuh'
CONFIGURATIONS = Path(__file__).resolve().parent / 'results/pu0-ablation/configurations.json'
UNTIL = '2026-12-14T00:50:00Z'
STUDY = 'ablation-appendix/runs/'
NOT_FINAL = re.compile(r'^(smoke\d?|time\d|mixtest|cal)_')
# (group, configuration id or None, pattern on the run name without its smoke prefix, pattern of the table runs)
EMULATIONS = [
    ('TrackFormers-inspired token', 'tok', r'^le[23]_tok_', r'_s1\d\d\d$'),
    ('TrackFormers-inspired with Refiner', 'tok', r'^ref_', r'^ref_c_lion08_60k_s1\d\d\d$'),
    # both training stages of the row: the trackers and the Refiner stage on them
    ('AlphaHits-inspired', 'tok', r'^(aht|ahr)_', r'^(aht_e_lion1_60k|ahr_d_lion05_60k)_s1\d\d\d$'),
    ('HEPTv2-inspired box', 'hv2', r'^le[13]_hv2_', r'_s1\d\d\d$'),
    ('HEPTv2-inspired LSH', 'hv2', r'^lsh_', r'_s1\d\d\d$'),
    ('EGT-inspired', 'egt', r'^le1_egt_', r'_s1\d\d\d$'),
    ('edge classification', 'edge', r'^le[23]_edge_', r'_s1\d\d\d$'),
    ('object condensation', 'oc', r'^le[23]_oc_', r'_s1\d\d\d$'),
    ('VanillaMF (published architecture)', 'va2411', r'^le1_va2411', r'_s1\d\d\d$'),
    ('dynamic-query MaskFormer (published architecture)', 'v62606', r'^(le1_v62606|le3_v6_)', r'_s1\d\d\d$'),
    ('faithful variants (not in the paper)', None, r'^(hf|ef|of)_', None),
]
ARM = re.compile(r'^(?:ab_)?(?P<arm>.+?)_(?P<backbone>eg|fg)_s\d+$')
DEFAULTS = {('default', 'eg'): 'default_graphmf', ('default_flex', 'fg'): 'default_ropemf'}
NOT_SHOWN = {
    'no_matched_focal',
    'final_only',
    'sinkhorn',
}  # figscripts.utils.pu0_results.NOT_SHOWN: in the study total only
# Charged jobs without run logs (collect_emulation_gpuh.MANUAL and SI_SPLIT), by group here.
MANUAL_GROUP = {
    'object condensation': 'object condensation',
    'TrackFormers-inspired token': 'TrackFormers-inspired token',
    'HEPTv2 LSH': 'HEPTv2-inspired LSH',
    'Refiner': 'TrackFormers-inspired with Refiner',
    'edge classification': 'edge classification',
}
UNRESOLVED = re.compile(r'(^|-)(le[123]|lsh|ref|apx|ab|aht|ahr|ah|hf|ef|of|norope|twohop|deconly|box|knnvol)[-_]')

FILTERS = [  # (filter, pattern of the ledger job names)
    ('VanillaMF filter', r'^pu200_published_filter_lr3x_s42(_decay_best)?-w\d+i?$'),
    ('GraphMF filter', r'^ngr-filter-edgegeo-e10k-w\d+$'),
    ('RopeMF filter', r'^ngr-filter-flexgeo-e10k-w\d+$'),
]
POST_LOCK, OVERLAY = 'runs/post-lock/runs', 'runs/hs-overlay-c/runs'
APPENDIX = [  # (set, model, run directory, first update excluded, last update)
    (
        'filter-swap',
        'VanillaMF, window 2048, window-2048 published filter',
        f'{POST_LOCK}/pl_va_pu200_w2048_ft_filter2048',
        63000,
        84000,
    ),
    (
        'filter-swap',
        'VanillaMF, window 2048, RopeMF filter',
        f'{POST_LOCK}/pl_va_pu200_w2048_ft_flexfilter',
        63000,
        84000,
    ),
    (
        'filter-swap',
        'VanillaMF, window 2048, GraphMF filter',
        f'{POST_LOCK}/pl_va_pu200_w2048_ft_edgefilter',
        63000,
        84000,
    ),
    ('filter-swap', 'VanillaMF, window 2048, no filter', f'{POST_LOCK}/pl_va_pu200_w2048_ft_nofilter', 63000, 84000),
    (
        'filter-swap',
        'VanillaMF, window 4096, published filter',
        f'{POST_LOCK}/pl_va_pu200_w4096_ft_published',
        63000,
        84000,
    ),
    (
        'filter-swap',
        'VanillaMF, window 4096, GraphMF filter',
        f'{POST_LOCK}/pl_va_pu200_w4096_ft_edgefilter_rw',
        63000,
        84000,
    ),
    ('filter-swap', 'RopeMF, no filter', f'{POST_LOCK}/pl_fg_pu200_ft_nofilter', 63000, 84000),
    ('filter-swap', 'RopeMF, GraphMF filter', f'{POST_LOCK}/pl_fg_pu200_ft_edgefilter', 63000, 84000),
    ('filter-swap', 'GraphMF, no filter', f'{POST_LOCK}/pl_eg_pu200_ft_nofilter', 63000, 84000),
    ('high-pT', 'RopeMF with cluster features', f'{POST_LOCK}/pl_fg_pu200_ft_clusterfeat', 63000, 84000),
    ('high-pT', 'GraphMF-kNN with cluster features', f'{POST_LOCK}/pl_eg_pu200_dynknn_cf_ft63k84k', 63000, 84000),
    ('high-pT', 'RopeMF on hard-scatter overlay events', f'{OVERLAY}/hsc_fg_pu200_bg2_s42', 0, 63000),
    ('high-pT', 'RopeMF on hard-scatter overlay events', f'{OVERLAY}/hsc_fg_pu200_ext84k', 63000, 84000),
]
GPUS_PER_TRAINING, LOG_EVERY = 4, 50


def paper_arms(path=CONFIGURATIONS):
    """{(arm, backbone suffix): configuration id} of the variations, the composite and the two defaults."""
    out = dict(DEFAULTS)
    for c in json.loads(Path(path).read_text())['configurations']:
        if c['kind'] in ('variation', 'composite') and c['id'] not in NOT_SHOWN:
            suffix = 'fg' if c['backbone'] == 'RopeMF' else 'eg'
            out[(c['condition'].removesuffix('_fg'), suffix)] = c['id']
    return out


def classify(name, arms):
    """(group, configuration id or '', stage, enters the tables) of a run of the study directory."""
    base = NOT_FINAL.sub('', name)
    smoke = base != name
    final = bool(re.search(r'_s1\d\d\d$', base)) and not smoke
    stage = 'smoke' if smoke else 'final' if final else 'screen'
    for group, config, pattern, table in EMULATIONS:
        if re.search(pattern, base):
            return group, config or '', stage, bool(config and final and re.search(table, base))
    m = ARM.match(base)
    if not m:
        return (f"variation {base.split('_')[0]} (not in the paper)", '', stage, False)
    arm, backbone = m.group('arm'), m.group('backbone')
    if arm.endswith('default_flex'):
        arm = 'default_flex'
    elif arm.endswith('default'):
        arm = 'default'
    config = arms.get((arm, backbone), '')
    label = 'default' if config in DEFAULTS.values() else 'variation'
    return (
        f"{label} {arm}_{backbone}" + ('' if config else ' (not in the paper)'),
        config,
        stage,
        bool(config and final),
    )


def pu0_rows(runs, arms):
    rows = []
    for run, v in sorted(runs.items()):
        if not run.startswith(STUDY):
            continue
        name = run[len(STUDY) :]
        group, config, stage, table = classify(name, arms)
        train, infer = v['train'] + v['train_marginal'], v['infer'] + v['infer_marginal']
        rows.append(
            dict(
                run=name,
                group=group,
                configuration=config,
                stage=stage,
                table=int(table),
                train=train,
                infer=infer,
                gpu_hours=train + infer,
                marginal=v['train_marginal'] + v['infer_marginal'],
                marginal_upper=v['marginal_upper'],
                jobs=int(v['jobs']),
            )
        )
    manual = [(MANUAL_GROUP[row], label, hours) for row, (label, hours) in ce.MANUAL.items()]
    manual += [(MANUAL_GROUP[row], ce.SI_SPLIT[0], ce.SI_SPLIT[1] / len(ce.SI_SPLIT[2])) for row in ce.SI_SPLIT[2]]
    configs = {group: config or '' for group, config, _, _ in EMULATIONS}
    for group, label, hours in manual:
        rows.append(
            dict(
                run=f'job without run log: {label}',
                group=group,
                configuration=configs[group],
                stage='screen',
                table=0,
                train=0.0,
                infer=hours,
                gpu_hours=hours,
                marginal=0.0,
                marginal_upper=0.0,
                jobs=1,
            )
        )
    return rows


def filter_jobs(ledger, until):
    rows = []
    for j in ledger:
        if ce.utc(j['reserved_at_utc']) > until or not (j.get('charged_gpu_hours') or 0) > 0:
            continue
        for label, pattern in FILTERS:
            if re.search(pattern, j['name']):
                rows.append(
                    dict(
                        filter=label,
                        job_id=j['job_id'],
                        name=j['name'],
                        allocated_gpus=j['allocated_gpu_count'],
                        allocation_seconds=j['allocation_seconds'],
                        charged_gpu_hours=j['charged_gpu_hours'],
                    )
                )
    return rows


def logged_hours(path, lo, hi):
    """GPU-hours of the updates (lo, hi] of a run: step_seconds x updates since the previous timing row x 4 GPUs."""
    seen = {}
    for line in Path(path).read_text().splitlines():
        if line.strip():
            row = json.loads(line)
            if 'step_seconds' in row and lo < int(row['step']) <= hi:
                seen.setdefault(int(row['step']), row['step_seconds'])  # first record of a restarted step
    total, previous = 0.0, lo
    for step in sorted(seen):
        if step - previous != LOG_EVERY:
            raise ValueError(f'{path}: timing rows {previous} and {step} are not {LOG_EVERY} updates apart')
        total += seen[step] * (step - previous)
        previous = step
    if previous != hi:
        raise ValueError(f'{path}: timing rows end at {previous}, expected {hi}')
    return total * GPUS_PER_TRAINING / 3600


def write_csv(path, rows):
    with open(path, 'w', newline='') as stream:
        w = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator='\n')
        w.writeheader()
        for r in rows:
            w.writerow({k: f'{v:.6f}' if isinstance(v, float) else v for k, v in r.items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--run-root', type=Path, default=ce.RUN_ROOT)
    parser.add_argument('--until', default=UNTIL, help='UTC cut-off for ledger jobs and logs (ISO 8601)')
    parser.add_argument('--output', type=Path, default=OUTPUT)
    parser.add_argument(
        '--index-cache',
        type=Path,
        help='directory with logs_index.json and lanes_index.json of an earlier walk (written there when missing)',
    )
    args = parser.parse_args()
    root, until = args.run_root, ce.utc(args.until)
    ledger = json.loads((root / 'gpu_budget.json').read_text())['jobs']
    cache = args.index_cache
    if cache and (cache / 'logs_index.json').exists():
        logs = [
            L
            for L in json.loads((cache / 'logs_index.json').read_text())
            if (L['start'] if L['start'] is not None else L['end']) <= until
        ]
        for L in logs:
            L['end'] = min(L['end'], until)
        lidx = json.loads((cache / 'lanes_index.json').read_text())
    else:
        logs = ce.scan_logs(root, float('inf'))
        lidx = ce.lanes_index(root)[0]
        if cache:
            cache.mkdir(parents=True, exist_ok=True)
            (cache / 'logs_index.json').write_text(json.dumps(logs))
            (cache / 'lanes_index.json').write_text(json.dumps(lidx))
        logs = [
            dict(L, end=min(L['end'], until))
            for L in logs
            if (L['start'] if L['start'] is not None else L['end']) <= until
        ]
    runs, unresolved = ce.attribute(root, ledger, logs, lidx, None, until)
    pu0 = pu0_rows(runs, paper_arms())
    filters = filter_jobs(ledger, until)
    appendix = [
        dict(
            set=s,
            model=model,
            run=Path(run).name,
            after_update=lo,
            to_update=hi,
            logged_gpu_hours=logged_hours(root / run / 'metrics.jsonl', lo, hi),
        )
        for s, model, run, lo, hi in APPENDIX
    ]
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / 'pu0-runs.csv', pu0)
    write_csv(out / 'pu200-filter-jobs.csv', filters)
    write_csv(out / 'pu200-appendix-logged.csv', appendix)
    by_hand = ('le2-grid-ocaux', 'le2-grid-si', 'le3-overfit', 'lsh-smoke', 'ref-grid')  # in pu0-runs.csv
    open_jobs = [u for u in unresolved if UNRESOLVED.search(u['name']) and not any(b in u['name'] for b in by_hand)]
    small = [u for u in open_jobs if u['gpu_hours'] < 0.05]
    sources = {
        'run_root': str(root),
        'until_utc': args.until,
        'ledger_jobs': len(ledger),
        'ledger_sha256': ce.sha256(root / 'gpu_budget.json'),
        'logs_scanned': len(logs),
        'unresolved_study_jobs': {
            'note': 'charged ledger jobs with a study name and no run log; not in pu0-runs.csv',
            'jobs': [
                dict(name=u['name'], slurm=u['slurm'], gpu_hours=round(u['gpu_hours'], 4))
                for u in open_jobs
                if u['gpu_hours'] >= 0.05
            ],
            'below_0.05_gpu_hours': {'jobs': len(small), 'gpu_hours': round(sum(u['gpu_hours'] for u in small), 4)},
            'gpu_hours': round(sum(u['gpu_hours'] for u in open_jobs), 4),
        },
    }
    (out / 'SOURCES.json').write_text(json.dumps(sources, indent=1) + '\n')
    files = ['SOURCES.json', 'pu0-runs.csv', 'pu200-appendix-logged.csv', 'pu200-filter-jobs.csv']
    (out / 'SHA256SUMS').write_text(''.join(f'{ce.sha256(out / f)}  {f}\n' for f in files))
    total = sum(r['gpu_hours'] for r in pu0)
    table = sum(r['gpu_hours'] for r in pu0 if r['table'])
    print(f'PU0 study: {total:.1f} GPU-h in {len(pu0)} runs, {table:.1f} in the final runs of the tables')
    print(f"PU200 filters: {sum(r['charged_gpu_hours'] for r in filters):.1f} GPU-h in {len(filters)} jobs")
    print(f"PU200 appendix trackers: {sum(r['logged_gpu_hours'] for r in appendix):.1f} GPU-h")
    print(f"unresolved study jobs: {sources['unresolved_study_jobs']['gpu_hours']:.2f} GPU-h")


if __name__ == '__main__':
    main()
