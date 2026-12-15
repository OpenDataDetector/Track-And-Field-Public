"""Total GPU-hours of the PU0 building-block study and of the PU200 trainings (macros/study_gpuh.tex).

Reads only committed files:
- results/study-gpuh (collect_study_gpuh.py): A100 GPU-hours attributed from the GPU ledger to every run of the PU0
  study directory, the ledger jobs of the three PU200 hit filters, and the logged update times of the PU200 appendix
  trackers;
- results/training-cost/logged-step-seconds.csv: logged update times of the four PU200 trackers of Sec. 7, summed
  along the update history of each 84,000-update checkpoint with text_macros.chain_hours (x 4 A100);
- results/emulation-gpuh/paper.json: the GPU-h column of tab:emulation_scope and the PU0 tuning before the study;
- models/manifest.json: the GPU-hours of the GNN checkpoint (one H100, W&B run time).

PU0 totals: the final runs of the tables (seeds 10xx of the paper configurations and of the two defaults), the paper
configurations with their screens and smoke runs, and every run of the study directory (with the configurations that
the paper does not show). PU200 totals: the four
trackers (logged update time) plus the three hit filters (ledger); the GNN and the appendix trackers are separate.
Fails if the emulation rows that results/emulation-gpuh also has differ from it by more than TOLERANCE.
"""

import argparse
import collections
import csv
import hashlib
import json
from pathlib import Path

from figscripts.figures import text_macros as tm

RESULTS = Path(__file__).resolve().parents[2] / 'results'
LOCK = Path(__file__).resolve().parents[3] / 'models/manifest.json'
FILES = ('SOURCES.json', 'pu0-runs.csv', 'pu200-appendix-logged.csv', 'pu200-filter-jobs.csv')
# PU200 trackers of Sec. 7: paper name -> update history (run, first update excluded, last update).
TRACKERS = {
    'GraphMF': tm.CHAINS['EdgeGeo'],
    'GraphMF-kNN': [('pl_eg_pu200_dynknn_s42', 0, 63000), ('pl_eg_pu200_dynknn_ft63k84k', 63000, 84000)],
    'RopeMF': tm.CHAINS['FlexGeo'],
    'VanillaMF': tm.CHAINS['MaskFormer'],
}
FILTER_STEMS = {'VanillaMF filter': 'VanillaMF', 'GraphMF filter': 'GraphMF', 'RopeMF filter': 'RopeMF'}
GNN_ARTIFACT = 'checkpoint.acorn.9n4w1opj.step2424000'
# Row of results/emulation-gpuh/paper.json -> groups of pu0-runs.csv with the same runs.
EMULATION_ROWS = {
    'TrackFormers-inspired': ('TrackFormers-inspired token',),
    'HEPTv2-inspired': ('HEPTv2-inspired box',),
    'EGT-inspired': ('EGT-inspired',),
    'Edge classification': ('edge classification',),
    'Object condensation': ('object condensation',),
    'Default MaskFormer': ('VanillaMF (published architecture)',),
    'Dynamic-query MaskFormer': ('dynamic-query MaskFormer (published architecture)',),
}
TOLERANCE = 0.5  # GPU-h per emulation row between the two accountings (different cut-off times)
# GPU-h cell of the TrackFormers- and AlphaHits-inspired row of tab:emulation_scope: macro -> groups of pu0-runs.csv
# (every run of the group: screens, learning-rate tests and final seeds, both training stages), to the nearest 10
SCOPE_CELLS = {
    'EmuScopeTrackFormersGPUHours': ('TrackFormers-inspired token', 'TrackFormers-inspired with Refiner'),
    'EmuScopeAlphaHitsGPUHours': ('AlphaHits-inspired',),
}
# GPU-h cells of the VanillaMF and dynamic-query MaskFormer rows: macro -> label of emulation_with_earlier_pu0_runs
# in emulation-gpuh/paper.json (the row in the study plus the earlier PU0 runs of the same model), to the nearest 10
SCOPE_CELLS_EARLIER = {
    'EmuScopeVanillaMFGPUHours': 'Default MaskFormer',
    'EmuScopeDynamicQueryGPUHours': 'Dynamic-query MaskFormer',
}


def verify(folder):
    expected = dict(reversed(line.split()) for line in (folder / 'SHA256SUMS').read_text().splitlines())
    if sorted(expected) != sorted(FILES):
        raise ValueError(f'{folder}/SHA256SUMS lists {sorted(expected)}')
    for name, digest in expected.items():
        if hashlib.sha256((folder / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f'{folder}/{name}: sha256 differs from SHA256SUMS')


def read_csv(path):
    with open(path, newline='') as stream:
        return list(csv.DictReader(stream))


def pu0(results=RESULTS):
    """Totals of the PU0 study, its groups, and the cross-check against results/emulation-gpuh."""
    runs = read_csv(results / 'study-gpuh/pu0-runs.csv')
    hours = collections.defaultdict(float)
    count = collections.Counter()
    groups = collections.defaultdict(float)
    for r in runs:
        value = float(r['gpu_hours'])
        scopes = ['study'] + (['paper'] if r['configuration'] else []) + (['table'] if r['table'] == '1' else [])
        for scope in scopes:
            hours[scope] += value
            count[scope] += not r['run'].startswith('job without run log')
        hours['marginal_upper'] += float(r['marginal_upper']) - float(r['marginal'])
        groups[r['group']] += value
    stored = json.loads((results / 'emulation-gpuh/paper.json').read_text())
    emulations = {}
    for label, names in EMULATION_ROWS.items():
        value, reference = sum(groups[n] for n in names), stored['emulation_gpu_hours'][label]['value']
        if abs(value - reference) > TOLERANCE:
            raise ValueError(f'{label}: {value:.2f} GPU-h here, {reference:.2f} in results/emulation-gpuh')
        emulations[label] = (value, reference)
    tuning = sum(
        v['value']
        for key in ('maskformer_outside_study', 'default_pu0_tuning_before_study')
        for v in stored[key].values()
    )
    configurations = {r['configuration'] for r in runs if r['table'] == '1'}
    return {
        'hours': dict(hours),
        'runs': dict(count),
        'groups': dict(groups),
        'emulations': emulations,
        'tuning_outside': tuning,
        'table_configurations': len(configurations),
        'with_earlier': {k: v['value'] for k, v in stored['emulation_with_earlier_pu0_runs'].items()},
    }


def pu200(results=RESULTS, lock=LOCK):
    rows = tm.read_csv(results / 'training-cost/logged-step-seconds.csv')
    trackers = {name: tm.chain_hours(rows, chain) for name, chain in TRACKERS.items()}
    filters = collections.defaultdict(float)
    for job in read_csv(results / 'study-gpuh/pu200-filter-jobs.csv'):
        charged = float(job['charged_gpu_hours'])
        if abs(charged - int(job['allocated_gpus']) * float(job['allocation_seconds']) / 3600) > 1e-3:
            raise ValueError(f"{job['name']}: charge differs from GPUs x allocation time")
        filters[job['filter']] += charged
    if sorted(filters) != sorted(FILTER_STEMS):
        raise ValueError(f'Hit filters in pu200-filter-jobs.csv: {sorted(filters)}')
    appendix = collections.defaultdict(float)
    for r in read_csv(results / 'study-gpuh/pu200-appendix-logged.csv'):
        appendix[r['set']] += float(r['logged_gpu_hours'])
    gnn = json.loads(Path(lock).read_text())['artifacts'][GNN_ARTIFACT]['training']['compute']
    return {
        'trackers': trackers,
        'filters': dict(filters),
        'appendix': dict(appendix),
        'total': sum(trackers.values()) + sum(filters.values()),
        'gnn': gnn['gpu_hours'],
        'gnn_gpu': gnn['gpu_model'],
    }


def numbers(results=RESULTS, lock=LOCK):
    verify(results / 'study-gpuh')
    return {'pu0': pu0(results), 'pu200': pu200(results, lock)}


def entries(n):
    """[(comment, macro name, value)]."""
    p, q = n['pu0'], n['pu200']
    h, c = p['hours'], p['runs']
    out = [
        (
            f"pu0-runs.csv: A100 GPU-hours of every run of the PU0 study directory ({c['study']} runs)",
            'PuZeroStudyGPUHours',
            tm.fixed(h['study']),
        ),
        ('pu0-runs.csv: the same, two significant figures', 'PuZeroStudyGPUHoursAbout', tm.about(h['study'])),
        (
            f"pu0-runs.csv: runs of the paper configurations and the two defaults, with screens and smoke runs ({c['paper']} runs)",
            'PuZeroStudyPaperGPUHours',
            tm.fixed(h['paper']),
        ),
        ('pu0-runs.csv: the same, two significant figures', 'PuZeroStudyPaperGPUHoursAbout', tm.about(h['paper'])),
        (
            f"pu0-runs.csv: final runs of the tables, seeds 10xx ({c['table']} runs)",
            'PuZeroStudyFinalGPUHours',
            tm.fixed(h['table']),
        ),
        ('pu0-runs.csv: the same, two significant figures', 'PuZeroStudyFinalGPUHoursAbout', tm.about(h['table'])),
        ('pu0-runs.csv: number of final runs of the tables', 'PuZeroStudyFinalRuns', str(c['table'])),
        (
            'emulation-gpuh/paper.json: PU0 tuning of the defaults before the study and the two MaskFormers outside it',
            'PuZeroTuningOutsideStudyGPUHoursAbout',
            tm.about(p['tuning_outside']),
        ),
        (
            'the study directory plus that tuning, two significant figures',
            'PuZeroStudyWithTuningGPUHoursAbout',
            tm.about(h['study'] + p['tuning_outside']),
        ),
    ]
    for name, groups in SCOPE_CELLS.items():
        hours = sum(p['groups'][g] for g in groups)
        out.append(
            (
                f"pu0-runs.csv: groups {', '.join(groups)} ({hours:.1f} GPU-h), to the nearest 10 "
                '(GPU-h cell of tab:emulation_scope)',
                name,
                tm.fixed(hours / 10) + '0',
            )
        )
    for name, label in SCOPE_CELLS_EARLIER.items():
        hours = p['with_earlier'][label]
        out.append(
            (
                f'emulation-gpuh/paper.json: {label} in the study plus the earlier PU0 runs of the same model '
                f'({hours:.1f} GPU-h), to the nearest 10 (GPU-h cell of tab:emulation_scope)',
                name,
                tm.fixed(hours / 10) + '0',
            )
        )
    for name, hours in q['trackers'].items():
        if name == 'GraphMF-kNN':  # the other three are in text_numbers.tex
            out.append(
                (
                    'logged-step-seconds.csv: summed logged update time x 4 A100, GraphMF-kNN to update 84,000',
                    'DynKnnLoggedGPUHours',
                    tm.fixed(hours, 1),
                )
            )
            out.append(
                (
                    'logged-step-seconds.csv: the same, two significant figures',
                    'DynKnnLoggedGPUHoursAbout',
                    tm.about(hours),
                )
            )
    for label, stem in FILTER_STEMS.items():
        out.append(
            (
                f'pu200-filter-jobs.csv: ledger GPU-hours of the training jobs of the {label}',
                f'{stem}FilterTrainGPUHours',
                tm.fixed(q['filters'][label], 1),
            )
        )
    filters, trackers = sum(q['filters'].values()), sum(q['trackers'].values())
    out += [
        ('pu200-filter-jobs.csv: the three hit filters', 'HitFilterTrainGPUHours', tm.fixed(filters)),
        (
            'logged-step-seconds.csv: the four PU200 trackers of Sec. 7 (' + ', '.join(q['trackers']) + ')',
            'PuTwoHundredTrackerGPUHours',
            tm.fixed(trackers),
        ),
        (
            'the four trackers and the three hit filters, A100 GPU-hours',
            'PuTwoHundredTrainGPUHours',
            tm.fixed(q['total']),
        ),
        ('the same, two significant figures', 'PuTwoHundredTrainGPUHoursAbout', tm.about(q['total'])),
        (
            f"models/manifest.json: {GNN_ARTIFACT}, one {q['gnn_gpu']}, two significant figures",
            'AcornTrainGPUHoursAbout',
            tm.about(q['gnn']),
        ),
        (
            'pu200-appendix-logged.csv: filter-swap trackers (updates 63,000 to 84,000), logged update time x 4 A100',
            'PuTwoHundredFilterSwapGPUHoursAbout',
            tm.about(q['appendix']['filter-swap']),
        ),
        (
            'pu200-appendix-logged.csv: high-pT appendix trackers, logged update time x 4 A100',
            'PuTwoHundredHighPtGPUHoursAbout',
            tm.about(q['appendix']['high-pT']),
        ),
    ]
    return out


def macros(n):
    lines = [
        '% Generated by paper/plot.py study_gpuh_macros from results/study-gpuh, results/training-cost',
        '% and results/emulation-gpuh; do not edit.',
    ]
    for comment, name, value in entries(n):
        lines.append(f'% {comment}')
        lines.append(rf'\newcommand{{\{name}}}{{{value}}}')
    return '\n'.join(lines) + '\n'


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--results', type=Path, default=RESULTS)
    parser.add_argument('--lock', type=Path, default=LOCK)
    parser.add_argument('--out', type=Path, required=True, help='output directory; writes macros/study_gpuh.tex')
    args = parser.parse_args()
    n = numbers(args.results, args.lock)
    (args.out / 'macros').mkdir(parents=True, exist_ok=True)
    (args.out / 'macros/study_gpuh.tex').write_text(macros(n))
    for group, hours in sorted(n['pu0']['groups'].items(), key=lambda item: -item[1]):
        print(f'{group:58s} {hours:8.1f}')
    for label, (value, reference) in n['pu0']['emulations'].items():
        print(f'cross-check {label:26s} {value:7.2f} here, {reference:7.2f} in results/emulation-gpuh')
    for _, name, value in entries(n):
        print(f'{name:40s} {value}')


if __name__ == '__main__':
    main()
