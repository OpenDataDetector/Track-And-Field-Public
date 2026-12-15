"""Condense the PU200 filter-swap scoring results into paper/results/filter-swap/.

Reads, from the pilot run root (NERSC), the study-scoring-1000 results (<tag>.json counts written by
scripts/metrics.py from the ACTS evaluation, <tag>_inference.json receipts), the evaluation caches named by the
receipts (kept hits per event), the cluster-feature group statistics (zerofeat_compare.py output) and the sampled
update times of the two EdgeGeo fine-tunes. Writes filter-swap.json, cluster-controls.json, update-times.csv and
SHA256SUMS. No inference or evaluation is run.

    python paper/collect_filter_swap.py [--run-root R] [--output paper/results/filter-swap]
"""

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path

DEFAULT_ROOT = Path(os.path.expandvars('$RUN_ROOT'))
KEYS = (
    'technical/tight/efficiency',
    'technical/vl/efficiency',
    'physics/tight/efficiency',
    'technical/tight/fake_rate',
    'technical/vl/fake_rate',
    'technical/tight/efficiency_pt_gt10',
)
# tag -> (registered checkpoint artifact or None, note). Shared-hit results unless the note says otherwise.
TAGS = {
    'A_va_w2048_published': 'checkpoint.maskformer.pl_va_pu200_w2048_ft_published',
    'E_va_w2048_filter2048': 'checkpoint.maskformer.pl_va_pu200_w2048_ft_filter2048',
    'C_va_w2048_flexfilter': 'checkpoint.maskformer.pl_va_pu200_w2048_ft_flexfilter',
    'B_va_w2048_edgefilter': 'checkpoint.maskformer.pl_va_pu200_w2048_ft_edgefilter',
    'VA_nofilter_84k': 'checkpoint.maskformer.pl_va_pu200_w2048_ft_nofilter',
    'VA_w4096_pub_84k': 'checkpoint.maskformer.pl_va_pu200_w4096_ft_published',
    'VA_w4096_edge_84k': 'checkpoint.maskformer.pl_va_pu200_w4096_ft_edgefilter_rw',
    'FG_ext84k': 'checkpoint.maskformer.pl_fg_pu200_ext84k',
    'FG_nofilter_84k': 'checkpoint.maskformer.pl_fg_pu200_ft_nofilter',
    'F_fg_edgefilter': 'checkpoint.maskformer.pl_fg_pu200_ft_edgefilter',
    'EG_ext84k': 'checkpoint.maskformer.pl_eg_pu200_ext84k',
    'EG_nofilter_84k': 'checkpoint.maskformer.pl_eg_pu200_ft_nofilter',
    # High-pT appendix (cluster-feature inputs): checkpoint.maskformer.pl_fg_pu200_ft_clusterfeat, which was registered
    # after this collection; its rows record only the checkpoint sha256.
    'FG_cf_84k': None,
    'FG_cf_84k_shuffle': None,
    'FG_cf_84k_zerofeat': None,
}
VARIANTS = {'FG_cf_84k_shuffle': 'shuffle', 'FG_cf_84k_zerofeat': 'adapter_off'}  # mode in <tag>_zerofeat.json
EXCLUSIVE = {'EG_ext84k_exclusive': 'EG_ext84k'}  # exclusive-assignment rescoring of the same predictions
TIMING_RUNS = {'filtered': 'pl_eg_pu200_ext84k', 'unfiltered': 'pl_eg_pu200_ft_nofilter'}
CLUSTER_PAIRS = ('FG_cf_84k - FG_ext84k', 'FG_cf_84k_shuffle - FG_ext84k')


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def predictions(results, tag, receipt, assignment):
    """Scored predictions of a result, from its stats receipt; must be the receipt's path for that assignment."""
    source = json.loads((results / f'{tag}_shared_stats.json').read_text())['source']
    expected = receipt['predictions'][assignment]
    if str(Path(source).parent) != expected:
        raise ValueError(f'{tag}: scored {source}, receipt names {expected} for {assignment} assignment')
    return expected


def variant(results, tag):
    receipt = json.loads((results / f'{tag}_zerofeat.json').read_text())
    if receipt['mode'] != VARIANTS[tag]:
        raise ValueError(f'{tag}: ablation mode {receipt["mode"]}')
    return f'{receipt["mode"]}: {receipt["ablation"]}'


def check_evaluation(merged, name, result_counts):
    """The result counts must equal the merged ACTS evaluation of that assignment (merged/<tag>_shared or _exclusive)."""
    from tracking_core import summary

    directory = merged / name
    data = summary.load(directory)
    for key, pair in result_counts.items():
        selection, point, metric = key.split('/')
        if metric == 'efficiency_pt_gt10':
            continue  # histogram sum; checked by metrics.py when the result was written
        level = 'proto@tight' if point == 'tight' else 'proto'
        rate = summary.rates(data, level, selection=selection)[metric]
        if [int(rate['accepted']), int(rate['total'])] != pair:
            raise ValueError(f'{name}: {key} differs from the merged evaluation')
    return sha256(directory / 'summary.json')


def counts(path):
    data = json.loads(Path(path).read_text())
    assert data['events'] == 1000, path
    return {key: [int(data[key]['accepted']), int(data[key]['total'])] for key in KEYS}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--run-root', type=Path, default=DEFAULT_ROOT)
    parser.add_argument('--output', type=Path, default=Path(__file__).resolve().parent / 'results/filter-swap')
    parser.add_argument(
        '--merged',
        type=Path,
        default=Path(os.path.expandvars('$SCRATCH/study-scoring-1000/merged')),
        help='merged ACTS evaluations <tag>_shared and <tag>_exclusive (summary.json)',
    )
    args = parser.parse_args()
    results = args.run_root / 'reports/study-scoring-1000/results'
    args.output.mkdir(parents=True, exist_ok=True)
    rows, cohort, caches = {}, None, {}
    for tag, artifact in TAGS.items():
        receipt = json.loads((results / f'{tag}_inference.json').read_text())
        ids = receipt['event_ids']
        cohort = cohort or ids
        assert ids == cohort, f'{tag}: event cohort differs'
        assert receipt['object_threshold'] == 0.2 and receipt['mask_threshold'] == 0.5, tag
        cache = receipt['cache']
        if cache not in caches:
            index = json.loads(Path(cache).read_text())
            events = index['splits']['validation']
            assert [e['event_id'] for e in events] == cohort, cache
            caches[cache] = {
                'kept': sum(e['hits'] for e in events) / len(events),
                'raw': sum(e['raw_hits'] for e in events) / len(events),
                'manifest_sha256': index['manifest_sha256'],
            }
        rows[tag] = {
            'run_name': Path(receipt['run_dir']).name,
            'checkpoint_artifact': artifact,
            'checkpoint_sha256': receipt['checkpoint_sha256'],
            'checkpoint_step': receipt['checkpoint_step'],
            'config_sha256': receipt['config_sha256'],
            'filter_dir': receipt['filter_dir'] and receipt['filter_dir'].split('/runs/', 1)[-1],
            'kept_hits_per_event': round(caches[cache]['kept'], 3),
            'raw_hits_per_event': round(caches[cache]['raw'], 3),
            'assignment': 'shared',
            'predictions': predictions(results, tag, receipt, 'shared'),
            **({'variant': variant(results, tag)} if tag in VARIANTS else {}),
            'source_sha256': sha256(results / f'{tag}.json'),
            'counts': counts(results / f'{tag}.json'),
        }
        rows[tag]['evaluation_summary_sha256'] = check_evaluation(args.merged, f'{tag}_shared', rows[tag]['counts'])
    for tag, base in EXCLUSIVE.items():
        receipt = json.loads((results / f'{base}_inference.json').read_text())
        rows[tag] = {
            **{
                k: rows[base][k]
                for k in (
                    'run_name',
                    'checkpoint_artifact',
                    'checkpoint_sha256',
                    'checkpoint_step',
                    'config_sha256',
                    'filter_dir',
                    'kept_hits_per_event',
                    'raw_hits_per_event',
                )
            },
            'assignment': 'exclusive',
            'predictions': predictions(results, tag, receipt, 'exclusive'),
            'source_sha256': sha256(results / f'{tag}.json'),
            'counts': counts(results / f'{tag}.json'),
        }
        rows[tag]['evaluation_summary_sha256'] = check_evaluation(args.merged, f'{base}_exclusive', rows[tag]['counts'])
    manifests = {c['manifest_sha256'] for c in caches.values()}
    assert len(manifests) == 1, manifests
    collection = {
        'schema_version': 1,
        'cohort': {
            'name': 'pu200-newcuts-paper1000-v1',
            'description': (
                'the 1,000 diagnostic PU200 events (NumEvaluationEventsFullPileup), not the 9,998-event '
                'detailed cohort of the pattern-recognition and track-fitting results'
            ),
            'events': len(cohort),
            'event_ids_sha256': hashlib.sha256(json.dumps(cohort).encode()).hexdigest(),
            'manifest_sha256': manifests.pop(),
        },
        'settings': {
            'inference': 'object probability >= 0.2 and mask probability >= 0.5, bf16 autocast',
            'assignment': {
                'shared': 'every query passing both thresholds is a track; hits may be shared',
                'exclusive': 'each hit assigned to at most one track (legacy writer)',
            },
            'evaluation': (
                'ACTS pre-fit (proto) level, scripts/metrics.py of study-scoring-1000: tight = proto@tight '
                '(0.9, double matching), vl = very loose proto (0.5, double), fake rate over all '
                'candidate-cut tracks with all-particle matching, efficiency_pt_gt10 = proto@tight '
                'trackeff_vs_pT bins with lower edge >= 10 GeV plus overflow'
            ),
            'kept_hits': 'mean over the cohort of the hits per event in the tracker input cache named by the receipt',
        },
        'source': 'R/reports/study-scoring-1000/results/<tag>.json and <tag>_inference.json (R = pilot run root)',
        'rows': rows,
    }
    (args.output / 'filter-swap.json').write_text(json.dumps(collection, indent=1) + '\n')

    controls = json.loads((args.run_root / 'reports/paper-sprint-2026-11-24/cluster_controls.json').read_text())
    labels = {
        tag: {
            'technical_tight_eff': {
                k: controls['labels'][tag]['technical_tight_eff'][k] for k in ('accepted', 'total', 'groups')
            }
        }
        for tag in ('FG_ext84k', 'FG_cf_84k', 'FG_cf_84k_shuffle')
    }
    diffs = {pair: {'technical_tight_eff': controls['diffs'][pair]['technical_tight_eff']} for pair in CLUSTER_PAIRS}
    (args.output / 'cluster-controls.json').write_text(
        json.dumps(
            {
                'source': 'R/reports/paper-sprint-2026-11-24/cluster_controls.json (zerofeat_compare.py of study-scoring-1000)',
                'groups': 'eight groups of 125 consecutive cohort events; ci95_groups and group_min/max from those groups',
                'labels': labels,
                'diffs': diffs,
            },
            indent=1,
        )
        + '\n'
    )

    with open(args.output / 'update-times.csv', 'w', newline='') as stream:
        writer = csv.writer(stream, lineterminator='\n')
        writer.writerow(['pipeline', 'run_name', 'step', 'step_seconds'])
        for pipeline, run in TIMING_RUNS.items():
            samples = {}
            for line in (args.run_root / 'runs/post-lock/runs' / run / 'metrics.jsonl').read_text().splitlines():
                row = json.loads(line)
                if row.get('step_seconds') is not None:
                    if row['step'] in samples:
                        raise ValueError(f'{run}: step {row["step"]} logged twice')
                    samples[row['step']] = row['step_seconds']
            for step, seconds in sorted(samples.items()):
                writer.writerow([pipeline, run, step, f'{seconds:.6f}'])

    names = ('cluster-controls.json', 'filter-swap.json', 'update-times.csv')
    (args.output / 'SHA256SUMS').write_text(''.join(f'{sha256(args.output / n)}  {n}\n' for n in names))
    print('wrote', args.output, len(rows), 'rows')


if __name__ == '__main__':
    main()
