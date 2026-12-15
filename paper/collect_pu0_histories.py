"""In-loop efficiency histories of the final PU0 runs, into paper/results/pu0-histories/.

Every run of the PU0 building-block study (runs/ablation-appendix/runs of the pilot run root) logs an ACTS evaluation
of the model during training in its validation.jsonl: on 16 development events every 1,000 updates and on 128
development events every 5,000 updates (keys `val128/...`). This
script keeps the 128-event series of the technical tight pre-fit efficiency (`val128/acts/proto@tight/efficiency`
with its matched and target counts) for the final runs of the tables: the rows with table = 1 of
results/study-gpuh/pu0-runs.csv (seeds 10xx of the trained paper configurations and of the two defaults).

The in-loop evaluation uses the track writer of the training plan, not the readout chosen for the tables, and
development events, not the test events. figscripts/figures/pu0_histories.py draws the curves.

Trackers with the Refiner stage (TABLE_READOUT: AlphaHits-inspired and TrackFormers-inspired): saved checkpoints
every 4,000 updates re-read with the readout of the table. For these rows the in-loop readout (existence floor 0.1)
is not the readout of the table (the point frozen in the freeze file of the row), so their curves are not taken from
validation.jsonl: the 15 saved checkpoints of each run are read with alphahits/refiner_grid.py (CPU, fp32, as the
table value) on the same 128 development events and scored with the ACTS scoring of the table
(alphahits/score_ah.py); this script reads the scored summaries
<run>/eval/step-<update>-curvecpu/<point>/dev128/acts/summary.json into table_readout.csv. The runs, the readout
point and the last update of a row are those of its freeze file, so a new freeze needs no change here.

Writes histories.csv (one row per run and evaluated update), table_readout.csv (same columns, the re-read
checkpoints), SOURCES.json (run root, sha256 and size of every file read, runs without a 128-event series) and
SHA256SUMS. Reads small files only: a login node is enough.

    python paper/collect_pu0_histories.py [--run-root R] [--output DIR]
"""

import argparse
import csv
import hashlib
import json
import os
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUTPUT = HERE / 'results/pu0-histories'
RUNS = HERE / 'results/study-gpuh/pu0-runs.csv'
RUN_ROOT = Path(os.path.expandvars('$RUN_ROOT'))
STUDY = 'runs/ablation-appendix/runs'
KEY = 'val128/acts/proto@tight/efficiency'
EVENTS = 128
FIELDS = ['run', 'group', 'configuration', 'seed', 'update', 'tight_matched', 'targets', 'tight_eff_pct']
# Trackers with the Refiner (rows pu0_results.AHR_ROW and REF_ROW of the tables): saved checkpoints re-read with the
# readout of the table. Row key -> freeze file of the row (its `row`, `runs`, `point`, `readout` and `step` are used).
TABLE_READOUT = {
    'ahr_rlion60': 'runs/ablation-appendix/alphahits/FREEZE_RLION60.json',
    'ref_lion60': 'runs/ablation-appendix/refiner/FREEZE_LION60.json',
}
REREAD = {
    'every': 4000,
    'folder': 'curvecpu',
    'set': 'dev128',
    'device': 'cpu',
    'note': 'saved checkpoints every 4,000 updates re-read with the readout of the table',
}


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def final_runs(path=RUNS):
    """[(run, group, configuration)] of the final runs of the tables, in the order of pu0-runs.csv."""
    with open(path, newline='') as stream:
        return [(r['run'], r['group'], r['configuration']) for r in csv.DictReader(stream) if r['table'] == '1']


def series(path):
    """{update: (tight matched, targets)} of the 128-event evaluations; a repeated update keeps its last record
    (a run restarted from an earlier checkpoint evaluates the update again)."""
    points = {}
    for line in Path(path).read_text().splitlines():
        if not line.strip():
            continue
        record = json.loads(line)
        if KEY not in record:
            continue
        if record['events'] != EVENTS:
            raise ValueError(f"{path}: update {record['step']} has {record['events']} events")
        matched, targets = int(record[f'{KEY}_accepted']), int(record[f'{KEY}_total'])
        if abs(record[KEY] - matched / targets) > 1e-6:  # logged as float32
            raise ValueError(f"{path}: update {record['step']}: efficiency differs from its counts")
        points[int(record['step'])] = (matched, targets)
    return points


def collect(root, runs):
    rows, sources, missing = [], {}, []
    for run, group, configuration in runs:
        path = root / STUDY / run / 'validation.jsonl'
        seed = int(re.search(r'_s(\d+)$', run).group(1))
        points = series(path)
        sources[run] = {'sha256': sha256(path), 'bytes': path.stat().st_size, 'points': len(points)}
        if not points:
            missing.append(run)
        for update in sorted(points):
            matched, targets = points[update]
            rows.append(
                dict(
                    run=run,
                    group=group,
                    configuration=configuration,
                    seed=seed,
                    update=update,
                    tight_matched=matched,
                    targets=targets,
                    tight_eff_pct=f'{100 * matched / targets:.3f}',
                )
            )
    return rows, sources, missing


def table_readout_spec(root, row, table=None):
    """Runs, updates and frozen readout of one re-read row, from its freeze file."""
    freeze_path = (table or TABLE_READOUT)[row]
    freeze = json.loads((root / freeze_path).read_text())
    if freeze['row'] != row or freeze['step'] % REREAD['every']:
        raise ValueError(f"{freeze_path} is not the freeze of {row} with checkpoints every {REREAD['every']} updates")
    return {
        'row': row,
        'runs': tuple(freeze['runs'].values()),
        'point': freeze['point'],
        'readout': freeze['readout'],
        'updates': tuple(range(REREAD['every'], freeze['step'] + 1, REREAD['every'])),
        'freeze': freeze_path,
        'freeze_sha256': sha256(root / freeze_path),
        **REREAD,
    }


def collect_table_readout(root, runs, spec):
    """Rows and sources of the checkpoints of one row re-read with the readout of the table: the ACTS proto@tight
    counts of the scored summary of every (run, update), after checking the inference record (checkpoint, events,
    readout, device). Every run must be a final run of the tables."""
    labels = {run: (group, configuration) for run, group, configuration in runs}
    rows, sources = [], {}
    for run in spec['runs']:
        group, configuration = labels[run]
        seed = int(re.search(r'_s(\d+)$', run).group(1))
        for update in spec['updates']:
            folder = root / STUDY / run / 'eval' / f"step-{update:06d}-{spec['folder']}" / spec['point'] / spec['set']
            inference = json.loads((folder / 'inference.json').read_text())
            expected = {
                'plan': run,
                'events': EVENTS,
                'checkpoint_step': update,
                'readout': spec['readout'],
                'set': spec['set'],
                'gpu': spec['device'],
            }
            if {k: inference[k] for k in expected} != expected:
                raise ValueError(f'{folder}/inference.json is not the re-read of {run} at {update}')
            summary = folder / 'acts/summary.json'
            counts = json.loads(summary.read_text())['inclusive_metrics']['input']['proto@tight']['trackeff_vs_eta']
            matched, targets = int(counts['accepted']), int(counts['total'])
            rows.append(
                dict(
                    run=run,
                    group=group,
                    configuration=configuration,
                    seed=seed,
                    update=update,
                    tight_matched=matched,
                    targets=targets,
                    tight_eff_pct=f'{100 * matched / targets:.3f}',
                )
            )
            sources[f'{run}:{update}'] = {
                'summary_sha256': sha256(summary),
                'bytes': summary.stat().st_size,
                'checkpoint_sha256': inference['checkpoint_sha256'],
            }
    return rows, sources


def write_csv(path, rows):
    with open(path, 'w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS, lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--run-root', type=Path, default=RUN_ROOT)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    args = parser.parse_args()
    runs = final_runs()
    rows, sources, missing = collect(args.run_root, runs)
    reread, reread_rows = [], {}
    for row in TABLE_READOUT:
        spec = table_readout_spec(args.run_root, row)
        row_rows, row_sources = collect_table_readout(args.run_root, runs, spec)
        reread += row_rows
        reread_rows[row] = {
            'runs': list(spec['runs']),
            'updates': list(spec['updates']),
            'readout_point': spec['point'],
            'readout_keys': spec['readout'],
            'freeze': spec['freeze'],
            'freeze_sha256': spec['freeze_sha256'],
            'summaries': f"<run>/eval/step-<update>-{spec['folder']}/{spec['point']}/{spec['set']}/acts/summary.json",
            'acts_summary': row_sources,
        }
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / 'histories.csv', rows)
    write_csv(out / 'table_readout.csv', reread)
    record = {
        'run_root': str(args.run_root),
        'study': STUDY,
        'key': KEY,
        'events': EVENTS,
        'runs_list': 'results/study-gpuh/pu0-runs.csv (table = 1)',
        'runs_list_sha256': sha256(RUNS),
        'runs': len(runs),
        'runs_without_128_event_series': missing,
        'validation_jsonl': sources,
        'table_readout': {
            'readout': REREAD['note'],
            'file': 'table_readout.csv',
            'events': f"{EVENTS} development events ({REREAD['set']}), as the in-loop series",
            'inference': 'runs/ablation-appendix/alphahits/refiner_grid.py, CPU fp32 (as the table value)',
            'scoring': 'runs/ablation-appendix/alphahits/score_ah.py (ACTS proto@tight, technical targets)',
            'rows': reread_rows,
        },
    }
    (out / 'SOURCES.json').write_text(json.dumps(record, indent=1) + '\n')
    files = ('SOURCES.json', 'histories.csv', 'table_readout.csv')
    (out / 'SHA256SUMS').write_text(''.join(f'{sha256(out / f)}  {f}\n' for f in files))
    print(
        f'{len(rows)} points of {len(runs) - len(missing)} runs; no 128-event series: {missing}; '
        f"{len(reread)} points of {sum(len(r['runs']) for r in reread_rows.values())} runs re-read with the "
        f"readout of the table ({', '.join(reread_rows)})"
    )


if __name__ == '__main__':
    main()
