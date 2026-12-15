"""Write the CKF reference counts of one calibration cohort into paper/results/calibration/<cohort>.json.

Reads, on NERSC, the ACTS evaluations (mltr-evaluate, summary.json) of the published CKF tracks of the ColliderML
release as the ACTS 'reference' sample, on the events of the cohort. Several evaluation directories (consecutive
event ranges) are summed. Keeps the technical pre-fit and fitted counts at very loose and tight matching in the
format of the scan rows (accepted, total), and records the evaluation directories, events and settings under
`reference_provenance`. Refuses evaluations whose events, in order, differ from the cohort's `events`, or whose
settings differ between directories. No evaluation is run. Update SHA256SUMS afterwards.

    python paper/collect_calibration_reference.py inclusive EVAL_DIR [EVAL_DIR ...] --note TEXT
"""

import argparse
import json
import re
from pathlib import Path

from tracking_core import summary

DATA = Path(__file__).resolve().parent / 'results/calibration'
LEVELS = ('proto', 'proto@tight', 'kf', 'kf@tight')
EVENTS = re.compile(r'"events": \[[^\]]*\]')
SETTINGS = ('pt_min_gev', 'eta_max', 'min_measurements', 'working_points', 'provenance')


def collect(directories):
    counts, events, settings = {}, [], None
    for directory in directories:
        s = summary.load(directory)
        events += [int(e) for e in s['events']]
        current = {k: s.get(k) for k in SETTINGS if k in s}
        if settings is not None and current != settings:
            raise ValueError(f'{directory}: evaluation settings differ from the first directory')
        settings = current
        for level in LEVELS:
            rates = summary.rates(s, level, sample='reference', selection='technical')
            if rates is None:
                raise ValueError(f'{directory}: no reference level {level}')
            for metric, name in (('efficiency', 'efficiency'), ('fake_rate', 'fake_ratio')):
                total = counts.setdefault(f'{level}/{name}', [0, 0])
                total[0] += int(rates[metric]['accepted'])
                total[1] += int(rates[metric]['total'])
    return counts, events, settings


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('cohort', choices=('inclusive', 'highpt'))
    parser.add_argument('directories', nargs='+', type=Path)
    parser.add_argument('--note', required=True, help='Evaluator revision and settings, for the provenance.')
    args = parser.parse_args()
    path = DATA / f'{args.cohort}.json'
    scan = json.loads(path.read_text())
    counts, events, settings = collect(args.directories)
    if events != scan['events']:
        raise ValueError('Evaluated events differ from the cohort events')
    scan['reference'] = counts
    scan['reference_provenance'] = {
        'tracks': 'published CKF tracks of the ColliderML release, ACTS reference sample',
        'evaluations': [str(d) for d in args.directories],
        'events': len(events),
        'settings': settings,
        'note': args.note,
    }
    # Keep the cohort's event list as written (16 IDs per line).
    text = EVENTS.sub(lambda _: EVENTS.search(path.read_text()).group(0), json.dumps(scan, indent=2), count=1)
    path.write_text(text + '\n')
    print(args.cohort, len(events), {k: v for k, v in counts.items() if k.startswith('proto')})


if __name__ == '__main__':
    main()
