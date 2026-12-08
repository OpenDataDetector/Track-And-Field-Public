"""Record the evaluator and the inference sources of the re-scored calibration scan in results/calibration/<cohort>.json.

python update_json.py <repo checkout>
Replaces the run identities of the earlier scans (run_identity, dynknn_run_identity, acorn_run_identity,
pure_cc_run_identity) by an `evaluation` block: evaluator, settings and, per model, the inference record and its SHA-256.
Keeps the cohort's event list as written.
"""
import os
import hashlib
import json
import re
import sys
from pathlib import Path

INFER = Path(os.path.expandvars('$SCRATCH/calib84k_shared/infer'))
OUT = Path(os.path.expandvars('$SCRATCH/scratch/sprint_1204/calib_rescore'))
TAGS = {'edgegeo': 'EG_ext84k', 'flexgeo': 'FG_ext84k', 'edgegeo_dynknn': 'DK_ft84k',
        'window512': 'VA_69k', 'window2048_continued': 'A_va_w2048_published'}
GNN_SCORES = Path(os.path.expandvars('$SCRATCH/gnn-pu200-paper/infer/paper/cc0.5/timing.json'))
EVENTS = re.compile(r'"events": \[[^\]]*\]')
COHORT = {'inclusive': 'truth pT >= 1 GeV, fitted pT >= 0.9 GeV', 'highpt': 'truth and fitted pT >= 10 GeV'}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    data = Path(sys.argv[1]) / 'paper/results/calibration'
    sources = {}
    for model, tag in TAGS.items():
        record = json.loads((INFER / tag / 'inference.json').read_text())
        sources[model] = {'inference_record': str(INFER / tag / 'inference.json'),
                          'inference_record_sha256': sha(INFER / tag / 'inference.json'),
                          'checkpoint_sha256': record['checkpoint_sha256'],
                          'stored_pairs': record['stored_pairs'], 'precision': record['precision']}
    gnn = json.loads(GNN_SCORES.read_text())['config']
    sources['acorn'] = {'edge_scores_record': str(GNN_SCORES), 'edge_scores_record_sha256': sha(GNN_SCORES),
                        'checkpoint_sha256': gnn['checkpoint_sha256'],
                        'track_building': 'calibration-rescore/scripts/gnn_build.py (Acorn 7e10a43, pinned image)',
                        'track_building_sha256': sha(OUT / 'scripts/gnn_build.py')}
    for cohort in ('inclusive', 'highpt'):
        path = data / f'{cohort}.json'
        text = path.read_text()
        scan = json.loads(text)
        for key in ('run_identity', 'dynknn_run_identity', 'acorn_run_identity', 'pure_cc_run_identity'):
            scan.pop(key, None)
        for model, source in sources.items():
            assert scan['models'][model][1] == source['checkpoint_sha256'], model
        scan['evaluation'] = {
            'evaluator': 'mltr-evaluate (pilot.score.prediction_run) of repo origin/main 3f93b2f6, pyacts 48.5.0',
            'settings': {'selection': 'technical', 'assignment': 'shared', 'working_points': True,
                         'min_measurements': 7, 'chi2_cut': 100, 'max_holes': 2, 'max_outliers': 2,
                         'cohort': COHORT[cohort], 'fakes': 'pre-fit fakes over every candidate-cut track'},
            'date': '2026-12-04', 'sources': sources}
        out = EVENTS.sub(lambda _: EVENTS.search(text).group(0), json.dumps(scan, indent=2), count=1)
        path.write_text(out + '\n')
        print('updated', path)


if __name__ == '__main__':
    main()
