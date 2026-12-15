"""Condense log-pT efficiency counts that the paper's standard pT ranges need and the snapshots lack.

The standard ranges are bins of the ACTS evaluator's trackeff_vs_LogPt axis (eleven logarithmic bins from 0.1 to
100 GeV, left-closed); high pT is its top four bins, 8.11 to 100 GeV. Reads, on NERSC, the per-group counts.json of
the stored ACTS evaluations (shared hits, pre-fit, current evaluator; no inference or scoring is run) and writes

  results/pattern-recognition/logpt-pu200.json   technical loose-DM and tight-DM counts per log-pT bin of the six
      pipelines of tab:highpt_technical on the 9,998 test events of detailed-pu200.json.zst. The snapshot holds these
      histograms for five pipelines and not for VanillaMF; the five must equal the snapshot (checked here).
  results/gnn-builders-9881/gnn_builders.json     adds physics/tight/efficiency_8_100 and targets_8_100 (accepted,
      total) to `cohort`: the physics selection, tight DM, 8.11 to 100 GeV, on the 9,881 test events.

    python paper/collect_logpt_counts.py
"""

import hashlib
import json
import os
from pathlib import Path

import numpy as np
import zstandard

TOOLS = Path(__file__).resolve().parent
N = Path(os.path.expandvars('$SCRATCH/scratch/sprint_1202/numbers'))  # 9,998 events, 80 groups
T = Path(os.path.expandvars('$SCRATCH/scratch/sprint_1203/testmove'))  # track builders on the 9,881 events
PATTERN = TOOLS / 'results/pattern-recognition'
BUILDERS = TOOLS / 'results/gnn-builders-9881'
MAIN = {
    'NewGNN': 'acorn',
    'EdgeGeo': 'edgegeo',
    'FlexGeo': 'flexgeo',
    'DynKnn': 'edgegeo_dynknn',
    'MaskFormer': 'window2048_continued',
    'Published': 'CKF',
}
BUILDER_DIRS = {
    'FastWalkthrough': N / 'eval/acorn',
    'CC&JR': T / 'eval/GNN_ccjr',
    'Pure CC': T / 'eval/GNN_cc08',
    'CKF': N / 'eval/CKF',
}
HIST = 'trackeff_vs_LogPt'
HIGH_PT_BINS = slice(7, 11)


def pooled(root, groups, level):
    """(edges, accepted, total) of one level summed over the groups; the events of each group are checked."""
    edges, accepted, total = None, 0, 0
    for g in groups:
        c = json.loads((root / g['name'] / 'counts.json').read_text())
        if c['events'] != g['events']:
            raise ValueError(f'{root}/{g["name"]}: events differ from the group list')
        h = c['levels'][level][HIST]
        if edges is not None and not np.array_equal(edges, h['edges']):
            raise ValueError('bin edges differ between groups')
        edges = h['edges']
        accepted = accepted + np.asarray(h['accepted'], dtype=np.int64)
        total = total + np.asarray(h['total'], dtype=np.int64)
    return edges, accepted.tolist(), total.tolist()


def write_sums(directory, name):
    path = directory / 'SHA256SUMS'
    lines = [line for line in path.read_text().splitlines() if line.split()[-1] != name]
    lines.append(f'{hashlib.sha256((directory / name).read_bytes()).hexdigest()}  {name}')
    path.write_text('\n'.join(lines) + '\n')


def main():
    groups = json.loads((N / 'chunks.json').read_text())
    with zstandard.open(PATTERN / 'detailed-pu200.json.zst', 'rt', encoding='utf-8') as stream:
        snapshot = json.load(stream)
    if sorted(e for g in groups for e in g['events']) != sorted(snapshot['events']):
        raise ValueError('the groups are not the events of the snapshot')
    stored = {m['tag']: m['histograms'] for m in snapshot['models']}
    models = {}
    for tag, directory in MAIN.items():
        models[tag] = {}
        for level in ('proto', 'proto@tight'):
            edges, accepted, total = pooled(N / 'eval' / directory, groups, level)
            models[tag][f'{level}/{HIST}'] = {'accepted': accepted, 'total': total}
            h = stored[tag].get(f'{level}/{HIST}')
            if h and (h['accepted'] != accepted or h['total'] != total or not np.allclose(h['edges'], edges)):
                raise ValueError(f'{tag} {level}: counts differ from the snapshot')
    out = {
        'schema_version': 1,
        'description': 'Technical efficiency counts per trackeff_vs_LogPt bin (proto = loose DM, proto@tight = '
        'tight DM), pre-fit, shared hits, on the events of detailed-pu200.json.zst',
        'cohort_sha256': snapshot['cohort_sha256'],
        'events': len(snapshot['events']),
        'edges': edges,
        'models': models,
    }
    (PATTERN / 'logpt-pu200.json').write_text(json.dumps(out, indent=1) + '\n')
    write_sums(PATTERN, 'logpt-pu200.json')

    test_groups = [g for g in groups if not g['name'].startswith('dev/')]
    builders = json.loads((BUILDERS / 'gnn_builders.json').read_text())
    for name, root in BUILDER_DIRS.items():
        _, accepted, total = pooled(root, test_groups, 'proto[physics]@tight')
        cohort = builders[name]['cohort']
        old = [int(sum(accepted[8:11])), int(sum(total[8:11]))]
        if old != cohort['targets_15_100']:
            raise ValueError(f'{name}: the stored 15.2 to 100 GeV counts are not reproduced')
        pair = [int(sum(accepted[HIGH_PT_BINS])), int(sum(total[HIGH_PT_BINS]))]
        cohort['physics/tight/efficiency_8_100'] = round(100 * pair[0] / pair[1], 3)
        cohort['targets_8_100'] = pair
    (BUILDERS / 'gnn_builders.json').write_text(json.dumps(builders, indent=1) + '\n')
    write_sums(BUILDERS, 'gnn_builders.json')


if __name__ == '__main__':
    main()
