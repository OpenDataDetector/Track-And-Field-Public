"""Truth ceiling against hits kept per event for the PU200 hit-filter recall scan.

For each filter threshold in reports/acts-wp/recall/recall_scan.json, every kept hit is assigned to its true particle
and the result is scored with ACTS (reports/acts-wp/recall/acts/oracle_<key>/summary.json). The y axis is the
pre-fit (proto-level) efficiency of that assignment at very loose and perfect matching; no KF numbers. The current
filter is the calib97 threshold used to build prepared/pu200-full-v1/filtered-graph-r97.

  python paper/plot.py filter_recall
"""
import json

from figscripts.utils import style
from figscripts.utils.figio import RUNS, rel, save

RECALL = RUNS / 'reports/acts-wp/recall'
CURRENT, NONE = 'calib97_threshold', 'no_filter'
LEVELS = (('proto', 'very loose', '-'), ('proto@perfect', 'perfect', '--'))


def efficiency(summary, level):
    entry = json.loads(summary.read_text())['inclusive_metrics']['input'][level]['trackeff_vs_eta']
    return entry['accepted'] / entry['total']


scan = json.loads((RECALL / 'recall_scan.json').read_text())
points = {}
missing = []
for key, row in scan.items():
    summary = RECALL / 'acts' / f'oracle_{key}' / 'summary.json'
    if not summary.exists():
        missing.append(key)
        continue
    points[key] = {'kept_hits_per_event': row['kept_hits_per_event'], 'signal_recall': row['signal_recall'],
                   'threshold': row['threshold'], 'source': rel(summary),
                   **{level: efficiency(summary, level) for level, _, _ in LEVELS}}

plt = style.setup()
fig, ax = plt.subplots(figsize=(style.COLUMN, 2.7))
order = sorted(points, key=lambda k: points[k]['kept_hits_per_event'])
for level, name, ls in LEVELS:
    ax.plot([points[k]['kept_hits_per_event'] / 1e3 for k in order], [100 * points[k][level] for k in order],
            ls=ls, marker='o', ms=3.5, color='#6b7280', label=f'truth, {name}', zorder=2)
    for key, marker, colour, text in ((CURRENT, '*', '#111418', 'filter used for training'),
                                      (NONE, 'D', '#111418', 'no filter')):
        if key in points:
            ax.plot(points[key]['kept_hits_per_event'] / 1e3, 100 * points[key][level], marker=marker,
                    ms=10 if marker == '*' else 5, color=colour, mfc='white' if marker == 'D' else colour,
                    mew=1.2, ls='none', zorder=3,
                    label=text if level == 'proto' else None)
for key in order:
    if key not in (CURRENT, NONE):
        p = points[key]
        ax.annotate(f"{100 * p['signal_recall']:.1f}%", (p['kept_hits_per_event'] / 1e3, 100 * p['proto@perfect']),
                    xytext=(4, -6), textcoords='offset points', ha='left', va='top', fontsize=7, color='#555555')
for key in missing:
    ax.text(0.02, 0.02, f'placeholder: oracle_{key}, pending ACTS evaluation', transform=ax.transAxes, fontsize=5.5,
            color='#555555', bbox={'fc': '#eeeeee', 'ec': 'none'})
ax.set_ylim(bottom=min(100 * p['proto@perfect'] for p in points.values()) - 1.2)
ax.set_xlabel('Hits kept per event [$10^3$]')
ax.set_ylabel('Efficiency [%]')
ax.legend(loc='lower right')
fig.tight_layout()

events = json.loads((RECALL / 'acts' / f'oracle_{order[0]}' / 'summary.json').read_text())['events']
caption = (f'Track efficiency at a pileup of 200 when every hit kept by the hit filter is assigned to its true'
           f' particle, against the mean number of hits kept per event, at very loose (solid) and perfect (dashed)'
           f' matching on {len(events)} validation events. Each grey point is one filter threshold, labelled with'
           f' the percentage of signal hits kept. The star is the threshold used for the filtered PU200 training'
           f' data. The open diamond is without a filter.')
save(fig, 'filter_recall', caption, {
    'sources': [rel(RECALL / 'recall_scan.json')] + [p['source'] for p in points.values()],
    'efficiency': 'ACTS proto-level (pre-fit), min 7 measurements, inclusive_metrics.input; very loose = proto',
    'current_filter': CURRENT, 'missing': missing, 'points': points,
})
for key in order:
    p = points[key]
    print(f"{key:>18} kept {p['kept_hits_per_event']:9.0f} recall {p['signal_recall']:.4f} "
          f"vloose {100 * p['proto']:.1f} perfect {100 * p['proto@perfect']:.1f}")
