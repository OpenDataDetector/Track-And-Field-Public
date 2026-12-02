"""Track efficiency against inference time and training step time for every PU50 arm in reports/pareto-v1.

Efficiency is the ACTS proto-level (pre-fit) efficiency at very loose and tight matching; no KF numbers. Inference
time is the step_profile median of the full forward pass; training step time is the median logged step time of the
run (both carried in reports/pareto-v1/table.json). Colour is the encoder family (style.py), filled markers have
eight decoder layers, open markers three. The labelled points are on the frontier of each panel (no other arm is both
faster and more efficient).

  python paper/plot.py pareto_pu50
"""
import json
from pathlib import Path

from figscripts.utils import style
from figscripts.utils.arms import decoders
from figscripts.utils.figio import RUNS, rel, save

TABLE = RUNS / 'reports/pareto-v1/table.json'
LEVELS = (('eff', 'very loose'), ('eff_tight', 'tight'))


def frontier(points):
    """Names of points with no other point at lower or equal time and higher efficiency."""
    keep = []
    for name, x, y in points:
        if not any(x2 <= x and y2 > y or x2 < x and y2 >= y for _, x2, y2 in points):
            keep.append(name)
    return keep


table = json.loads(TABLE.read_text())
arms = {arm: row for arm, row in table.items() if arm.startswith('pu50_') and row.get('eff') is not None}
profile_events = set()
gpus = set()
for arm, row in arms.items():
    profile = json.loads((RUNS / 'reports/pareto-v1' / row['batch'] / 'step_profile.json').read_text())
    gpus.add(profile['gpu'])
    for result in profile['results']:
        if Path(result['run']).name == arm:
            profile_events.add(result['events'])

plt = style.setup()
fig, axes = plt.subplots(1, 2, figsize=(style.PAGE, 2.7))
# Points the legend alone does not identify (same family and decoder depth as another point) get a short label.
NOTES = {'pu50_flexgeo21eta42_dec8_s42': ((4, 4), 'left', '$21\\times42$'),
         'pu50_flexgeo15eta30norope_dec8_s42': ((-5, 0), 'right', 'no RoPE'),
         'pu50_window268rope_dec8_s42': ((-5, 0), 'right', '268 hits'),
         'pu50_window512rope_enc6_dec3_s42': ((0, -9), 'center', '6 enc. layers')}
frontiers = {}
for col, (level, level_name) in enumerate(LEVELS):
    ax = axes[col]
    points = [(arm, row['infer_ms'], row[level]) for arm, row in arms.items() if row.get('infer_ms') is not None]
    front = frontier(points)
    frontiers[f'{level}/infer_ms'] = front
    line = sorted((x, y) for name, x, y in points if name in front)
    xs = [x for x, _ in line] + [360]
    ys = [y for _, y in line] + [line[-1][1]]
    ax.step(xs, ys, where='post', color='#c8ccd4', lw=1.0, zorder=1)
    for arm, x, y in points:
        fam = style.family(arm)
        filled = decoders(arm) == 8
        ax.plot(x, y, marker=style.MARKERS[fam], ms=6, ls='none', zorder=4, mec=style.COLOURS[fam],
                mfc=style.COLOURS[fam] if filled else 'white', mew=1.2)
        if arm in NOTES:
            offset, ha, text = NOTES[arm]
            ax.annotate(text, (x, y), xytext=offset, textcoords='offset points', fontsize=7, ha=ha,
                        va='center' if offset[1] == 0 else ('bottom' if offset[1] > 0 else 'top'),
                        color=style.COLOURS[fam], zorder=5)
    ax.set_xlim(100, 360)
    ax.set_xlabel('Inference time per event [ms]')
    ax.set_ylabel(f'Efficiency, {level_name} [%]')
    style.percent_axis(ax)
axes[0].set_ylim(0.4, 1.0)
axes[1].set_ylim(0.0, 0.9)

handles = []
for fam, name in (('edgegeo', 'edge-aware'), ('box', r'box in $(\phi,\eta)$ + RoPE'), ('window_rope', 'rank window + RoPE'),
                  ('window', 'rank window (published)')):
    if any(style.family(arm) == fam for arm in arms):
        handles.append(plt.Line2D([], [], marker=style.MARKERS[fam], ls='none', ms=6, color=style.COLOURS[fam], label=name))
handles.append(plt.Line2D([], [], marker='o', ls='none', ms=6, color='#555555', label='8 decoder layers'))
handles.append(plt.Line2D([], [], marker='o', ls='none', ms=6, mec='#555555', mfc='white', mew=1.2, label='3 decoder layers'))
fig.legend(handles=handles, loc='lower center', ncol=3, bbox_to_anchor=(0.5, 0.99), columnspacing=1.2, handletextpad=0.3)
fig.tight_layout(w_pad=1.5)

events = '/'.join(str(e) for e in sorted(profile_events))
gpu = ' / '.join(sorted(gpus)).replace('NVIDIA ', '')
caption = (f'Track efficiency at a pileup of 50 at very loose (left) and tight (right) matching, against the median'
           f' inference time per event (median over {events} events), for {len(arms)} configurations on one {gpu}.'
           f' The encoder family is shown by colour and marker shape; filled markers have eight decoder layers and'
           f' open markers three. The grey line joins the configurations for which no other configuration is both'
           f' faster and more efficient. Configurations that differ from another of the same family and depth are'
           f' labelled. One training run each.')
caption = caption.replace('A100-SXM4-80GB', 'A100 (80\\,GB)')
save(fig, 'pareto_pu50', caption, {
    'sources': [rel(TABLE), 'reports/pareto-v1/batch*/step_profile.json (via table.json)',
                'reports/pareto-v1/train_step_seconds.json (via table.json)'],
    'efficiency': 'ACTS proto-level (pre-fit), min 7 measurements; very loose = proto, tight = proto@tight',
    'frontier': frontiers,
    'points': {arm: {'batch': row['batch'], 'decoder_layers': decoders(arm), 'family': style.family(arm),
                     **{k: row.get(k) for k in ('eff', 'eff_tight', 'infer_ms', 'train_s')}}
               for arm, row in sorted(arms.items())},
}, wide=True)
print('pareto_pu50:', len(arms), 'arms; frontier', json.dumps(frontiers, indent=1))
