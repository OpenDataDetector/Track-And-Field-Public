"""Peak GPU memory of one PU200 training step without a hit filter, per set of memory options, and the median step
time with and without those options. Source: runs/pu200-nofilter-memory/job*/ (one JSON per option set, written by
the memory profiler; timing_*.json hold 55-step timing runs, the first 5 steps warm-up).

Peak memory is the largest per-phase peak (forward, loss, backward, optimizer) of torch.cuda allocated memory for
one training step on a single event. The GPU limit is read from the GPU name recorded in the files.

  python paper/plot.py memory_nofilter
"""
import json
import re

from figscripts.utils import style
from figscripts.utils.figio import RUNS, rel, save

STUDY = RUNS / 'runs/pu200-nofilter-memory'
PROFILES = ('baseline', 'contiguous', 'all', 'lsca_all')     # job1/<name>.json, cumulative option sets
TIMINGS = ('job1/timing_filtered_baseline.json', 'job2/timing_filtered_all.json', 'job1/timing_unfiltered_all.json')
OPTION_NAMES = {'contiguous_decoder_masks=true': 'contiguous decoder masks',
                'repair.mask_loss_views=true': 'mask loss on views',
                'repair.relational_encoder.release_reset_state=true': 'encoder state released'}


def option_names(data):
    names = [OPTION_NAMES[o] for o in data['overrides']]
    if m := re.search(r'lsca(\d+)', data['config']):
        names.append(f'local strided cross-attention (window {m[1]})')
    return names


def option_label(data):
    return ' + '.join(option_names(data)) or 'no options'


profiles, gpus, events = {}, set(), {}
previous = []
for name in PROFILES:
    path = STUDY / 'job1' / f'{name}.json'
    data = json.loads(path.read_text())
    gpus.add(data['gpu'])
    added = [n for n in option_names(data) if n not in previous]   # options are cumulative down the list
    previous = option_names(data)
    profiles[name] = {'label': option_label(data), 'source': rel(path), 'overrides': data['overrides'], 'peak_gib': {},
                      'row': '+ ' + ',\n+ '.join(added) if added else 'no options'}
    for entry in data['entries']:
        event = entry['entry'].rsplit('/', 1)[-1].removesuffix('.pt')
        events[event] = entry['hits']
        if entry['status'] == 'ok':
            profiles[name]['peak_gib'][event] = max(p['peak_gib'] for p in entry['phases'].values())
timings = {}
for name in TIMINGS:
    data = json.loads((STUDY / name).read_text())
    gpus.add(data['gpu'])
    t = data['timing']
    timings[name] = {'label': ('filtered' if 'filtered97' in data['config'] else 'no filter') + ', '
                     + ('all options' if data['overrides'] else 'no options'),
                     'median_step_seconds': t['median_step_seconds'], 'max_peak_gib': t['max_peak_gib'],
                     'median_hits': t['median_hits'], 'steps': t['steps'], 'warmup': t['warmup'],
                     'source': rel(STUDY / name)}
assert len(gpus) == 1, gpus
gpu = gpus.pop()
limit_gb = float(re.search(r'(\d+)GB', gpu)[1])

plt = style.setup()
fig, (ax, bx) = plt.subplots(1, 2, figsize=(style.PAGE, 2.5), gridspec_kw={'width_ratios': [1.7, 1]})
order = sorted(events, key=events.get)
shades = ('#9aa0aa', '#4c566a')   # smaller and larger event
xs = range(len(PROFILES))
for j, event in enumerate(order):
    pts = [(i, profiles[name]['peak_gib'][event]) for i, name in enumerate(PROFILES) if event in profiles[name]['peak_gib']]
    ax.plot([i for i, _ in pts], [v for _, v in pts], color=shades[j], marker='o', ms=5, lw=1.4,
            label=f'event with {events[event]:,} hits')
    for i, v in pts:
        ax.annotate(f'{v:.1f}', (i, v), xytext=(0, 6), textcoords='offset points', ha='center', va='bottom', fontsize=7,
                    color=shades[j])
ax.axhline(limit_gb, color=style.COLOURS['window'], lw=1.0, ls=(0, (4, 2)))
ax.text(len(PROFILES) - 0.6, limit_gb - 2, f'GPU memory ({limit_gb:.0f} GB)', ha='right', va='top', fontsize=7,
        color=style.COLOURS['window'])
SHORT = {'baseline': 'none', 'contiguous': '+ contiguous\nmasks', 'all': '+ loss views,\nstate release',
         'lsca_all': '+ LSCA'}
ax.set_xticks(list(xs), [SHORT[n] for n in PROFILES], fontsize=7.5)
ax.set_xlim(-0.3, len(PROFILES) - 0.5)
ax.set_ylim(0, 88)
ax.set_ylabel('Peak memory per step [GiB]')
ax.grid(axis='x', visible=False)
ax.legend(loc='lower left', handlelength=1.6)

for i, name in enumerate(TIMINGS):
    tt = timings[name]
    bx.barh(i, tt['median_step_seconds'], height=0.55, color='#9aa0aa' if 'no filter' not in tt['label'] else '#4c566a')
    bx.text(tt['median_step_seconds'] + 0.15, i, f"{tt['median_step_seconds']:.2f} s", va='center', fontsize=7.5)
bx.set_yticks(range(len(TIMINGS)))
bx.set_yticklabels([timings[n]['label'].replace(', ', ',\n') for n in TIMINGS], fontsize=7.5)
bx.invert_yaxis()
bx.set_xlabel('Median training step time [s]')
bx.set_xlim(0, 1.2 * max(tt['median_step_seconds'] for tt in timings.values()))
bx.grid(axis='y', visible=False)
bx.set_axisbelow(True)
bx.tick_params(axis='y', length=0)
fig.tight_layout(w_pad=2.0)

steps = {(t['steps'], t['warmup']) for t in timings.values()}
(n_steps, n_warm), = steps
hits = {t['label']: t['median_hits'] for t in timings.values()}
caption = (f'Left: peak GPU memory of one PU200 training step without a hit filter, for one event of'
           f' {min(events.values()):,} hits and one of {max(events.values()):,} hits. Memory options are added'
           f' cumulatively from left to right (contiguous decoder attention masks; the mask loss computed on views'
           f' and the encoder edge state released; local strided cross-attention, LSCA); points not measured are not drawn. The dashed line is the memory of one'
           f' {gpu.replace("NVIDIA ", "")}.'
           f' Right: median training step time over {n_steps - n_warm} steps after {n_warm} warm up steps, on'
           f' filtered events (median {hits["filtered, all options"]:,.0f} hits) and unfiltered events (median'
           f' {hits["no filter, all options"]:,.0f} hits). All options means the first three options on the left.')
caption = caption.replace('A100-SXM4-80GB', 'A100 (80\\,GB)')
save(fig, 'memory_nofilter', caption, {
    'sources': [p['source'] for p in profiles.values()] + [t['source'] for t in timings.values()],
    'peak_definition': 'max over phases (forward, loss, backward, optimizer) of peak_gib (torch allocated)',
    'gpu': gpu, 'limit_gb': limit_gb, 'events': events, 'profiles': profiles, 'timings': timings,
}, wide=True)
for name in PROFILES:
    print(name, profiles[name]['label'], {k: round(v, 2) for k, v in profiles[name]['peak_gib'].items()})
for t in timings.values():
    print(t['label'], round(t['median_step_seconds'], 3), 's; peak', round(t['max_peak_gib'], 2), 'GiB')
