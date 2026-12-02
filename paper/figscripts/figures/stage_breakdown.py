"""Per-stage time of inference and of one training step for the PU50 arms, from the step_profile.json of the
reports/pareto-v1 batches (the newest batch that profiled an arm wins, as in reports/pareto-v1/table.py).

Inference is split into encoder, decoder and other (the rest of the forward pass, computed per event); training into
forward, loss, matcher and backward. Each segment is the median over the profiled events.

  python paper/plot.py stage_breakdown
"""
import json
import statistics
from pathlib import Path

from figscripts.utils import style
from figscripts.utils.arms import label
from figscripts.utils.figio import RUNS, rel, save

PARETO = RUNS / 'reports/pareto-v1'
ORDER = ('pu50_edgegeo_dec8_s42', 'pu50_flexgeo15eta30_dec8_s42', 'pu50_flexgeo21eta42_dec8_s42',
         'pu50_flexgeo15eta30norope_dec8_s42', 'pu50_window512rope_dec8_s42', 'pu50_window268rope_dec8_s42',
         'pu50_window512_dec8_s42',
         'pu50_edgegeo_dec3_s42', 'pu50_flexgeo15eta30_dec3_s42', 'pu50_window512rope_dec3_s42',
         'pu50_window512rope_enc6_dec3_s42', 'pu50_window512_dec3_s42')
INFERENCE = (('encoder', style.STAGES['encoder'], lambda r: r['inference_encoder_s']),
             ('decoder', style.STAGES['decoder'], lambda r: r['inference_decoder_s']),
             ('other', style.STAGES['other'], lambda r: r['inference_forward_s'] - r['inference_encoder_s']
              - r['inference_decoder_s']))
TRAINING = (('forward', style.STAGES['forward'], lambda r: r['train_forward_s']),
            ('loss', style.STAGES['loss'], lambda r: r['train_loss_s']),
            ('matching', style.STAGES['matcher'], lambda r: r['train_matcher_s']),
            ('backward', style.STAGES['backward'], lambda r: r['train_backward_s']))

profiles = {}
gpus = set()
for path in sorted(PARETO.glob('batch*/step_profile.json')):
    data = json.loads(path.read_text())
    for result in data['results']:
        name = Path(result['run']).name
        if name.startswith('pu50_'):
            profiles[name] = (path, result)
            gpus.add(data['gpu'])
rows = [arm for arm in ORDER if arm in profiles]
arms = rows
missing = [arm for arm in ORDER if arm not in profiles and (RUNS / 'runs/pareto-v1' / arm).is_dir()]


def stages(result, spec):
    return {name: 1000 * statistics.median(fn(row) for row in result['rows']) for name, _, fn in spec}


values = {arm: {'inference_ms': stages(profiles[arm][1], INFERENCE), 'training_ms': stages(profiles[arm][1], TRAINING),
                'events': profiles[arm][1]['events'], 'step': profiles[arm][1]['step'],
                'source': rel(profiles[arm][0])} for arm in arms}

plt = style.setup()
fig, axes = plt.subplots(1, 2, figsize=(style.PAGE, 0.23 * len(rows) + 0.95), sharey=True)
y = [rows.index(arm) + (0.5 if '_dec3' in arm else 0.0) for arm in arms]  # a gap between the two decoder depths
for ax, key, spec, xlabel, scale in ((axes[0], 'inference_ms', INFERENCE, 'Inference time per event [ms]', 1.0),
                                     (axes[1], 'training_ms', TRAINING, 'Training step time [s]', 1e-3)):
    left = [0.0] * len(arms)
    for name, colour, _ in spec:
        width = [scale * values[arm][key][name] for arm in arms]
        ax.barh(y, width, left=left, color=colour, height=0.72, label=name, edgecolor='white', lw=0.4)
        left = [a + b for a, b in zip(left, width, strict=True)]
    ax.set_xlabel(xlabel)
    ax.legend(loc='lower right', ncol=1, handlelength=1.0, handletextpad=0.4, labelspacing=0.3)
    ax.grid(axis='y', visible=False)
    ax.tick_params(axis='y', length=0)
axes[0].set_yticks(y)
axes[0].set_yticklabels([label(arm) for arm in arms])
axes[0].invert_yaxis()
fig.tight_layout(w_pad=1.2)

events = '/'.join(str(e) for e in sorted({v['events'] for v in values.values()}))
gpu = ' / '.join(sorted(gpus)).replace('NVIDIA A100-SXM4-80GB', 'A100 (80\\,GB)')
caption = (f'Median time per stage at a pileup of 50 over {events} validation events on one {gpu}. Left: inference'
           f' (forward pass only) split into encoder, decoder and the rest of the forward pass. Right: one training'
           f' step split into forward pass, loss, matching of predictions to particles and backward pass. Each segment is the median'
           f' of that stage over the events.')
save(fig, 'stage_breakdown', caption, {
    'sources': sorted({v['source'] for v in values.values()}),
    'missing_arms': missing,
    'definition': 'other = inference_forward_s - inference_encoder_s - inference_decoder_s per event; medians per stage',
    'values': values,
}, wide=True)
for arm in arms:
    print(arm, {k: round(v, 1) for k, v in values[arm]['inference_ms'].items()},
          {k: round(v, 1) for k, v in values[arm]['training_ms'].items()})
print('missing:', missing)
