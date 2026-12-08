"""Condense the supporting numbers of the appendix text into results/appendix/supporting-numbers.json.

Each entry records its value, its source file and key, the sha256 of the source and the events it was evaluated on.
Sources (R = the run root, PL = R/runs/post-lock/runs):
  trackformers_oracle  R/runs/ablation-appendix/litemu3/tokdiag_t1k/results.json: tight efficiency of the
                       TrackFormers-inspired model with parts of its head replaced by the truth, and the fraction of
                       hits with the right q/pT bin (test1000, seeds 1001-1003, 60,000 updates)
  enccla_trackml       R/runs/trackformers-pu0/trackml_enccla6/predictions_last/paper_metrics.json: class-level
                       TrackML score of the six-layer EncCla reimplementation on 500 TrackML subsets
  vanilla_tunings      final-layer validation loss (PL/<run>/validation.jsonl, key val128/final_loss) and, for the
                       window-2048 run from scratch, the tight efficiency of its 20,000-update checkpoint
                       (shared-history evaluation summary), all on the 128 development events
  pu0_extension        R/runs/post-lock/phase2/extend/results.json: paired gain in tight efficiency from 60,000 to
                       120,000 updates at PU0 (1,000 development events, seeds 2001-2003)
  pu200_lr_screen      PL/<run>/validation.jsonl, val128/acts/proto@tight/efficiency at update 15,000: half the
                       peak rate against the peak rate, both decayed from update 12,000
  graphmf_lr_sweep     R/runs/lrsweep-v1-edgegeo/edgegeo_lr*/validation.jsonl, same key, earlier recipe
Run (login node is fine, it reads a few small files): python paper/collect_appendix_supporting.py
"""
import contextlib
import hashlib
import json
import os
from pathlib import Path

R = Path(os.path.expandvars('$RUN_ROOT'))
PL = R / 'runs/post-lock/runs'
OUT = Path(__file__).resolve().parent / 'results/appendix/supporting-numbers.json'


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def src(p, key, **extra):
    return dict(source=str(p), sha256=sha(p), key=key, **extra)


def validation(run, step, key, path=None):
    path = path or PL / run / 'validation.jsonl'
    rows = []
    for line in path.open():
        with contextlib.suppress(json.JSONDecodeError):
            r = json.loads(line)
            if r.get('step') == step and key in r:
                rows.append(r[key])
    assert rows, (path, step, key)
    return rows[-1], src(path, key, step=step)


def main():
    out = {'note': __doc__.split('\n')[0]}
    # TrackFormers-inspired oracle (tab:trackformers_oracle)
    p = R / 'runs/ablation-appendix/litemu3/tokdiag_t1k/results.json'
    d = json.loads(p.read_text())
    out['trackformers_oracle'] = {
        'readouts': {k: {'mean': d['readouts'][k]['tight']['mean'], 'sd': d['readouts'][k]['tight']['sd'],
                         'n': len(d['readouts'][k]['tight'].get('values', []))}
                     for k in ('pred_pred', 'true_pred', 'pred_true', 'true_true')},
        'exact_qpt': d['classifier']['exact_qpt'],
        'split': 'test1000', 'runs': d['runs'],
        **src(p, 'readouts.<head>.tight, classifier.exact_qpt')}
    # EncCla on TrackML
    p = R / 'runs/trackformers-pu0/trackml_enccla6/predictions_last/paper_metrics.json'
    d = json.loads(p.read_text())
    out['enccla_trackml'] = dict(score_pct=d['enccla_class_trackml_score'], events=d['events'], published_pct=79.9,
                                 **src(p, 'enccla_class_trackml_score'))
    # VanillaMF tunings (tab:vanilla_tunings)
    losses = {}
    for name, run, step in (('window512_69k', 'pl_va_pu200_bg2_s42', 69000),
                            ('window2048_scratch_20k', 'pl_va_pu200_bg2_s42_w2048_scratch', 20000),
                            ('window512_20k', 'pl_va_pu200_bg2_s42', 20000),
                            ('ropemf_84k', 'pl_fg_pu200_ext84k', 84000),
                            ('graphmf_84k', 'pl_eg_pu200_ext84k', 84000)):
        v, s = validation(run, step, 'val128/final_loss')
        losses[name] = dict(value=v, run=run, **s)
    p = Path(os.path.expandvars('$SCRATCH/shared-history/pl_va_pu200_bg2_s42_w2048_scratch/step-20000/evaluation/'
             'summary.json'))
    d = json.loads(p.read_text())
    out['vanilla_tunings'] = dict(final_layer_validation_loss=losses, events=128, window2048_scratch_20k_tight=dict(
        value_pct=100 * d['metrics']['input']['proto@tight']['trackeff_vs_eta']['fraction'],
        **src(p, 'metrics.input.proto@tight.trackeff_vs_eta.fraction')))
    # PU0 extension to 120,000 updates
    p = R / 'runs/post-lock/phase2/extend/results.json'
    d = json.loads(p.read_text())
    out['pu0_extension'] = dict(models={k: dict(mean_gain_pp=v['mean_gain_pp'], gain_sd_pp=v['gain_sd_pp'],
                                                paired_gains_pp=v['paired_gains_pp'])
                                        for k, v in d['models'].items()},
                                split='eval1000', note='v6: dynamic-query MaskFormer; va: VanillaMF; fg: RopeMF; '
                                'eg: GraphMF', **src(p, 'models.<model>.mean_gain_pp'))
    # PU200 learning-rate screen at 15,000 updates
    key = 'val128/acts/proto@tight/efficiency'
    screen = {}
    for name, run in (('ropemf_half', 'pl_fg_pu200_bg2_lr05_s42'), ('ropemf_peak', 'pl_fg_pu200_bg2_s42_br12k15k'),
                      ('vanillamf_half', 'pl_va_pu200_bg2_lr05_s42'),
                      ('vanillamf_peak', 'pl_va_pu200_bg2_s42_br12k15k')):
        v, s = validation(run, 15000, key)
        screen[name] = dict(value_pct=100 * v, run=run, **s)
    out['pu200_lr_screen'] = dict(runs=screen, events=128)
    sweep = {}
    for lr in ('2.00e-4', '5.00e-5'):
        for step in (2500, 10000):
            v, s = validation(None, step, key, R / f'runs/lrsweep-v1-edgegeo/edgegeo_lr{lr}/validation.jsonl')
            sweep[f'lr{lr}_{step}'] = dict(value_pct=100 * v, **s)
    out['graphmf_lr_sweep'] = dict(runs=sweep, events=128, note='earlier version of the recipe')
    OUT.write_text(json.dumps(out, indent=1) + '\n')


if __name__ == '__main__':
    main()
