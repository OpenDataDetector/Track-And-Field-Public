"""Write the stage plans of one pileup-curriculum chain plus matched fresh controls.

Usage:
  mltr-plan-curriculum --chain window512_s42 \\
      --levels pu0:<pu0 filtered cache.json> pu5:<pu5 filtered cache.json> [pu10:... pu20:... pu50:...] \\
      --mode vanilla --encoder-mask '{"kind": "window", "size": 512}' --seed 42 \\
      [--stage-steps 10000] [--first-stage-steps 30000] [--lr-peak-scale 0.33] [--warmup-pct 0.1]

Per level everything else (manifest, calibration, raw_validation, pileup
collisions, event count) is read from the cache's config; the levels must share
the same validation event ids so backward transfer compares like with like.

`--first-stage-checkpoint <checkpoint.pt>` reuses an existing completed run of
the same recipe (mode, encoder_mask, cache) as the first stage instead of
retraining it: chain.json records the external source (path, sha256, step) and
the second stage's `initialize_from` points at it. The external run is not
scored by the chain driver; its own-level finder score comes from its campaign.

Layout under --root (default <pilot run root>/runs/curriculum-v1):
  plans/<chain>_<level>.json              stage plans; the first is a fresh plan, later ones carry `curriculum`
  plans/<chain>_<level>_fresh<N>k.json    matched fresh controls (stage-steps and first-stage-steps) per level
  <chain>/chain.json                      the chain manifest consumed by mltr-chain
  <chain>/<level>/                        stage outputs; <chain>/controls/<level>_fresh<N>k/ control outputs
"""

import argparse
import json
from pathlib import Path

from ..paths import ROOT

DEFAULT_REPAIR = {'normalize_focal': True, 'safe_reductions': True, 'null_mask_weight': 5.0}


def parse_level(text):
    level, _, cache = text.partition(':')
    if not level or not cache:
        raise ValueError(f'Level {text!r} must look like pu5:/path/to/cache.json.')
    return level, Path(cache)


def level_record(level, cache_path):
    cache = json.loads(Path(cache_path).read_text())
    config = cache['config']
    if cache.get('scope') != 'complete_events':
        raise ValueError(f'{level}: curriculum levels need complete-event caches.')
    manifest = json.loads(Path(config['manifest']).read_text())
    filter_dir = config.get('filter_dir')
    if not filter_dir or Path(filter_dir).name != 'keep':
        raise ValueError(f'{level}: expected a filtered cache whose filter_dir ends in /keep.')
    return {
        'level': level,
        'cache': str(cache_path),
        'manifest': config['manifest'],
        'calibration': str(Path(filter_dir).parent),
        'raw_validation': manifest['raw_validation'],
        'pileup_collisions': int(config['target_vertices']) - 1,
        'events': len(cache['splits']['train']),
        'queries': int(config['queries']),
        'validation_event_ids': [int(entry['event_id']) for entry in cache['splits']['validation']],
    }


def external_first_stage(checkpoint, level, mode, encoder_mask):
    """Describe a completed external run usable as the chain's first stage; refuse a recipe mismatch."""
    import hashlib

    import torch

    checkpoint = Path(checkpoint)
    if not checkpoint.is_file():
        raise ValueError(f'First-stage checkpoint {checkpoint} does not exist.')
    with checkpoint.open('rb') as stream:
        sha256 = hashlib.file_digest(stream, 'sha256').hexdigest()
    state = torch.load(checkpoint, map_location='cpu', weights_only=False, mmap=True)
    config, step = state['config'], int(state['step'])
    del state
    if step != config.get('steps'):
        raise ValueError(f'First-stage checkpoint is at step {step}, not its declared endpoint {config.get("steps")}.')
    if config.get('mode') != mode or config.get('encoder_mask') != encoder_mask:
        raise ValueError('First-stage checkpoint mode/encoder_mask differ from the chain recipe.')
    if config.get('stage_index', 0) != 0:
        raise ValueError('First-stage checkpoint must itself be a fresh (stage 0) run.')
    if config.get('cache') != level['cache'] or config.get('cache_config', {}).get('queries') != level['queries']:
        raise ValueError(
            'First-stage checkpoint was trained on a different cache or query capacity than the first level.'
        )
    return {
        'checkpoint': str(checkpoint),
        'sha256': sha256,
        'step': step,
        'steps': int(config['steps']),
        'source_name': config.get('name'),
        'source_plan_sha256': config.get('plan_sha256'),
        'seed': config.get('seed'),
        'repair': config.get('repair'),
        'out': str(checkpoint.parent),
    }


def fresh_plan(name, level, mode, encoder_mask, seed, steps, repair):
    plan = {
        'name': name,
        'level': level['level'],
        'mode': mode,
        'manifest': level['manifest'],
        'cache': level['cache'],
        'calibration': level['calibration'],
        'raw_validation': level['raw_validation'],
        'pileup_collisions': level['pileup_collisions'],
        'events': level['events'],
        'steps': steps,
        'seed': seed,
    }
    if encoder_mask is not None:
        plan['encoder_mask'] = encoder_mask
    plan['repair'] = repair
    return plan


def write_chain(
    root,
    chain,
    levels,
    mode,
    encoder_mask,
    seed,
    stage_steps,
    first_stage_steps,
    lr_peak_scale,
    warmup_pct,
    repair=DEFAULT_REPAIR,
    first_stage_checkpoint=None,
):
    if len(levels) < 2:
        raise ValueError('A chain needs at least two levels.')
    if len({level['level'] for level in levels}) != len(levels):
        raise ValueError('Level names must be distinct.')
    reference = levels[0]['validation_event_ids']
    for level in levels[1:]:
        if level['validation_event_ids'] != reference:
            raise ValueError(f"{level['level']} validation event ids differ from {levels[0]['level']}.")
        if level['events'] != levels[0]['events']:
            raise ValueError(f"{level['level']} training cohort size differs from {levels[0]['level']}.")
    for previous, level in zip(levels, levels[1:], strict=False):
        if level['queries'] < previous['queries']:
            raise ValueError('Query capacity must not shrink along the chain; only expansion is supported.')
    plans, chain_dir = root / 'plans', root / chain
    plans.mkdir(parents=True, exist_ok=True)
    chain_dir.mkdir(parents=True, exist_ok=True)
    written = []

    def emit(plan):
        path = plans / f"{plan['name']}.json"
        text = json.dumps(plan, indent=2) + '\n'
        if path.exists() and path.read_text() != text:
            raise ValueError(f'{path} exists with different content; plans are immutable.')
        path.write_text(text)
        written.append(path)
        return path

    external = (
        external_first_stage(first_stage_checkpoint, levels[0], mode, encoder_mask) if first_stage_checkpoint else None
    )
    stages = []
    for index, level in enumerate(levels):
        name = f"{chain}_{level['level']}"
        out = chain_dir / level['level']
        if index == 0 and external:
            stages.append(
                {
                    'level': level['level'],
                    'kind': 'external',
                    'plan': None,
                    'out': external['out'],
                    'steps': external['steps'],
                    'queries': level['queries'],
                    'stage_index': 0,
                    'initialize_from': None,
                    'external': external,
                    'note': 'completed external run reused as the first stage; not trained or scored by the chain driver',
                }
            )
            continue
        if index == 0:
            plan = fresh_plan(name, level, mode, encoder_mask, seed, first_stage_steps, repair)
            kind = 'fresh'
        else:
            plan = fresh_plan(name, level, mode, encoder_mask, seed, stage_steps, repair)
            plan['curriculum'] = {
                'initialize_from': str(Path(stages[-1]['out']) / 'checkpoint.pt'),
                'lr_peak_scale': lr_peak_scale,
                'warmup_pct': warmup_pct,
                'stage_index': index,
                'earlier_levels': [
                    {'level': item['level'], 'cache': item['cache'], 'raw_validation': item['raw_validation']}
                    for item in levels[:index]
                ],
            }
            kind = 'curriculum'
        stages.append(
            {
                'level': level['level'],
                'kind': kind,
                'plan': emit(plan),
                'out': out,
                'steps': plan['steps'],
                'queries': level['queries'],
                'stage_index': index,
                'initialize_from': plan.get('curriculum', {}).get('initialize_from'),
            }
        )
    controls = {}
    for index, level in enumerate(levels):
        controls[level['level']] = {}
        for steps in sorted({stage_steps, first_stage_steps}):
            label = f'fresh{steps // 1000}k'
            if index == 0 and steps == first_stage_steps and stages[0]['kind'] == 'fresh':
                controls[level['level']][label] = {
                    'plan': stages[0]['plan'],
                    'out': stages[0]['out'],
                    'steps': steps,
                    'note': 'identical to the fresh first stage',
                }
                continue
            if index == 0 and external and steps == external['steps']:
                controls[level['level']][label] = {
                    'plan': None,
                    'out': external['out'],
                    'steps': steps,
                    'note': 'the external first-stage run is this control',
                }
                continue
            name = f"{chain}_{level['level']}_{label}"
            plan = fresh_plan(name, level, mode, encoder_mask, seed, steps, repair)
            controls[level['level']][label] = {
                'plan': emit(plan),
                'out': chain_dir / 'controls' / f"{level['level']}_{label}",
                'steps': steps,
            }
    manifest = {
        'chain': chain,
        'mode': mode,
        'encoder_mask': encoder_mask,
        'seed': seed,
        'repair': repair,
        'stage_steps': stage_steps,
        'first_stage_steps': first_stage_steps,
        'lr_peak_scale': lr_peak_scale,
        'warmup_pct': warmup_pct,
        'validation_event_ids': reference,
        'levels': [{k: v for k, v in level.items() if k != 'validation_event_ids'} for level in levels],
        'first_stage_checkpoint': external,
        'stages': [
            {**stage, 'plan': str(stage['plan']) if stage['plan'] else None, 'out': str(stage['out'])}
            for stage in stages
        ],
        'controls': {
            level: {
                label: {**item, 'plan': str(item['plan']) if item['plan'] else None, 'out': str(item['out'])}
                for label, item in items.items()
            }
            for level, items in controls.items()
        },
    }
    path = chain_dir / 'chain.json'
    text = json.dumps(manifest, indent=2) + '\n'
    if path.exists() and path.read_text() != text:
        # Extending a chain with further levels keeps every earlier stage plan byte-identical
        # (their plans are immutable above); anything else needs a new chain name.
        existing = json.loads(path.read_text())
        if existing['stages'] != manifest['stages'][: len(existing['stages'])]:
            raise ValueError(f'{path} exists with different stages; regenerate under a new chain name.')
    path.write_text(text)
    return path, written


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--chain', required=True, help='Chain name, e.g. window512_s42.')
    parser.add_argument(
        '--levels', nargs='+', required=True, help='level:cache.json in curriculum order, e.g. pu0:... pu5:...'
    )
    parser.add_argument('--mode', choices=['vanilla', 'hybrid'], required=True)
    parser.add_argument(
        '--encoder-mask', default=None, help='JSON, e.g. \'{"kind": "window", "size": 512}\'; omit for the plain plan.'
    )
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--stage-steps', type=int, default=10000)
    parser.add_argument('--first-stage-steps', type=int, default=30000)
    parser.add_argument('--lr-peak-scale', type=float, default=0.33)
    parser.add_argument('--warmup-pct', type=float, default=0.1)
    parser.add_argument(
        '--repair', default=json.dumps(DEFAULT_REPAIR), help='JSON repair block copied into every plan.'
    )
    parser.add_argument('--root', type=Path, default=ROOT / 'runs/curriculum-v1')
    parser.add_argument(
        '--first-stage-checkpoint',
        type=Path,
        help='Completed checkpoint.pt of an existing run of the same recipe to reuse as the first stage.',
    )
    args = parser.parse_args()
    encoder_mask = json.loads(args.encoder_mask) if args.encoder_mask else None
    if encoder_mask is not None:
        from ml_tracking.experiments.colliderml.paper_model import encoder_mask_arguments

        encoder_mask_arguments(encoder_mask, args.mode)
    levels = [level_record(*parse_level(text)) for text in args.levels]
    path, written = write_chain(
        args.root,
        args.chain,
        levels,
        args.mode,
        encoder_mask,
        args.seed,
        args.stage_steps,
        args.first_stage_steps,
        args.lr_peak_scale,
        args.warmup_pct,
        json.loads(args.repair),
        first_stage_checkpoint=args.first_stage_checkpoint,
    )
    for item in written:
        print(item)
    print(path)


if __name__ == '__main__':
    main()
