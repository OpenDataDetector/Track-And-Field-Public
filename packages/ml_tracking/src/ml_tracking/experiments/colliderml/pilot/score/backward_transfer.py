"""Backward-transfer predictions of one curriculum stage on its own and every earlier level.

For each level (the stage's own `cache`/`raw_validation` plus the plan's
`curriculum.earlier_levels`), the first `--events` validation events of the
level's filtered cache are run through the model and written through the
canonical prediction writer at object 0.3 / mask 0.5 (the training probe's
operating point). Writes <out>/backward-transfer/<level>/{object-0.3/, summary.json}
(events, raw truth directory, inference time) and <out>/backward_transfer.json.
No metric is computed here: score each object-0.3/ directory with the common ACTS
evaluator, e.g. `mltr-evaluate --predictions <dir> --combined --raw <raw_validation>
--events 128 --working-points --out <dir>` in the eval env.

train/curriculum.py calls score_stage in-process after the stage completes.
This CLI is the fallback for a deferred run and for fresh stages/controls,
which train/fresh.py never covers:

  mltr-local --out <job dir> --phase eval --minutes 30 -- env TORCHINDUCTOR_COMPILE_THREADS=1 \\
      python -m ml_tracking.experiments.colliderml.pilot.score.backward_transfer --plan <plan.json> --out <stage out>
"""

import argparse
import hashlib
import json
import os
import time
from datetime import UTC, datetime
from pathlib import Path

import torch
from tracking_core.schema import RunMeta

from ml_tracking.experiments.colliderml.prediction_writer import CanonicalPredictionWriter

from ..infer.checkpoint import load_model
from ..train.loop import move

OBJECT_THRESHOLD, MASK_THRESHOLD = 0.3, 0.5


def plan_levels(plan):
    """Earlier levels first, then the stage's own level; a fresh plan lists only itself."""
    own = plan.get('level') or f"pu{plan['pileup_collisions']}"
    earlier = plan.get('curriculum', {}).get('earlier_levels', [])
    levels = [
        {'level': item['level'], 'cache': item['cache'], 'raw_validation': item['raw_validation']} for item in earlier
    ]
    levels.append({'level': own, 'cache': plan['cache'], 'raw_validation': plan['raw_validation']})
    if len({item['level'] for item in levels}) != len(levels):
        raise ValueError('Backward-transfer levels must be distinct.')
    return levels


def write_level(model, level, out_dir, events, device, run_id, implementation='ml_tracking:tracker'):
    cache = json.loads(Path(level['cache']).read_text())
    entries = cache['splits']['validation'][:events]
    if len(entries) != events:
        raise ValueError(f"{level['level']} cache has fewer than {events} validation events.")
    event_ids = [int(entry['event_id']) for entry in entries]
    writer = CanonicalPredictionWriter(str(out_dir / 'object-0.3'), OBJECT_THRESHOLD, MASK_THRESHOLD)
    tick = time.perf_counter()
    with torch.no_grad():
        for entry in entries:
            inputs, targets = move(torch.load(entry['path'], mmap=True, weights_only=True), device)
            with torch.autocast(device, dtype=torch.bfloat16, enabled=device == 'cuda'):
                outputs = model(inputs)
                writer.add_batch(model.predict({'final': outputs['final']}), (inputs, targets))
            del inputs, targets, outputs
    inference_seconds = time.perf_counter() - tick
    writer.write(
        RunMeta(
            run_id=run_id,
            implementation=implementation,
            config={
                'object_threshold': OBJECT_THRESHOLD,
                'mask_threshold': MASK_THRESHOLD,
                'level': level['level'],
                'cache': str(level['cache']),
                'events': event_ids,
            },
            wrote_at=datetime.now(UTC).isoformat(),
        )
    )
    record = {
        'level': level['level'],
        'cache': str(level['cache']),
        'raw_validation': str(level['raw_validation']),
        'queries': cache['config'].get('queries'),
        'target_vertices': cache['config'].get('target_vertices'),
        'events': event_ids,
        'inference_seconds': inference_seconds,
        'seconds': time.perf_counter() - tick,
        'predictions': str(out_dir / 'object-0.3'),
    }
    (out_dir / 'summary.json').write_text(json.dumps(record, indent=2) + '\n')
    return record


def score_stage(model, plan, out, events=128, device='cuda', provenance=None):
    """Write every level's predictions; levels already holding summary.json are reused (deferred reruns).
    The name is kept for train/curriculum.py, which calls it in-process."""
    out = Path(out)
    levels = plan_levels(plan)
    scope = (
        'Canonical predictions at object 0.3 / mask 0.5, legacy assignment, with the weights at the end of this '
        'stage; earlier levels measure backward transfer. Scored only by the common ACTS evaluator (mltr-evaluate).'
    )
    report = {
        'name': plan['name'],
        'level': levels[-1]['level'],
        'stage_index': plan.get('curriculum', {}).get('stage_index', 0),
        'events_per_level': events,
        'scope': scope,
        'provenance': provenance or {},
        'levels': [],
    }
    for level in levels:
        directory = out / 'backward-transfer' / level['level']
        summary = directory / 'summary.json'
        if summary.exists():
            record = json.loads(summary.read_text())
            if record['events'] != [
                int(entry['event_id'])
                for entry in json.loads(Path(level['cache']).read_text())['splits']['validation'][:events]
            ]:
                raise ValueError(f"Existing {summary} covers different events.")
            record['reused'] = True
        else:
            directory.mkdir(parents=True, exist_ok=True)
            record = write_level(
                model,
                level,
                directory,
                events,
                device,
                f"{plan['name']}-backward-{level['level']}",
                'ml_tracking:' + plan['mode'],
            )
        report['levels'].append(record)
        print(
            json.dumps({'level': level['level'], 'predictions': record['predictions'], 'seconds': record['seconds']}),
            flush=True,
        )
    report['written_at'] = datetime.now(UTC).isoformat()
    temporary = out / 'backward_transfer.tmp'
    temporary.write_text(json.dumps(report, indent=2) + '\n')
    temporary.replace(out / 'backward_transfer.json')
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True, help='Stage output directory holding checkpoint.pt')
    parser.add_argument('--events', type=int, default=128)
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = parser.parse_args()
    if args.device == 'cuda' and not os.environ.get('SLURM_JOB_ID'):
        raise ValueError('A CUDA GPU is required.')
    torch.set_num_threads(4)
    plan = json.loads(args.plan.read_text())
    plan_sha = hashlib.sha256(args.plan.read_bytes()).hexdigest()
    checkpoint = args.out / 'checkpoint.pt'
    training = json.loads((args.out / 'training_state.json').read_text())
    if training['state'] != 'complete' or training['plan_sha256'] != plan_sha:
        raise ValueError('Backward-transfer predictions need the completed stage of exactly this plan.')
    model, config, step = load_model(checkpoint, args.device)
    if config['plan_sha256'] != plan_sha or step != config['steps']:
        raise ValueError('checkpoint.pt is not the completed endpoint of this plan.')
    with checkpoint.open('rb') as stream:
        checksum = hashlib.file_digest(stream, 'sha256').hexdigest()
    score_stage(
        model,
        plan,
        args.out,
        events=args.events,
        device=args.device,
        provenance={
            'plan_sha256': plan_sha,
            'step': step,
            'checkpoint_sha256': checksum,
            'job_id': os.environ.get('SLURM_JOB_ID'),
            'scored_in': 'separate allocation',
        },
    )
    if training.get('backward_transfer') != 'complete':
        training['backward_transfer'] = 'complete'
        (args.out / 'training_state.json').write_text(json.dumps(training) + '\n')


if __name__ == '__main__':
    main()
