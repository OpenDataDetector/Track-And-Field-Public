"""Four isolated fresh-training workers inside one fully accounted GPU allocation."""

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from .. import process


def visible_devices(value):
    devices = value.split(',')
    if len(devices) != 4 or any(not device for device in devices) or len(set(devices)) != 4:
        raise ValueError('Require four distinct explicitly visible allocated GPUs.')
    return devices


def resume_decision(directory, allocation, horizon):
    checkpoint = directory / 'checkpoint.pt'
    if allocation == 0:
        if checkpoint.exists() or (directory / 'training_state.json').exists():
            raise ValueError('Fresh allocation must not overwrite previous training.')
        return 'fresh'
    status = json.loads((directory / 'training_state.json').read_text())
    if status['total_steps'] != horizon or not checkpoint.exists():
        raise ValueError('Missing checkpoint or mismatched training horizon.')
    if status['state'] == 'complete' and status['step'] == horizon:
        return 'complete'
    if status['state'] == 'paused' and 0 < status['step'] < horizon:
        return 'resume'
    raise ValueError('Only a clean saved pause permits continuation.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--plans', type=Path, nargs=4)
    mode.add_argument('--worker-plan', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--allocation', type=int, required=True)
    parser.add_argument('--max-wall-seconds', type=int, default=10200)
    args = parser.parse_args()
    if not os.environ.get('SLURM_JOB_ID'):
        raise ValueError('Use the GPU budget runner.')
    if args.worker_plan:
        plan = json.loads(args.worker_plan.read_text())
        decision = resume_decision(args.out, args.allocation, plan['steps'])
        if decision == 'complete':
            return
        if decision == 'fresh':
            subprocess.run(
                process.python('train.smoke', '--configs', args.worker_plan, '--out', args.out / 'fresh-smoke.json'),
                check=True,
            )
        command = process.python(
            'train.fresh', '--config', args.worker_plan, '--out', args.out, '--max-wall-seconds', args.max_wall_seconds
        )
        if decision == 'resume':
            command += ['--resume', str(args.out / 'checkpoint.pt')]
        os.execv(sys.executable, command)
    devices = visible_devices(os.environ.get('CUDA_VISIBLE_DEVICES', ''))
    plans = [json.loads(path.read_text()) for path in args.plans]
    if len({plan['name'] for plan in plans}) != 4:
        raise ValueError('Duplicate trial names.')
    # The login controller and central budget ledger already own this output.
    # CFS compute-node flock returns errno524; do not use a second flock here.
    logs = args.out / 'allocations'
    logs.mkdir(exist_ok=True)
    report = {
        'job_id': os.environ['SLURM_JOB_ID'],
        'allocated_gpus': 4,
        'allocation': args.allocation,
        'all_allocated_idle_or_failed_time_counts': True,
        'workers': [],
    }
    running = []
    try:
        for device, path, plan in zip(devices, args.plans, plans, strict=True):
            directory = args.out / plan['name']
            directory.mkdir(exist_ok=True)
            decision = resume_decision(directory, args.allocation, plan['steps'])
            row = {'name': plan['name'], 'device': device, 'decision': decision}
            report['workers'].append(row)
            if decision == 'complete':
                row['returncode'] = 0
                continue
            command = [
                sys.executable,
                '-m',
                __spec__.name,
                '--worker-plan',
                str(path),
                '--out',
                str(directory),
                '--allocation',
                str(args.allocation),
                '--max-wall-seconds',
                str(args.max_wall_seconds),
            ]
            log = (logs / f"node{args.allocation}-{plan['name']}.log").open('w')
            worker = subprocess.Popen(
                command,
                stdout=log,
                stderr=subprocess.STDOUT,
                env=dict(
                    os.environ, CUDA_VISIBLE_DEVICES=device, TORCHINDUCTOR_COMPILE_THREADS='1', OMP_NUM_THREADS='4'
                ),
            )
            row.update(pid=worker.pid, command=command)
            running.append((worker, log, row))
        while True:
            for worker, _, row in running:
                if worker.poll() is not None:
                    row['returncode'] = worker.returncode
            temporary = logs / f'node{args.allocation}.tmp'
            temporary.write_text(json.dumps(report, indent=2) + '\n')
            temporary.replace(logs / f'node{args.allocation}.json')
            if all(worker.poll() is not None for worker, _, _ in running):
                break
            time.sleep(10)
        if any(row['returncode'] for row in report['workers']):
            raise RuntimeError('A worker failed; retain all checkpoints for review.')
    finally:
        for worker, log, _ in running:
            if worker.poll() is None:
                worker.terminate()
                worker.wait(timeout=30)
            log.close()


if __name__ == '__main__':
    main()
