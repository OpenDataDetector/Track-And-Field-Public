"""Run task.py lines from a task file with <slots> concurrent tasks until none is left or the deadline (no new task
starts later than <stop after seconds>). mkdir claims under OUT/claims; a claim whose Slurm job is gone is taken over.
python worker.py <task file> <slots> <stop after seconds>"""
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

OUT = Path(os.path.expandvars('$SCRATCH/scratch/sprint_1204/calib_rescore'))
HERE = Path(__file__).resolve().parent
PY = '$RUN_ROOT/envs/eval485/bin/python'
TC = '$SCRATCH/scratch/sprint_1202/rescore/repo/packages/tracking_core/src'
JOB = os.environ.get('SLURM_JOB_ID', 'nojob')
NODE = os.uname().nodename
lock = threading.Lock()
_alive = {}


def key(a):
    return f'{a[0]}__{a[4]}__o{a[2]}_m{a[3]}_c{a[5]}'


def done(a):
    return (OUT/'counts'/a[0]/a[4]/f'o{a[2]}_m{a[3]}_c{a[5]}.json').exists()


def alive(job):
    if job == JOB:
        return True
    c = _alive.get(job)
    if c and time.time() - c[1] < 120:
        return c[0]
    out = subprocess.run(['squeue', '-h', '-j', job, '-o', '%T'], capture_output=True, text=True).stdout.strip()
    state = out in ('RUNNING', 'PENDING', 'CONFIGURING', 'COMPLETING')
    _alive[job] = (state, time.time())
    return state


def claim(a):
    path = OUT/'claims'/key(a)
    with lock:
        for _ in range(2):
            try:
                path.mkdir(parents=True)
                (path/'owner').write_text(f'{JOB} {NODE}\n')
                return True
            except FileExistsError:
                try:
                    owner = (path/'owner').read_text().split()[0]
                except (FileNotFoundError, IndexError):
                    return False
                if alive(owner):
                    return False
                (path/'owner').unlink(missing_ok=True)
                try:
                    path.rmdir()
                except OSError:
                    return False
    return False


def ready(a):
    """Inputs present: the shared-scan tag's inference.json, or all 400 GNN label files of the point."""
    if a[1].startswith('tag:'):
        return (Path(os.path.expandvars('$SCRATCH/calib84k_shared/infer'))/a[1][4:]/'inference.json').exists()
    if a[1].startswith('gnn:'):
        d = OUT/'gnn_labels'/a[1][4:]
        return d.is_dir() and sum(1 for f in d.iterdir() if f.name.endswith('.npz') and '.tmp' not in f.name) >= 400
    return True


def failed_twice(a):
    f = OUT/'logs'/'FAILED'
    return f.exists() and f.read_text().split().count(key(a)) >= 2


def slot(tasks, deadline, n):
    while time.time() < deadline:
        todo = [a for a in tasks if not done(a) and not failed_twice(a)]
        if not todo:
            return
        todo = [a for a in todo if ready(a)]
        ran = False
        for a in todo:
            if time.time() > deadline:
                return
            if done(a) or not claim(a):
                continue
            ran = True
            start = time.time()
            log = OUT/'logs'/'tasks'/f'{key(a)}.log'
            log.parent.mkdir(parents=True, exist_ok=True)
            with open(log, 'a') as stream:
                code = subprocess.run([PY, str(HERE/'task.py'), *a], env=dict(os.environ, PYTHONPATH=TC),
                                      stdout=stream, stderr=subprocess.STDOUT, cwd='/tmp').returncode
            print(f'{time.strftime("%H:%M:%S")} slot {n} {key(a)} exit {code} {time.time()-start:.0f}s', flush=True)
            if code != 0:
                c = OUT/'claims'/key(a)
                (c/'owner').unlink(missing_ok=True)
                c.rmdir()
                with (OUT/'logs'/'FAILED').open('a') as f:
                    f.write(f'{key(a)} {JOB} {code}\n')
        if not ran:
            time.sleep(30)


def main():
    tasks = [ln.split() for ln in Path(sys.argv[1]).read_text().splitlines() if ln.strip() and ln[0] != '#']
    slots, deadline = int(sys.argv[2]), time.time() + float(sys.argv[3])
    print(f'worker {JOB} {NODE}: {len(tasks)} tasks, {sum(not done(t) for t in tasks)} open, {slots} slots', flush=True)
    threads = [threading.Thread(target=slot, args=(tasks, deadline, n)) for n in range(slots)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    print(f'worker {JOB} {NODE} finished; open {sum(not done(t) for t in tasks)}', flush=True)


if __name__ == '__main__':
    main()
