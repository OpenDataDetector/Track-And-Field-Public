"""Attribute the GPU-hours of the PU0 emulations and of the default models into paper/results/emulation-gpuh/.

Port of $SCRATCH/scratch/gpuh (scan_logs.py, lanes_index.py, targets.py, metrics_wall.py,
attribute.py, summarise.py, table.py; WORKINGS.txt). Reads, on NERSC, the GPU ledger gpu_budget.json of the pilot run
root, every run log under runs/**/logs/, every lanes file, and metrics.jsonl / training_state.json / HOLD of the
target runs. Nothing is run on a GPU.

Method, per ledger job with charge C (A100 GPU-hours), G GPUs and Slurm id J:
1. Carriers are the run logs whose file name carries J (train-<ts>-<J>.log, t1k-*, wg-*), plus end-of-lane
   infer-*.log files without an id that start within 10 minutes after a train log of J in the same run ends.
2. Each carrier gets the weight wall / share: wall from the time stamp in the file name to the file's mtime
   (untimestamped inference logs: 10 minutes), share the number of lanes on the same GPU in the lanes file that names
   the run (1 if unknown; always 1 for G = 1, where the wall already shares the GPU).
3. G = 1, or a lanes job that carried no PU200 run: the charge is split in proportion to the weights ("normalised").
   Slot jobs that also carried PU200 runs (pl-I1-, pl-W-, pl-P2-, pl-SI-, pl-T-, ngr-, hsc-, spikefix-slot): a run gets
   its weight times one GPU ("marginal"); the same wall with share 1 is kept as an upper bound.
4. Charged jobs with no carrier log are listed as unresolved. Five small ones (0.96 GPU-h) are added by hand from
   their commands (MANUAL below).
Rows group runs by name; the stage of a run comes from its name (screen: dev seeds 9xx, learning-rate and setting
screens; final: seeds 10xx, or 20xx for the post-lock runs; smoke and timing runs count as screen).

Writes table.json (per row: screen, final, inference, total, marginal part, upper bound, configurations, runs, flags),
runs.csv (one line per attributed run), paper.json (the rounded numbers of tab:emulation_scope and its caption, and
the VanillaMF and dynamic-query MaskFormer cells with the earlier PU0 runs of these models) and
SHA256SUMS.

    python paper/collect_emulation_gpuh.py [--run-root R] [--until 2026-11-29T14:15:00Z] [--output DIR]
"""

import argparse
import collections
import csv
import datetime as dt
import glob
import hashlib
import json
import os
import re
from pathlib import Path
from zoneinfo import ZoneInfo

RUN_ROOT = Path(os.path.expandvars('$RUN_ROOT'))
OUTPUT = Path(__file__).resolve().parent / 'results/emulation-gpuh'
# State of the original accounting (2026-11-29, 06:08 to 06:17 Pacific): ledger jobs reserved later and logs started
# later are left out, and log end times are capped here.
UNTIL = '2026-11-29T14:15:00Z'
LOG_TZ = ZoneInfo('America/Los_Angeles')  # file-name time stamps of the run logs
PRUNE = {'checkpoints', 'validation', 'validation128', 'eval', 'predictions', 'wandb', '__pycache__', 'source', 'code'}
LANES_PATTERNS = ['runs/*/lanes/*', 'runs/*/*/lanes*', 'runs/*/lanes*.txt', 'runs/*/slots/*lanes*', 'runs/*/*/*/lanes*']
STUDIES = [
    (
        'ablation-appendix',
        r'^(smoke_)?(le[123]_|ref_|lsh_|ab_default|smoke_le1ref|smoke_w\d+b?ref_default|cal_default|'
        r'mixtest_ab_default|time\d_w2ref_default)',
    ),
    ('post-lock', r'^pl_(eg|fg|va|v6)_pu0'),
    ('pu0-round1b', r'^probe_'),
    ('pu0-baselines', r'.'),
]
SLOT_JOB = re.compile(r'pl-(I1|W|P2|SI|T)-|ngr-|hsc-|spikefix-slot')
EXCLUDED = re.compile(r'(faithful|alphahits|_aht|_hf_|_ef_|_of_)')  # faithful / code-alphahits work
AP = 'ablation-appendix/runs/'
GROUPS = [  # (row, study prefix, run-name pattern)
    ('TrackFormers-inspired token', AP, r'^(smoke_)?le[23]_tok_'),
    ('Refiner', AP, r'^(smoke_)?ref_'),
    ('HEPTv2-inspired box', AP, r'^(smoke_)?le[13]_hv2_'),
    ('HEPTv2 LSH', AP, r'^(smoke_)?lsh_'),
    ('EGT-inspired', AP, r'^(smoke_)?le1_egt_'),
    ('edge classification', AP, r'^(smoke_)?le[23]_edge_'),
    ('object condensation', AP, r'^(smoke_)?le[23]_oc_'),
    ('MaskFormer 2411 (appendix)', AP, r'^(smoke_)?le1_va2411'),
    ('MaskFormer 2606 (appendix)', AP, r'^(smoke_)?(le1_v62606|le3_v6_)'),
    (
        'EdgeGeo default (appendix)',
        AP,
        r'^(ab_default_eg_|smoke_ab_default_eg|smoke_le1ref_default_eg|'
        r'smoke_w\d+b?ref_default_eg|cal_default_eg|mixtest_ab_default_eg|'
        r'time\d_w2ref_default_eg)',
    ),
    (
        'FlexGeo default (appendix)',
        AP,
        r'^(ab_default_flex_fg|smoke_ab_default_flex_fg|smoke_le1ref_default_flex_fg|'
        r'smoke_w\d+b?ref_default_flex_fg)',
    ),
    ('EdgeGeo default_repeat (appendix arm)', AP, r'^(smoke_)?ab_default_repeat_eg'),
    ('EdgeGeo post-lock PU0', 'post-lock/runs/', r'^pl_eg_pu0'),
    ('FlexGeo post-lock PU0', 'post-lock/runs/', r'^pl_fg_pu0'),
    ('2411 post-lock PU0', 'post-lock/runs/', r'^pl_va_pu0'),
    ('2606 post-lock PU0', 'post-lock/runs/', r'^pl_v6_pu0'),
    ('EdgeGeo round1b LR probe', 'pu0-round1b/runs/', r'^probe_edgegeo'),
    ('FlexGeo round1b LR probe', 'pu0-round1b/runs/', r'^probe_flexgeo'),
    ('vanilla round1b LR probe', 'pu0-round1b/runs/', r'^probe_vanilla'),
    ('EdgeGeo pu0-baselines', 'pu0-baselines/runs/', r'^(pu0_edgegeo|smoke_edgegeo)'),
    ('FlexGeo pu0-baselines', 'pu0-baselines/runs/', r'^(pu0_flexgeo|smoke_flexgeo)'),
    ('vanilla pu0-baselines', 'pu0-baselines/runs/', r'^(pu0_vanilla|smoke_vanilla)'),
]
# Charged GPU jobs without run logs, attributed by hand from their commands (GPU-h added to inference).
MANUAL = {
    'object condensation': ('le2-grid-ocaux (OC readout grid)', 0.55),
    'TrackFormers-inspired token': ('le3-overfit', 0.14),
    'HEPTv2 LSH': ('lsh-smoke, first try', 0.02),
    'Refiner': ('ref-grid', 0.10),
}
SI_SPLIT = (
    'le2-grid-si (writer grid of the three decoder-free rows)',
    0.15,
    ('TrackFormers-inspired token', 'edge classification', 'object condensation'),
)
# Paper numbers: tab:emulation_scope row -> table row; caption sums.
PAPER_ROWS = [
    ('TrackFormers-inspired', 'TrackFormers-inspired token'),
    ('HEPTv2-inspired', 'HEPTv2-inspired box'),
    ('EGT-inspired', 'EGT-inspired'),
    ('Edge classification', 'edge classification'),
    ('Object condensation', 'object condensation'),
    ('Default MaskFormer', 'MaskFormer 2411 (appendix)'),
    ('Dynamic-query MaskFormer', 'MaskFormer 2606 (appendix)'),
]
# Caption: post-lock learning-rate qualification and paper seeds (with their 120k extensions) of the two MaskFormers,
# and the PU0 tuning of the EdgeGeo and FlexGeo defaults before the appendix (round-1b learning-rate probe,
# pu0-baselines budget trunks and branches, post-lock learning-rate qualification, AdamW screen and 30k branches;
# not the variance-planning runs s903 to s910, not the paper seeds, not the enriched-overlay arm).
OUTSIDE = {
    'Default MaskFormer': [('2411 post-lock PU0', None)],
    'Dynamic-query MaskFormer': [('2606 post-lock PU0', None)],
}
# GPU-h cells of the VanillaMF and dynamic-query MaskFormer rows: the appendix row plus every earlier run of the same
# model at PU0 (same architecture, PU0 cache). VanillaMF: the post-lock learning-rate qualification, seeds s2001 to
# s2003 and their 120k extensions (plans equal to the appendix seeds up to seed, lr_scale and length), the
# pu0-baselines trunks with 30k, 60k and 100k branches, and the round-1b learning-rate probe (the last two on the
# recipe before the lock). Dynamic-query MaskFormer: the post-lock learning-rate qualification, seeds s2001 to s2003
# and their 120k extensions (plans equal to the tuned appendix row up to seed, lr_scale, length and the first-hit
# threshold, 0.3 there). It has no pu0-baselines or round-1b runs.
WITH_EARLIER = {
    'Default MaskFormer': [
        ('2411 post-lock PU0', None),
        ('vanilla pu0-baselines', None),
        ('vanilla round1b LR probe', None),
    ],
    'Dynamic-query MaskFormer': [('2606 post-lock PU0', None)],
}
TUNING_STAGES = ('LR qualification', 'AdamW screen', 'budget 30k branches')
TUNING = {
    'EdgeGeo': [
        ('EdgeGeo round1b LR probe', None),
        ('EdgeGeo pu0-baselines', None),
        ('EdgeGeo post-lock PU0', TUNING_STAGES),
    ],
    'FlexGeo': [
        ('FlexGeo round1b LR probe', None),
        ('FlexGeo pu0-baselines', None),
        ('FlexGeo post-lock PU0', TUNING_STAGES),
    ],
}


def utc(text):
    return dt.datetime.fromisoformat(text.replace('Z', '+00:00')).timestamp()


def scan_logs(root, until):
    pat_id, pat_ts = re.compile(r'-(\d{7,9})\.log$'), re.compile(r'(20[23]\d{5}-\d{6})')
    out = []
    for d, dirs, files in os.walk(root / 'runs'):
        dirs[:] = [x for x in dirs if x not in PRUNE and not x.startswith('code-')]
        if os.path.basename(d) != 'logs':
            continue
        run = os.path.relpath(os.path.dirname(d), root / 'runs')
        for f in files:
            if not f.endswith('.log'):
                continue
            m, t = pat_id.search(f), pat_ts.search(f)
            mtime = os.stat(os.path.join(d, f)).st_mtime
            start = None
            if t:
                try:
                    start = dt.datetime.strptime(t.group(1), '%Y%m%d-%H%M%S').replace(tzinfo=LOG_TZ).timestamp()
                except ValueError:
                    start = None
            if (start if start is not None else mtime) > until:
                continue
            out.append(
                dict(
                    run=run,
                    file=f,
                    kind=f.split('-')[0],
                    slurm=m.group(1) if m else None,
                    start=start,
                    end=min(mtime, until),
                )
            )
    return out


def lanes_index(root):
    files = set()
    for pat in LANES_PATTERNS:
        files.update(glob.glob(str(root / pat)))
    idx, content = collections.defaultdict(list), {}
    for f in sorted(files):
        if os.path.isdir(f):
            continue
        try:
            lines = Path(f).read_text(errors='replace').splitlines()
        except OSError:
            continue
        lanes = []
        for ln in lines:
            ln = ln.strip()
            if not ln or ln.startswith('#'):
                continue
            p = ln.split()
            if len(p) >= 3 and p[0].isdigit() and p[1].isdigit():
                lanes.append((int(p[0]), int(p[1]), [os.path.basename(e.split('@')[0]) for e in p[2:]]))
        if not lanes:
            continue
        share = collections.Counter((n, g) for n, g, _ in lanes)
        rel = os.path.relpath(f, root)
        content[rel] = [n for _, _, ns in lanes for n in ns]
        for n, g, names in lanes:
            for nm in names:
                idx[nm].append(dict(file=rel, share=share[(n, g)]))
    return idx, content


def run_states(root):
    """Last update, state and HOLD of every target run (flags only; not used in the GPU-hours)."""
    out = {}
    for study, rx in STUDIES:
        for n in sorted(os.listdir(root / 'runs' / study / 'runs')):
            if not re.search(rx, n):
                continue
            run = f'{study}/runs/{n}'
            d = root / 'runs' / run
            steps = 0
            if (d / 'metrics.jsonl').exists():
                for ln in (d / 'metrics.jsonl').read_text(errors='replace').splitlines():
                    try:
                        steps = max(steps, json.loads(ln).get('step', 0))
                    except (ValueError, AttributeError):
                        continue
            try:
                state = json.loads((d / 'training_state.json').read_text()).get('state')
            except (OSError, ValueError):
                state = None
            out[run] = dict(last_step=steps, state=state, hold=(d / 'HOLD').exists())
    return out


def attribute(root, ledger, logs, lidx, lfiles, until):
    by_run = collections.defaultdict(list)
    for L in logs:
        by_run[L['run']].append(L)
    for ls in by_run.values():  # attach untimestamped-id infer-*.log to the preceding train log of the same run
        trains = sorted([x for x in ls if x['slurm'] and x['kind'] == 'train' and x['start']], key=lambda x: x['end'])
        for x in ls:
            if x['slurm'] is None and x['kind'] == 'infer' and x['start']:
                prev = [t for t in trains if x['start'] - 6 * 3600 <= t['end'] <= x['start'] + 600]
                if prev:
                    x['slurm'] = prev[-1]['slurm']
    by_slurm = collections.defaultdict(list)
    for L in logs:
        if L['slurm']:
            by_slurm[L['slurm']].append(L)

    def share_of(name, cmdtext):
        ents = lidx.get(name, [])
        for e in ents:
            if os.path.basename(e['file']) in cmdtext:
                return e['share']
        return max([e['share'] for e in ents], default=1)

    runs = collections.defaultdict(lambda: collections.defaultdict(float))
    unresolved = []
    for j in ledger:
        if utc(j['reserved_at_utc']) > until:
            continue
        C = j.get('charged_gpu_hours') or 0.0
        jid = str(j.get('job_id') or '')
        cmdtext = json.dumps(j.get('command'))
        carriers = by_slurm.get(jid, []) if jid else []
        G = j.get('gpus', 1)
        if not carriers:
            if C > 0:
                unresolved.append(dict(id=j['id'], name=j['name'], gpu_hours=C, slurm=jid))
            continue
        per = collections.defaultdict(lambda: [0.0, 0.0, 0.0])  # run -> [train weight, infer weight, raw wall]
        pu200 = False
        for L in carriers:
            wall = max(0.0, L['end'] - L['start']) if L['start'] else 600.0
            name = os.path.basename(L['run'])
            pu200 |= 'pu200' in L['run']
            sh = 1 if G == 1 else share_of(name, cmdtext)
            per[L['run']][0 if L['kind'] == 'train' else 1] += wall / sh
            per[L['run']][2] += wall
        mode = 'normalised' if (G == 1 or not (pu200 or SLOT_JOB.match(j['name']))) else 'marginal'
        tot = sum(a + b for a, b, _ in per.values())
        for run, (tw, iw, raw) in per.items():
            r = runs[run]
            if mode == 'normalised':
                k = C / tot if tot > 0 else 0
                r['train'] += tw * k
                r['infer'] += iw * k
            else:
                r['train_marginal'] += tw / 3600
                r['infer_marginal'] += iw / 3600
                r['marginal_upper'] += raw / 3600
            r['equal'] += C / len(per)
            r['jobs'] += 1
    return runs, unresolved


def stage(row, name):
    if re.match(r'(smoke|time\d|mixtest|cal_)', name):
        return 'smoke/timing'
    if 'post-lock' in row:
        if 'x120k' in name:
            return 'paper seeds x120k ext'
        if re.search(r'_s200\d$', name):
            return 'paper seeds 60k'
        if 'adamw' in name:
            return 'AdamW screen'
        if 'enriched' in name:
            return 'enriched overlay'
        if 'b30k' in name:
            return 'budget 30k branches'
        if re.search(r'_(lr05|lr1|lr2)?_?s90[12]$', name) or re.search(r'pu0_s90[12]$', name):
            return 'LR qualification'
        return 'variance planning (s903-910)'
    if 'round1b' in row:
        return 'LR probe'
    if 'pu0-baselines' in row:
        return 'budget trunk/branches'
    if re.search(r'_s9\d\d$', name):
        return 'screen (dev seed 9xx)'
    if re.search(r'_s1\d\d\d$', name):
        return 'final seeds (10xx)'
    return 'other'


def tabulate(runs, states):
    rows, table = [], []
    for row, pre, rx in GROUPS:
        T = collections.defaultdict(float)
        cfg_s, cfg_f, nrun, flags = set(), set(), collections.Counter(), []
        for run, v in sorted(runs.items()):
            if not run.startswith(pre):
                continue
            name = run[len(pre) :]
            if not re.search(rx, name) or EXCLUDED.search(name):
                continue
            tr = v['train'] + v['train_marginal']
            inf = v['infer'] + v['infer_marginal']
            mg = v['train_marginal'] + v['infer_marginal']
            smoke = bool(re.match(r'(smoke|time\d|mixtest|cal_)', name))
            final = (
                bool(re.search(r'_s(1\d\d\d|200\d)(_x120k)?$', name))
                or row.startswith(('EdgeGeo default', 'FlexGeo default'))
            ) and not smoke
            cfg = re.sub(r'_s\d+(_x120k|_b30k)?$', lambda m: m.group(1) or '', name)
            T['final' if final else 'screen'] += tr
            T['infer'] += inf
            T['marginal'] += mg
            T['marginal_upper'] += v['marginal_upper']
            if not smoke:
                (cfg_f if final else cfg_s).add(cfg)
            nrun['smoke' if smoke else 'final' if final else 'screen'] += 1
            st = states.get(run) or {}
            if st.get('state') not in (None, 'complete') or st.get('hold'):
                flags.append(f"{name}:{st.get('state')}{'+HOLD' if st.get('hold') else ''}@{st.get('last_step')}")
            rows.append(
                dict(
                    row=row,
                    stage=stage(row, name),
                    run=name,
                    train=tr,
                    infer=inf,
                    marginal=mg,
                    marginal_upper=v['marginal_upper'],
                    equal_split=v['equal'],
                    jobs=int(v['jobs']),
                )
            )
        manual = []
        if row in MANUAL:
            T['infer'] += MANUAL[row][1]
            manual.append(list(MANUAL[row]))
        if row in SI_SPLIT[2]:
            T['infer'] += SI_SPLIT[1] / len(SI_SPLIT[2])
            manual.append([SI_SPLIT[0], SI_SPLIT[1] / len(SI_SPLIT[2])])
        table.append(
            dict(
                row=row,
                screen=T['screen'],
                final=T['final'],
                infer=T['infer'],
                total=T['screen'] + T['final'] + T['infer'],
                marginal=T['marginal'],
                marginal_if_unshared=T['marginal_upper'],
                configs=len(cfg_s | cfg_f),
                cfg_screen=sorted(cfg_s),
                cfg_final=sorted(cfg_f),
                runs=dict(nrun),
                flags=flags,
                manual=manual,
            )
        )
    return table, rows


def round10(x):
    return int(round(x / 10.0) * 10)


def paper_numbers(table, rows):
    """The numbers of tab:emulation_scope (GPU-h column) and of its caption, unrounded and to the nearest 10."""
    total = {t['row']: t['total'] for t in table}

    def summed(parts):
        return sum(
            r['train'] + r['infer']
            for r in rows
            for row, stages in parts
            if r['row'] == row and (stages is None or r['stage'] in stages)
        )

    emulations = {label: total[row] for label, row in PAPER_ROWS}
    outside = {label: summed(parts) for label, parts in OUTSIDE.items()}
    tuning = {label: summed(parts) for label, parts in TUNING.items()}
    earlier = {label: emulations[label] + summed(parts) for label, parts in WITH_EARLIER.items()}
    return {
        'emulation_gpu_hours': {k: {'value': v, 'rounded': round10(v)} for k, v in emulations.items()},
        'maskformer_outside_study': {k: {'value': v, 'rounded': round10(v)} for k, v in outside.items()},
        'default_pu0_tuning_before_study': {k: {'value': v, 'rounded': round10(v)} for k, v in tuning.items()},
        'emulation_with_earlier_pu0_runs': {k: {'value': v, 'rounded': round10(v)} for k, v in earlier.items()},
        'definitions': {
            'emulation_gpu_hours': 'screens (with smokes), learning-rate tests and final seeds of the appendix, plus '
            'their inference; table.json row named in rows',
            'maskformer_outside_study': 'post-lock PU0 learning-rate qualification and paper seeds s2001 to s2003 '
            'with their 120k extensions',
            'default_pu0_tuning_before_study': 'round-1b learning-rate probe, pu0-baselines budget trunks and '
            'branches, post-lock learning-rate qualification, AdamW screen and '
            '30k branches; not the variance-planning runs, the paper seeds or the '
            'enriched-overlay arm',
            'emulation_with_earlier_pu0_runs': 'the emulation_gpu_hours row plus every earlier run of the same model '
            'at PU0: post-lock learning-rate qualification, seeds s2001 to s2003 '
            'and their 120k extensions and, for the default MaskFormer, '
            'pu0-baselines trunks and branches and the round-1b learning-rate '
            'probe',
            'with_earlier': {k: [p[0] for p in v] for k, v in WITH_EARLIER.items()},
            'rows': dict(PAPER_ROWS),
            'outside': {k: [p[0] for p in v] for k, v in OUTSIDE.items()},
            'tuning': {k: [[p[0], p[1]] for p in v] for k, v in TUNING.items()},
        },
    }


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--run-root', type=Path, default=RUN_ROOT)
    parser.add_argument('--until', default=UNTIL, help='UTC cut-off for ledger jobs and logs (ISO 8601)')
    parser.add_argument('--output', type=Path, default=OUTPUT)
    args = parser.parse_args()
    root, until = args.run_root, utc(args.until)
    ledger = json.loads((root / 'gpu_budget.json').read_text())['jobs']
    logs = scan_logs(root, until)
    lidx, lfiles = lanes_index(root)
    runs, unresolved = attribute(root, ledger, logs, lidx, lfiles, until)
    states = run_states(root)
    table, rows = tabulate(runs, states)
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    rx = re.compile(r'(^|-)(le[123]|lsh|ref|apx)[-_]')
    meta = {
        'run_root': str(root),
        'until_utc': args.until,
        'ledger_jobs': len(ledger),
        'ledger_sha256': sha256(root / 'gpu_budget.json'),
        'logs_scanned': len(logs),
        'unresolved_appendix_jobs': [u for u in unresolved if rx.search(u['name'])],
    }
    (out / 'table.json').write_text(json.dumps({'meta': meta, 'rows': table}, indent=1) + '\n')
    with open(out / 'runs.csv', 'w', newline='') as stream:
        fields = ['row', 'stage', 'run', 'train', 'infer', 'marginal', 'marginal_upper', 'equal_split', 'jobs']
        w = csv.DictWriter(stream, fieldnames=fields, lineterminator='\n')
        w.writeheader()
        for r in rows:
            w.writerow({k: f'{v:.6f}' if isinstance(v, float) else v for k, v in r.items()})
    (out / 'paper.json').write_text(json.dumps(paper_numbers(table, rows), indent=1) + '\n')
    files = ['paper.json', 'runs.csv', 'table.json']
    (out / 'SHA256SUMS').write_text(''.join(f'{sha256(out / f)}  {f}\n' for f in files))
    for t in table:
        print(
            f"{t['row'][:38]:38s} screen {t['screen']:7.2f} final {t['final']:7.2f} infer {t['infer']:5.2f} "
            f"total {t['total']:7.2f} (~{round10(t['total'])})",
            flush=True,
        )


if __name__ == '__main__':
    main()
