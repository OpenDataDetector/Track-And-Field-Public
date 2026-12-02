"""Generate the paper's LaTeX tables and NUMBERS.tsv from the ACTS evaluation summaries on disk, so no number in
the paper is typed by hand. Pre-fit (ACTS proto level) efficiency only, at min 7 measurements; no KF numbers.

Sources: reports/pareto-v1/table.json (built by reports/pareto-v1/table.py from batch*/acts/min7/*/summary.json and
step_profile / logged step times) and reports/acts-wp/pu200/min7/*/summary.json.

  python3 paper/make_tables.py
"""
import json
import os
from pathlib import Path

HERE = Path(__file__).parent
from figscripts.utils.arms import PU20_ROWS, PU50_ROWS, PU200_ROWS  # noqa: E402
from figscripts.utils.paper_paths import PAPER  # noqa: E402

RUNS = Path(os.path.expandvars('$RUN_ROOT'))
LEVELS = (('proto', 'eff'), ('proto@loose', 'loose'), ('proto@tight', 'tight'), ('proto@perfect', 'perfect'))
numbers = []


def pct(value):
    return 'n/a' if value is None else f'{100 * value:.1f}'


def record(key, value, source):
    numbers.append((key, '' if value is None else f'{value:.6g}', source))


def effs(summary):
    inclusive = json.loads(summary.read_text())['inclusive_metrics']['input']
    out = {}
    for level, name in LEVELS:
        entry = inclusive.get(level, {}).get('trackeff_vs_eta')
        out[name] = entry['accepted'] / entry['total'] if entry and entry['total'] else None
    return out


def write(name, text):
    (PAPER / 'tables' / f'{name}.tex').write_text(text)


frontier = json.loads((RUNS / 'reports/pareto-v1/table.json').read_text())
for arm, row in frontier.items():
    for key in ('eff', 'eff_loose', 'eff_tight', 'eff_perfect', 'infer_ms', 'train_s'):
        record(f'pareto/{arm}/{key}', row.get(key), f'reports/pareto-v1/table.json ({row.get("batch")})')

# PU20 neighbourhood x RoPE.


def cell(arm):
    return pct(frontier.get(arm, {}).get('eff')) if arm else ''


lines = [r'\begin{table}', r'\centering',
         r'\caption{Track efficiency (\%, very loose matching) at a pileup of 20, for three encoder neighbourhoods at'
         r' about 141 and 513 attended hits, without and with rotary position encoding (RoPE). Eight decoder layers,'
         r' one training run each.}', r'\label{tab:pu20}', r'\begin{tabular}{lcccc}', r'\toprule',
         r' & \multicolumn{2}{c}{141 hits} & \multicolumn{2}{c}{513 hits} \\',
         r'Neighbourhood & no RoPE & RoPE & no RoPE & RoPE \\', r'\midrule']
for label, arms in PU20_ROWS:
    lines.append(f"{label} & {' & '.join(cell(arm) for arm in arms)} \\\\")
lines += [r'\bottomrule', r'\end{tabular}', r'\end{table}', '']
write('pu20_neighbourhood', '\n'.join(lines))

# PU50 frontier.
lines = [r'\begin{table}', r'\centering', r'\small',
         r'\caption{Track efficiency (\%) at a pileup of 50 at the four matching tolerances, with the median'
         r' inference time per event and the median training step time on one A100 (80\,GB). One training run'
         r' each.}',
         r'\label{tab:pu50}', r'\begin{tabular}{lrrrrrrr}', r'\toprule',
         r' & & \multicolumn{4}{c}{Efficiency [\%]} & \multicolumn{2}{c}{Time} \\',
         r'\cmidrule(lr){3-6}\cmidrule(lr){7-8}',
         r'Encoder & Dec. & V. loose & Loose & Tight & Perfect & Inf. [ms] & Step [s] \\',
         r'\midrule']
previous_dec = None
for label, arm, dec in PU50_ROWS:
    if previous_dec == 8 and dec == 3:
        lines.append(r'\midrule')
    previous_dec = dec
    row = frontier.get(arm)
    if not row or row.get('eff') is None:
        lines.append(f'{label} & {dec} & \\multicolumn{{6}}{{c}}{{\\textit{{training}}}} \\\\')
        continue
    infer = 'n/a' if row.get('infer_ms') is None else f"{row['infer_ms']:.0f}"
    train = 'n/a' if row.get('train_s') is None else f"{row['train_s']:.2f}"
    lines.append(f"{label} & {dec} & {pct(row['eff'])} & {pct(row['eff_loose'])} & {pct(row['eff_tight'])} & "
                 f"{pct(row['eff_perfect'])} & {infer} & {train} \\\\")
lines += [r'\bottomrule', r'\end{tabular}', r'\end{table}', '']
write('pu50_frontier', '\n'.join(lines))

# PU200 against Acorn, plus the truth ceilings.
W = RUNS / 'reports/acts-wp/pu200/min7'
PU200 = tuple((label, W / name) for label, name in PU200_ROWS)
lines = [r'\begin{table*}', r'\centering',
         r'\caption{Track efficiency (\%) at a pileup of 200 at the four matching tolerances, on the same 128'
         r' events. The truth rows assign every hit (or every hit kept by the hit filter) to its own particle.}',
         r'\label{tab:pu200}', r'\begin{tabular}{lcccc}', r'\toprule',
         r'Tracks & Very loose & Loose & Tight & Perfect \\', r'\midrule']
for label, path in PU200:
    summary = path / 'summary.json'
    if not summary.exists():
        lines.append(f'{label} & \\multicolumn{{4}}{{c}}{{\\TODO{{missing}}}} \\\\')
        continue
    e = effs(summary)
    for name, value in e.items():
        record(f'pu200/{path.name}/{name}', value, str(summary.relative_to(RUNS)))
    if label.startswith('Truth, all'):
        lines.append(r'\midrule')
    lines.append(f"{label} & {pct(e['eff'])} & {pct(e['loose'])} & {pct(e['tight'])} & {pct(e['perfect'])} \\\\")
lines += [r'\bottomrule', r'\end{tabular}', r'\end{table*}', '']
write('pu200_acorn', '\n'.join(lines))

(PAPER / 'NUMBERS.tsv').write_text('key\tvalue\tsource\n' + '\n'.join('\t'.join(n) for n in numbers) + '\n')
print(f'wrote {len(list((PAPER / "tables").glob("*.tex")))} tables, {len(numbers)} numbers')
