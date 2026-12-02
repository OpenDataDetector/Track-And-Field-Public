"""Table of the ablation axes: for each axis, the values trained, the pileup levels where two runs differ in that
axis only, and the results tables that show such a pair. Every entry is derived from the plan JSONs (and the
filter calibrations they point to) through plans.describe; the table membership comes from arms.TABLE_PLANS.

  bash scripts/pilot_python.sh paper/plot.py ablation_axes   ->   tables/ablation_axes.tex, tables/ablation_axes.json
"""
import json
from collections import defaultdict

from figscripts.utils import plans  # noqa: E402
from figscripts.utils.arms import TABLE_PLANS  # noqa: E402
from figscripts.utils.paper_paths import PAPER

TABLES = PAPER / 'tables'
CONTEXT = ('shape', 'size', 'rope', 'edge', 'encoder_layers', 'decoder_layers', 'schedule', 'events_seen',
           'filter_recall', 'filter_encoder', 'maskformer', 'head', 'pileup')
SHAPES = {'window': 'rank window', 'band': 'band in $\\phi$', 'box': 'box in $(\\phi,\\eta)$',
          'graph': 'module map graph', 'graph_window': 'graph $\\cup$ rank window'}
EDGES = {None: 'none (graph attention)', 'full': 'full', 'no edge values': 'no edge values',
         'bias only': 'geometry bias only', 'no relative geometry': 'no relative geometry'}


def size_label(d):
    s = d['size']
    if d['shape'] == 'window':
        return f"{s['keys']} hits"
    if d['shape'] == 'band':
        return f"$|\\Delta\\phi|<{plans.number(s['dphi'])}$"
    if d['shape'] == 'box':
        return f"${plans.number(s['dphi'])}\\times{plans.number(s['deta'])}$"
    if d['shape'] == 'graph':
        return f"{s['hops']} hop"
    if d['shape'] == 'graph_window':
        return f"{s['hops']} hop $\\cup$ {s['keys']} hits"
    return str(s)


def sizes_text(shape, sizes):
    """All sizes trained for one shape, compactly."""
    if shape == 'window':
        return f"{SHAPES[shape]} {', '.join(str(s['keys']) for s in sizes)} hits"
    if shape == 'band':
        return f"{SHAPES[shape]} $a$ = {', '.join(plans.number(s['dphi']) for s in sizes)}"
    if shape == 'box':
        cuts = ', '.join(f"${plans.number(s['dphi'])}\\times{plans.number(s['deta'])}$" for s in sizes)
        return f'{SHAPES[shape]} $a\\times b$ = {cuts}'
    return f"{SHAPES[shape]} {', '.join(size_label({'shape': shape, 'size': s}) for s in sizes)}"


def events_label(n):
    return f'{n // 1000}k' if n % 1000 == 0 else str(n)


# name, value of a described plan, context fields that may change with it, value sort key, value -> LaTeX.
AXES = (
    ('Neighbourhood shape', lambda d: d['shape'], {'shape', 'size', 'edge'},
     lambda v: list(SHAPES).index(v), lambda v: SHAPES[v]),
    ('Neighbourhood size', lambda d: (d['shape'], json.dumps(d['size'], sort_keys=True)), {'size'},
     lambda v: (list(SHAPES).index(v[0]), json.loads(v[1]).get('keys', 0), json.loads(v[1]).get('dphi', 0)), None),
    ('RoPE on $(\\phi,\\eta)$', lambda d: d['rope'], {'rope'}, int, lambda v: 'on' if v else 'off'),
    ('Edge encoder', lambda d: d['edge'] if d['shape'] == 'graph' else 'n/a', {'edge'},
     lambda v: list(EDGES).index(v) if v in EDGES else 99, lambda v: EDGES.get(v, v)),
    ('Decoder layers', lambda d: d['decoder_layers'], {'decoder_layers'}, int, str),
    ('Encoder layers', lambda d: d['encoder_layers'], {'encoder_layers'}, int, str),
    ('Hit filter (target recall)', lambda d: (d['filter_encoder'], d['filter_recall']),
     {'filter_recall', 'filter_encoder'}, lambda v: -v[1],
     lambda v: f"{'edgegeo' if v[0] == 'edgegeo' else 'window'}, {plans.number(round(100 * v[1], 1))}\\%"),
    ('Training schedule (events seen)', lambda d: (d['schedule'], d['events_seen']), {'schedule', 'events_seen'},
     lambda v: (v[0] != 'OneCycle', v[0] != 'WSD', v[1]), lambda v: f'{v[0]} {events_label(v[1])}'),
    ('Pileup level', lambda d: d['pileup'], {'pileup'}, int, str),
)


def context(d, free):
    return tuple(json.dumps(d[k], sort_keys=True) for k in CONTEXT if k not in free)


def levels(values):
    return ', '.join(str(v) for v in sorted(values))


def main():
    cohort = plans.cache_config(plans.plan('pareto-v1', 'pu50_window512_dec8_s42')['cache'])['train_events']
    described = [(p['_study'], p['name'], plans.describe(p)) for p in plans.all_plans()
                 if int(p['events']) == cohort]
    in_table = {(study, name): label for label, (study, names) in TABLE_PLANS.items() for name in names}
    rows, record = [], {}
    for axis, value, free, order, show in AXES:
        groups = defaultdict(lambda: defaultdict(list))
        seen = defaultdict(set)
        for study, name, d in described:
            if axis == 'Edge encoder' and d['shape'] != 'graph':
                continue
            v = value(d)
            seen[v].add(d['pileup'])
            groups[context(d, free)][v].append((study, name, d['pileup']))
        tested, tables, pairs = set(), set(), []
        for members in groups.values():
            if len(members) < 2:
                continue
            labels = defaultdict(set)
            for v, runs in members.items():
                for study, name, pileup in runs:
                    tested.add(pileup)
                    pairs.append(name)
                    if (study, name) in in_table:
                        labels[in_table[study, name]].add(v)
            tables.update(label for label, vs in labels.items() if len(vs) >= 2)
        ordered = sorted(seen, key=order)
        if axis == 'Neighbourhood size':
            by_shape = defaultdict(list)
            for shape, size in ordered:
                by_shape[shape].append(json.loads(size))
            text = '; '.join(sizes_text(s, v) for s, v in by_shape.items())
        elif axis == 'Hit filter (target recall)':
            text = '; '.join(f'{show(v)} (PU {levels(seen[v])})' for v in ordered)
        else:
            text = ', '.join(show(v) for v in ordered)
        refs = ', '.join(f'Tab.~\\ref{{{t}}}' for t in TABLE_PLANS if t in tables) if tables else 'not yet shown'
        rows.append(f"{axis} & {text} & {levels(tested) if tested else 'none'} & {refs} \\\\")
        record[axis] = {'values': [str(v) for v in ordered], 'tested_at_pileup': sorted(tested),
                        'tables': sorted(tables), 'runs_in_pairs': sorted(set(pairs))}
    lines = [r'\begin{table*}', r'\centering', r'\small',
             r'\caption{Ablation axes. For each axis: the values trained, the pileup levels at which two training'
             r' runs differ in that axis only, and the tables that show such a pair. Box sizes are the cuts $a\times b$'
             r' on $|\Delta\phi|$ and $|\Delta\eta|$. Hit filter: the $\phi$ window transformer (window) or the'
             r' edge-aware encoder (edgegeo), with the target hit recall of its threshold. Events seen: training steps'
             r' times GPUs, one event per GPU and step.}',
             r'\label{tab:axes}',
             r'\begin{tabularx}{\textwidth}{>{\raggedright}p{0.16\textwidth}>{\raggedright}X'
             r'>{\raggedright}p{0.11\textwidth}>{\raggedright\arraybackslash}p{0.2\textwidth}}', r'\toprule',
             r'Axis & Values & Pileup levels & Results \\', r'\midrule', *rows,
             r'\bottomrule', r'\end{tabularx}', r'\end{table*}', '']
    (TABLES / 'ablation_axes.tex').write_text('\n'.join(lines))
    sources = {study: str(folder) for study, folder in plans.PLAN_DIRS.items()}
    (TABLES / 'ablation_axes.json').write_text(json.dumps({'plan_dirs': sources, 'training_events': cohort,
                                                           'axes': record}, indent=1) + '\n')
    print('\n'.join(rows))


if __name__ == '__main__':
    main()
