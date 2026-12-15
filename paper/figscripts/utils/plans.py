"""Read the training plans and the pinned reference configs, and describe each plan's configuration in the terms
the paper uses (neighbourhood, RoPE, edge encoder, depths, schedule, hit filter). Torch-free; every value comes
from a plan JSON, a filter calibration JSON or a reference config, as `pilot.train.lightning_fresh` and
`paper_model.build_model` / `repair_model.configure_repair` read them.
"""

import ast
import json
import math
import os
from functools import cache
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[3]
RUNS = Path(os.environ.get('PAPER_PLAN_ROOT', REPO / 'configs/historical'))
COLLIDERML = REPO / 'packages/ml_tracking/src/ml_tracking/experiments/colliderml'
PLAN_DIRS = {
    'pileup-ladder-v1': RUNS / 'runs/pileup-ladder-v1/plans',
    'pareto-v1': RUNS / 'runs/pareto-v1/plans',
    'pu200-v1': RUNS / 'runs/pu200-v1/plans-wsd',
    'pu200-v1-onecycle': RUNS / 'runs/pu200-v1/plans',
}
# geometric_flex.geometric_order bins eta in [-4, 4]: an eta cut of at least this width removes no pair (a band).
ETA_SPAN = 8.0


@cache
def reference(name):
    """Pinned hepattn config (reference_configs/tracking.yaml or filtering.yaml), model init_args."""
    return yaml.safe_load((COLLIDERML / 'reference_configs' / name).read_text())


def reference_model(name='tracking.yaml'):
    return reference(name)['model']['model']['init_args']


def module_constants(module, *names):
    """Literal module-level constants of an experiment module, read from its source without importing torch."""
    tree = ast.parse((COLLIDERML / f'{module}.py').read_text())
    values = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            target = node.targets[0].id
            if target in names:
                values[target] = node.value
    return values


def rotary_frequencies():
    """(phi, eta) rotary frequencies as rotary_window defines them (the eta expression is evaluated here)."""
    nodes = module_constants('rotary_window', 'PHI_FREQUENCIES', 'ETA_FREQUENCIES')
    phi = ast.literal_eval(nodes['PHI_FREQUENCIES'])
    eta = eval(
        compile(ast.Expression(nodes['ETA_FREQUENCIES']), 'rotary_window', 'eval'), {'math': math, 'round': round}
    )
    return tuple(phi), tuple(eta)


def load(path):
    plan = json.loads(Path(path).read_text())
    plan['_path'] = str(path)
    return plan


def plan(study, name):
    folder = PLAN_DIRS.get(study, RUNS / 'runs' / study / 'plans')
    item = load(folder / f'{name}.json')
    item['_study'] = study
    return item


def all_plans():
    """Every plan of the three studies, with its study name."""
    out = []
    for study, folder in PLAN_DIRS.items():
        for path in sorted(folder.glob('*.json')):
            item = load(path)
            item['_study'] = study
            out.append(item)
    return out


@cache
def calibration(folder):
    folder = str(folder).replace('$RUN_ROOT', str(RUNS))
    return json.loads((Path(folder) / 'calibration.json').read_text())


@cache
def cache_config(path):
    path = str(path).replace('$DATA_ROOT', str(RUNS)).replace('$RUN_ROOT', str(RUNS))
    return json.loads(Path(path).read_text())['config']


def flash_keys(size):
    """Keys per query of the pinned flash sliding window: (size // 2, size // 2) around the query (hepattn
    Attention.set_backend), so size + 1 hits for an even size."""
    return 2 * (size // 2) + 1


def describe(p):
    """Configuration of one plan, in the paper's terms."""
    ref = reference_model()
    repair = p.get('repair', {})
    mask = p.get('encoder_mask') or {'kind': 'window', 'size': ref['encoder']['init_args']['window_size']}
    rope = bool(repair.get('rotary_geometry'))
    edge = None
    if repair.get('geometric_flex'):
        flex = repair['geometric_flex']
        rope = bool(flex.get('rotary', True))
        if float(flex['deta']) >= ETA_SPAN:
            shape, size = 'band', {'dphi': float(flex['dphi'])}
        else:
            shape, size = 'box', {'dphi': float(flex['dphi']), 'deta': float(flex['deta'])}
    elif repair.get('relational_encoder'):
        rel = repair['relational_encoder']
        shape, size = 'graph', {'hops': int(mask.get('hops', 1))}
        values, mlp, geometry = (
            rel.get('edge_values', True),
            rel.get('edge_mlp', True),
            rel.get('relative_geometry', False),
        )
        if values and mlp and geometry:
            edge = 'full'
        elif not values and not mlp and geometry:
            edge = 'bias only'
        elif not values:
            edge = 'no edge values'
        elif not geometry:
            edge = 'no relative geometry'
        else:
            edge = 'other'
    elif mask['kind'] == 'window':
        shape, size = 'window', {'keys': flash_keys(int(mask['size'])), 'size': int(mask['size'])}
    elif mask['kind'] == 'angle':
        shape, size = 'band', {'dphi': float(mask['half_width'])}
    elif mask['kind'] == 'graph':
        shape, size = 'graph', {'hops': int(mask['hops'])}
    elif mask['kind'] == 'graph_window':
        shape, size = 'graph_window', {'hops': int(mask['hops']), 'keys': flash_keys(int(mask['size']))}
    else:
        shape, size = mask['kind'], {}
    world = int(p.get('world_size', 1))
    wsd = bool(p.get('schedule_wsd') or p.get('wsd_branch'))
    # A WSD run with decay_fraction 0 and no branch source never decays (the stable trunk the decays branch from).
    stable = wsd and not p.get('wsd_branch') and float(p['schedule_wsd'].get('decay_fraction', 0.2)) == 0
    calib = calibration(p['calibration']) if p.get('calibration') else {}
    head = p.get('head')
    return {
        'name': p.get('name'),
        'study': p.get('_study'),
        'pileup': int(p['pileup_collisions']),
        'shape': shape,
        'size': size,
        'rope': rope,
        'edge': edge,
        'encoder_layers': int(p.get('encoder_layers', ref['encoder']['init_args']['num_layers'])),
        'decoder_layers': int(p.get('decoder_layers', ref['decoder']['num_decoder_layers'])),
        'queries': int(cache_config(p['cache'])['queries']),
        'schedule': ('WSD without decay' if stable else 'WSD') if wsd else 'OneCycle',
        'steps': int(p['steps']),
        'world_size': world,
        'events_seen': int(p['steps']) * world,
        'train_events': int(p['events']),
        'filter_recall': calib.get('target_hit_recall'),
        'filter_encoder': calib.get('training_config', {}).get('encoder', 'window'),
        'maskformer': p.get('maskformer'),
        'head': head.get('kind') if isinstance(head, dict) else head,
    }


def number(value):
    """Plain number for a table: integers without a decimal point, floats in their shortest form."""
    return f'{value:g}' if isinstance(value, float) else str(value)
