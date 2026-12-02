"""Table of the compared models: architecture, training and track building, one row per model. Every value is read
from a plan JSON, the pinned reference configs, the baselines' configs and run records, or tables/param_counts.json
(written by param_counts.py, which builds or loads each model).

  bash scripts/pilot_python.sh paper/plot.py baselines   ->   tables/baselines.tex, tables/baselines.json
"""
import json
import re
from pathlib import Path

import yaml

from figscripts.utils import plans  # noqa: E402
from figscripts.utils.baseline_sources import (  # noqa: E402
    ACORN_CONFIGS,
    ACORN_PROVENANCE,
    ACORN_RUNS,
    ACORN_SWEEP,
    ACORN_WALK,
    HEPTV2_CHAIN_LOG,
    HEPTV2_CONFIG,
    HEPTV2_TRAIN_MANIFEST,
    MASKFORMER,
    OC,
    OC_BRANCH,
    PU200_SOURCE,
)
from figscripts.utils.paper_paths import PAPER

TABLES = PAPER / 'tables'
PREDICTIONS = plans.RUNS / 'reports/pareto-v1'
n = plans.number


def millions(count):
    return f'{count / 1e6:.3g}\\,M'


def thousands(count):
    return f'{count:,}'.replace(',', '{,}')


def tasks():
    """Loss and matching-cost weights of the pinned MaskFormer tasks."""
    weights = {}
    for task in plans.reference_model()['tasks']['init_args']['modules']:
        weights.update(task['init_args']['losses'])
    return weights


def maskformer_thresholds():
    """Object and mask thresholds of the scored MaskFormer predictions (pareto-v1 prediction meta.json); one pair."""
    found = {(m['config']['object_threshold'], m['config']['mask_threshold'], m['config'].get('assignment_policy'))
             for m in (json.loads(path.read_text()) for path in PREDICTIONS.glob('batch*/predictions/*/meta.json'))}
    if len(found) != 1:
        raise ValueError(f'MaskFormer predictions use more than one threshold set: {found}')
    return found.pop()


def filter_cell(d, counts):
    ref = plans.reference('filtering.yaml')['model']['model']['init_args']['encoder']['init_args']
    if d['filter_encoder'] == 'window':
        encoder = f"{ref['num_layers']}-layer transformer, window {ref['window_size']}"
    else:
        encoder = 'edge-aware graph transformer'
    return f"{encoder}, recall {n(round(100 * d['filter_recall'], 1))}\\% ({millions(counts['filter'])})"


def maskformer_row(key, counts, thresholds):
    study, name = MASKFORMER[key]
    p = plans.plan(study, name)
    d = plans.describe(p)
    ref = plans.reference_model()
    dim = ref['dim']
    rel = p['repair'].get('relational_encoder')
    if rel:
        encoder = f"{d['encoder_layers']} edge-aware attention layers, $d={dim}$, edge state {rel['edge_dim']}"
    else:
        encoder = f"{d['encoder_layers']} transformer layers, $d={dim}$"
    s = d['size']
    hood = {'window': lambda: f"{s['keys']} hits in $\\phi$ order",
            'box': lambda: f"$|\\Delta\\phi|<{n(s['dphi'])}$, $|\\Delta\\eta|<{n(s['deta'])}$",
            'band': lambda: f"$|\\Delta\\phi|<{n(s['dphi'])}$",
            'graph': lambda: f"module map graph, {s['hops']} hop"}[d['shape']]()
    fields = ref['input_nets']['init_args']['modules'][0]['init_args']['posenc']['init_args']['fields']
    symbols = ','.join('\\' + f if f in ('eta', 'phi') else f for f in fields)
    position = f'absolute $({symbols})$'
    if d['rope']:
        position += ', RoPE $(\\phi,\\eta)$'
    if rel and rel.get('relative_geometry'):
        position += ', relative edge geometry'
    decoder = f"{d['decoder_layers']} layers, {d['queries']} queries, mask attention" \
        if ref['decoder']['mask_attention'] else f"{d['decoder_layers']} layers, {d['queries']} queries"
    w = tasks()
    loss = (f"object BCE {n(w['object_bce'])}, mask focal {n(w['mask_focal'])} + dice {n(w['mask_dice'])},"
            f" null-mask focal {n(p['repair']['null_mask_weight'])}; Hungarian")
    building = f"queries with object score $\\geq{n(thresholds[0])}$; each hit to its highest mask $\\geq{n(thresholds[1])}$"
    training = f"PU{d['pileup']}, {thousands(d['train_events'])} events, {thousands(d['steps'])} steps"
    return {'encoder': encoder, 'hood': hood, 'position': position, 'decoder': decoder, 'loss': loss,
            'building': building, 'filter': filter_cell(d, counts[key]), 'params': millions(counts[key]['total']),
            'training': training, 'source': p['_path']}


def oc_row(counts):
    p = plans.plan(*OC)
    d = plans.describe(p)
    edge = maskformer_row('edgegeo', counts, ('0', '0'))
    head = p['head']
    return {**{k: edge[k] for k in ('encoder', 'hood', 'position')},
            'decoder': f"none: per-hit $\\beta$ and {head['h_outdim']}-dim.\\ cluster coordinates",
            'loss': (f"condensation, $q_\\mathrm{{min}}={n(head['q_min'])}$, repulsive {n(head['lw_repulsive'])},"
                     f" noise {n(head['lw_noise'])}, coward {n(head['lw_coward'])}"),
            'building': f"DBSCAN, $\\epsilon={n(head['eps'])}$, {head['min_samples']} min.\\ points",
            'filter': filter_cell(d, counts['oc']), 'params': millions(counts['oc']['total']),
            'training': f"PU{d['pileup']}, {thousands(d['train_events'])} events, {thousands(d['steps'])} steps",
            'source': f"{p['_path']} (head: object_condensation.py on branch {OC_BRANCH})"}


def heptv2_row(counts):
    c = yaml.safe_load(HEPTV2_CONFIG.read_text())
    m, loss, ev = c['model_kwargs'], c['loss_kwargs'], c['eval']
    manifest = json.loads(HEPTV2_TRAIN_MANIFEST.read_text())
    reserved = [json.loads(line) for line in HEPTV2_CHAIN_LOG.read_text().splitlines()
                if line.startswith('{"reserved"')]
    command = reserved[-1]['reserved']['command']
    epochs = int(command[command.index('--epochs') + 1])
    events = manifest['stop'] - manifest['start']
    pileup = int(re.search(r'pu(\d+)', manifest['prepared'].split('/')[-1]).group(1))
    return {'encoder': f"{m['n_layers']} HEPT attention layers, $d={m['h_dim']}$, {m['num_heads']} heads",
            'hood': f"LSH buckets of {m['encoder_block_size']} hits, {m['n_hashes']} hashes",
            'position': f"{m['pe_type']}",
            'decoder': (f"{m['num_dec_layers']} layers, {m['num_queries']} queries per $\\phi$ sector,"
                        f" {ev['num_sub_events']} sectors" + (', mask attention' if m['use_attn_mask'] else '')),
            'loss': (f"CE {n(loss['loss_ce'])}, mask {n(loss['loss_mask'])} + dice {n(loss['loss_dice'])},"
                     f" classifier {n(loss['clf_loss'])}, InfoNCE {n(loss['nce_weight'])}; Hungarian"),
            'building': 'query masks, upstream post-processing',
            'filter': f"$|\\eta|\\leq{n(ev['eta_abs_max'])}$ cut",
            'params': millions(counts['heptv2']['total']),
            'training': f"PU{pileup}, {thousands(events)} events, {epochs} epochs (batch {c['batch_size']})",
            'source': f'{HEPTV2_CONFIG}; {HEPTV2_TRAIN_MANIFEST}; {HEPTV2_CHAIN_LOG}'}


def acorn_rows(counts):
    prov = json.loads(ACORN_PROVENANCE.read_text())
    h = prov['resolved_hyperparameters']
    graph = yaml.safe_load((ACORN_CONFIGS / 'module_map.yaml').read_text())['module_map']
    walk = yaml.safe_load((ACORN_CONFIGS / 'track_building_fastwalkthrough.yaml').read_text())
    cuts = []
    for folder in ACORN_SWEEP:
        meta = json.loads(next((ACORN_RUNS / folder).glob('event*/meta.json')).read_text())
        cuts.append(meta['config']['score_cut'])
    weights = {json.dumps(rule['conditions'], sort_keys=True): rule['weight'] for rule in h['weighting']}
    fake = weights[json.dumps({'edge_y': False})]
    true_target = max(rule['weight'] for rule in h['weighting'] if rule['conditions'].get('edge_y') is True)
    target_pt = next(rule['conditions']['track_particle_pt'][0] for rule in h['weighting']
                     if 'track_particle_pt' in rule['conditions'])
    # The PU200 cache reads its graphs from the same graph_construction directory Acorn was trained on.
    source = json.loads(PU200_SOURCE.read_text())['splits']['train'][0]['path']
    tail = '/'.join(Path(h['input_dir']).parts[-2:])
    if tail not in source:
        raise ValueError('Acorn training graphs are not the PU200 sample graphs.')
    pileup = plans.load(plans.PLAN_DIRS['pu200-v1'] / 'pu200_edgegeo_wsd_stable.json')['pileup_collisions']
    base = {'encoder': f"interaction GNN, {h['n_graph_iters']} iterations, hidden {h['hidden']}",
            'hood': f"module map graph ({graph['method']}, {n(graph['threshold_factor_rms'])} RMS)",
            'position': f"node $({','.join(f.replace('hit_', '') for f in h['node_features'])})$,"
                        f" {len(h['edge_features'])} edge features".replace('phi', '\\phi'),
            'decoder': 'none: edge classifier',
            'loss': f"weighted edge BCE (fake {n(fake)}, true $\\pT>{n(target_pt)}$\\,GeV {n(true_target)})",
            'filter': 'none', 'params': millions(counts['acorn']['total']),
            'training': (f"PU{pileup}, {thousands(h['data_split'][0])} events,"
                         f" {thousands(prov['optimizer_global_step'])} steps"),
            'source': f'{ACORN_PROVENANCE}; {ACORN_CONFIGS}; {ACORN_RUNS}'}
    walk_meta = json.loads(next((ACORN_RUNS / ACORN_WALK).glob('event*/meta.json')).read_text())['config']
    if walk_meta['score_cut_cc'] != walk['score_cut_cc'] or walk_meta['score_cut_walk'] != walk['score_cut_walk']:
        raise ValueError('Walkthrough run does not match configs/track_building_fastwalkthrough.yaml.')
    cc = {**base, 'building': f"connected components, edge score $>{', '.join(n(c) for c in sorted(cuts))}$"}
    fw = {**base, 'building': (f"walkthrough: components above {n(walk['score_cut_cc'])}, walk from"
                               f" {n(walk['score_cut_walk']['min'])}, add above {n(walk['score_cut_walk']['add'])}")}
    return cc, fw


def main():
    counts = json.loads((TABLES / 'param_counts.json').read_text())
    thresholds = maskformer_thresholds()
    cc, fw = acorn_rows(counts)
    rows = (('MaskFormer, rank window (published)', maskformer_row('window', counts, thresholds)),
            ('MaskFormer, rank window + RoPE', maskformer_row('window_rope', counts, thresholds)),
            ('MaskFormer, box + RoPE', maskformer_row('box', counts, thresholds)),
            ('MaskFormer, edgegeo', maskformer_row('edgegeo', counts, thresholds)),
            ('Object condensation, edgegeo encoder', oc_row(counts)),
            ('HEPTv2', heptv2_row(counts)),
            ('Acorn, connected components', cc),
            ('Acorn, walkthrough', fw))
    top = ('encoder', 'hood', 'position', 'decoder', 'params')
    bottom = ('loss', 'building', 'filter', 'training')
    lines = [r'\begin{table*}', r'\centering', r'\scriptsize',
             r'\caption{Compared models, full configuration. Upper block: architecture and trainable parameters.'
             r' Lower block: loss and matching, track building, hit filter (with its parameters) and training data.'
             r' All values are read from the training plans, configurations and checkpoints. MaskFormer and object'
             r' condensation rows use the plans at a pileup of 50; one step is one event.}',
             r'\label{tab:baselines_full}', r'\renewcommand{\arraystretch}{1.15}',
             r'\begin{tabularx}{\textwidth}{>{\raggedright}p{0.15\textwidth}>{\raggedright}X>{\raggedright}X'
             r'>{\raggedright}X>{\raggedright}X>{\raggedright\arraybackslash}p{0.065\textwidth}}', r'\toprule',
             r'Model & Encoder & Attention neighbourhood & Position encoding & Decoder & Params \\', r'\midrule']
    lines += [f"{label} & {' & '.join(row[k] for k in top)} \\\\" for label, row in rows]
    lines += [r'\bottomrule', r'\end{tabularx}', r'\par\medskip',
              r'\begin{tabularx}{\textwidth}{>{\raggedright}p{0.15\textwidth}>{\raggedright}X>{\raggedright}X'
              r'>{\raggedright}X>{\raggedright\arraybackslash}p{0.17\textwidth}}', r'\toprule',
              r'Model & Loss; matching & Track building & Hit filter & Training \\', r'\midrule']
    lines += [f"{label} & {' & '.join(row[k] for k in bottom)} \\\\" for label, row in rows]
    lines += [r'\bottomrule', r'\end{tabularx}', r'\end{table*}', '']
    (TABLES / 'baselines_full.tex').write_text('\n'.join(lines))
    (TABLES / 'baselines.json').write_text(json.dumps(dict(rows), indent=1) + '\n')
    for label, row in rows:
        print(label, '|', row['params'], '|', row['training'])


if __name__ == '__main__':
    main()
