"""Write the fresh-start encoder mask ladder plans from the pu0_nullmask recipe.

Usage: mltr-plan-masks <reference plan> <plans dir> [--steps 30000] [--seeds 42 43] [--variants ...] [--prefix pu10_]
Only name, mode, steps, seed, encoder_mask and the variant's encoder repair differ between arms; cache, calibration
and the reference repairs are copied verbatim.
"""

import argparse
import json
from pathlib import Path

VARIANTS = {
    'full': {'kind': 'full'},
    'window512': {'kind': 'window', 'size': 512},
    'window64': {'kind': 'window', 'size': 64},
    'graph1': {'kind': 'graph', 'hops': 1},
    'graph2': {'kind': 'graph', 'hops': 2},
    'graph4': {'kind': 'graph', 'hops': 4},
    'graphwindow64': {'kind': 'graph_window', 'hops': 1, 'size': 64},
    # Fixed angular width (radians), so the field grows with occupancy like the graph does.
    'angle01': {'kind': 'angle', 'half_width': 0.1},
    'graphangle01': {'kind': 'graph_angle', 'hops': 1, 'half_width': 0.1},
    # One-hop edge-aware attention with per-layer relative geometry (the first version of relational_encoder.py).
    'edgegeo': {'kind': 'graph', 'hops': 1},
    'edgegeopersist': {'kind': 'graph', 'hops': 1},
    # Ablations of edgegeo (which parts a fused kernel must keep) and the rotary-geometry window.
    'edgegeo_novalues': {'kind': 'graph', 'hops': 1},
    'edgegeo_biasonly': {'kind': 'graph', 'hops': 1},
    'edgegeo_nogeo': {'kind': 'graph', 'hops': 1},
    'window512rope': {'kind': 'window', 'size': 512},
    # Block-sparse geometric neighbourhood (FlexAttention) with phi/eta rotary q, k; replaces the rank window.
    'flexgeo05': {'kind': 'window', 'size': 512},
    'flexgeo15': {'kind': 'window', 'size': 512},
    'flexgeo15eta30': {'kind': 'window', 'size': 512},  # the fused default after the PU10/PU20 comparison
}
EDGEGEO = {'variant': 'edge', 'edge_dim': 32, 'relative_geometry': True, 'persistent_edge_state': False}
# Encoder repairs added on top of the reference repairs.
ENCODER_REPAIRS = {
    'edgegeo': {'relational_encoder': EDGEGEO},
    'edgegeo_novalues': {'relational_encoder': {**EDGEGEO, 'edge_values': False}},
    'edgegeo_biasonly': {'relational_encoder': {**EDGEGEO, 'edge_values': False, 'edge_mlp': False}},
    'edgegeo_nogeo': {'relational_encoder': {**EDGEGEO, 'relative_geometry': False}},
    'window512rope': {'rotary_geometry': True},
    'flexgeo05': {'geometric_flex': {'dphi': 0.05, 'deta': 0.1, 'bands': 32, 'rotary': True}},
    'flexgeo15': {'geometric_flex': {'dphi': 0.15, 'deta': 0.1, 'bands': 32, 'rotary': True}},
    'flexgeo15eta30': {'geometric_flex': {'dphi': 0.15, 'deta': 0.3, 'bands': 32, 'rotary': True}},
    'edgegeopersist': {
        'relational_encoder': {
            'variant': 'edge',
            'edge_dim': 32,
            'relative_geometry': True,
            'persistent_edge_state': True,
        }
    },
}
VANILLA_KINDS = {'window', 'full', 'angle'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('reference', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--steps', type=int, default=30000)
    parser.add_argument('--seeds', type=int, nargs='+', default=[42, 43])
    parser.add_argument('--variants', nargs='+', choices=sorted(VARIANTS), default=sorted(VARIANTS))
    parser.add_argument('--prefix', default='', help='Name prefix for a pileup level, e.g. pu10_.')
    args = parser.parse_args()
    reference = json.loads(args.reference.read_text())
    if reference.get('encoder_mask') or reference['mode'] != 'vanilla':
        raise ValueError('The reference recipe must be the plain vanilla plan.')
    args.out.mkdir(parents=True, exist_ok=True)
    for variant in args.variants:
        mask = VARIANTS[variant]
        for seed in args.seeds:
            plan = dict(reference)
            plan.update(
                name=f'{args.prefix}{variant}_s{seed}',
                mode='vanilla' if mask['kind'] in VANILLA_KINDS else 'hybrid',
                steps=args.steps,
                seed=seed,
                encoder_mask=mask,
                repair={**reference['repair'], **ENCODER_REPAIRS.get(variant, {})},
            )
            ordered = {key: plan[key] for key in (*[k for k in reference if k != 'repair'], 'encoder_mask', 'repair')}
            (args.out / f'{plan["name"]}.json').write_text(json.dumps(ordered, indent=2) + '\n')
            print(args.out / f'{plan["name"]}.json')


if __name__ == '__main__':
    main()
