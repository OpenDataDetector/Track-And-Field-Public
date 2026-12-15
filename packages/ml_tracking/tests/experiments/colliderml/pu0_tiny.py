"""Tiny CPU versions of the PU0 configuration families (configs/pu0_ablation) for test_pu0_recipe.py.

Each family keeps its plan's PU0 keys (blocks, loss_variant, maskformer, mapped_init, optimizer) on a small EdgeGeo or
FlexGeo tracker (dim 64 or 256, 8 queries, scipy matching) and one synthetic event. run_family returns the initial
parameter sha256 (as mltr-train records it), the loss terms of one training forward and the parameter groups. Only
modules that the private training trees share with this package are imported here, so the same file computes the
pinned values with the training code of the released checkpoints (its build_tracker and set_targets are passed in).
"""

import copy
import hashlib
import json
import math
from pathlib import Path

import torch

CONFIGS = Path(__file__).resolve().parents[5] / 'configs' / 'pu0_ablation'
QUERIES, TARGETS, PER_TARGET, NOISE = 8, 3, 6, 12
EDGEGEO_REPAIR = {
    'normalize_focal': True,
    'safe_reductions': True,
    'null_mask_weight': 5.0,
    'chunked_mask_loss': 64,
    'relational_encoder': {
        'variant': 'edge',
        'edge_dim': 16,
        'relative_geometry': True,
        'persistent_edge_state': False,
    },
}
FLEXGEO_REPAIR = {
    'normalize_focal': True,
    'safe_reductions': True,
    'null_mask_weight': 5.0,
    'chunked_mask_loss': 64,
    'geometric_flex': {'dphi': 0.15, 'deta': 0.3, 'bands': 32, 'rotary': True},
}
# One plan per family (the first seed).
FAMILIES = {
    'ce_loss_only_eg': 'ab_ce_loss_only_eg_s1001',
    'final_only_eg': 'ab_final_only_eg_s1001',
    'no_dice_eg': 'ab_no_dice_eg_s1001',
    'no_matched_focal_eg': 'ab_no_matched_focal_eg_s1001',
    'shared_cost_eg': 'ab_shared_cost_eg_s1001',
    'sinkhorn_eg': 'ab_sinkhorn_eg_s1001',
    'sinkhorn_ts_eg': 'ab_sinkhorn_ts_eg_s1001',
    'softmax_full_eg': 'ab_softmax_full_eg_s1001',
    'denoise_eg': 'ab_denoise_eg_s1001',
    'infonce_eg': 'ab_infonce_eg_s1001',
    'hinge_eg': 'ab_hinge_eg_s1001',
    'oc_aux_eg': 'ab_oc_aux_eg_s1001',
    'influencer_aux_eg': 'ab_influencer_aux_eg_s1001',
    'ignore_nontarget_eg': 'ab_ignore_nontarget_eg_s1001',
    'no_edge_features_eg': 'ab_no_edge_features_eg_s1001',
    'no_mask_attention_eg': 'ab_no_mask_attention_eg_s1001',
    'no_hit_update_eg': 'ab_no_hit_update_eg_s1001',
    'dyn_knn_eg': 'ab_dyn_knn_eg_s1001',
    'knn_only_eg': 'ab_knn_only_eg_s1001',
    'no_graph_eg': 'ab_no_graph_eg_s1001',
    'dec4_eg': 'ab_dec4_eg_s1001',
    'emu_egt': 'le1_egt_a_lr05_s1001',
    'emu_hv2': 'le1_hv2_c_lr1_s1001',
    'emu_edge': 'le2_edge_c_lr05_s1001',
    'emu_oc': 'le2_oc_b_lr05_s1001',
    'emu_oc_o2': 'le3_oc_o2_s1001',
    'emu_tok': 'le2_tok_b_lr1_s1001',
    'emu_aht': 'aht_e_lion1_60k_s1001',
    'emu_ref': 'ref_c_lion08_60k_s1001',
    'emu_ahr': 'ahr_d_lion05_60k_s1001',
    'emu_lsh': 'lsh_a_s1001',
    'norope_fg': 'ab_norope_fg_s1001',
    'head_windows_fg': 'ab_head_windows_fg_s1001',
    'knn_fg': 'ab_knn_fg_s1001',
    'denoise_fg': 'ab_denoise_fg_s1001',
    'hinge_fg': 'ab_hinge_fg_s1001',
    'shared_cost_fg': 'ab_shared_cost_fg_s1001',
    'feat_d1nc_eg': 'ab_feat_d1nc_eg_s1001',
    'feat_size_eg': 'ab_feat_size_eg_s1001',
    'composite_eg': 'ab_composite_eg_s1001',
}
KEPT = ('blocks', 'loss_variant', 'maskformer', 'mapped_init', 'optimizer', 'hit_features')
# The cluster-feature families widen the input net; their extra input columns come from the cluster sidecars, so only
# the initial parameters are compared.
WIDENED = ('feat_d1nc_eg', 'feat_size_eg', 'composite_eg')


def event(seed=0):
    """Three straight targets of six hits and twelve noise hits, chained module-map edges (as the private tests)."""
    generator = torch.Generator().manual_seed(seed)
    hits = TARGETS * PER_TARGET + NOISE
    owner = torch.cat([torch.arange(TARGETS).repeat_interleave(PER_TARGET), torch.full((NOISE,), -1)])
    phi0 = torch.rand(TARGETS + 1, generator=generator) * 2 * math.pi - math.pi
    phi = torch.where(owner >= 0, phi0[owner.clamp_min(0)], torch.rand(hits, generator=generator) * 6 - 3)
    phi = phi + 0.01 * torch.randn(hits, generator=generator)
    r = torch.cat(
        [torch.arange(1, PER_TARGET + 1).repeat(TARGETS).float() * 0.3, torch.rand(NOISE, generator=generator) + 0.3]
    )
    z = torch.randn(hits, generator=generator) * 0.3
    x, y = r * phi.cos(), r * phi.sin()
    eta = torch.asinh(z / r)
    inputs = {
        f'sihit_{name}': value[None]
        for name, value in dict(
            x=x, y=y, z=z, r=r, eta=eta, phi=phi, u=x / r**2, v=y / r**2, s=torch.ones(hits)
        ).items()
    }
    inputs['sihit_valid'] = torch.ones((1, hits), dtype=torch.bool)
    edges = [(i, i + 1) for t in range(TARGETS) for i in range(t * PER_TARGET, (t + 1) * PER_TARGET - 1)]
    edges += [(TARGETS * PER_TARGET + i, i) for i in range(NOISE)]
    inputs['graph_edge_index'] = torch.tensor(edges).T
    masks = torch.zeros((1, QUERIES, hits), dtype=torch.bool)
    for t in range(TARGETS):
        masks[0, t, owner == t] = True
    valid = torch.zeros((1, QUERIES), dtype=torch.bool)
    valid[0, :TARGETS] = True
    parameters = torch.randn((1, QUERIES, 5), generator=generator)
    parameters[..., 0] = parameters[..., 0] * 0.5  # q / pT
    parameters[..., 1:3] = torch.nn.functional.normalize(parameters[..., 1:3], dim=-1)  # sin, cos phi0
    targets = {
        'event_id': torch.tensor([7]),
        'sihit_valid': inputs['sihit_valid'],
        'particle_valid': valid,
        'particle_sihit_valid': masks,
        'particle_id': torch.arange(QUERIES)[None] + 100,
        'particle_parameters': parameters,
    }
    return inputs, targets


def tiny_config(plan):
    flex = 'geometric_flex' in plan['repair']
    config = {
        'seed': 42,
        'mode': 'vanilla' if flex else 'hybrid',
        'sparse_matching_costs': True,
        'assignment_solver': 'scipy',
        'cache_config': {'queries': QUERIES},
        'dim': 256 if flex else 64,
        'encoder_layers': 2 if flex else 4,
        'decoder_layers': 2,
        'encoder_mask': {'kind': 'window', 'size': 512} if flex else {'kind': 'graph', 'hops': 1},
        'repair': FLEXGEO_REPAIR if flex else EDGEGEO_REPAIR,
    }
    if flex and not plan['repair']['geometric_flex'].get('rotary', True):  # norope_fg: no rotary encodings
        config['repair'] = {**FLEXGEO_REPAIR, 'geometric_flex': {**FLEXGEO_REPAIR['geometric_flex'], 'rotary': False}}
    for key in KEPT:
        if key in plan:
            config[key] = copy.deepcopy(plan[key])
    if config.get('mapped_init'):  # the canonical default of the tiny size
        config['mapped_init'] = {
            **config['mapped_init'],
            'canonical_encoder_layers': config['encoder_layers'],
            'canonical_decoder_layers': 2,
        }
        config['decoder_layers'] = 1
    if 'refiner' in (config.get('blocks') or {}):  # an untrained tiny tracker: every exact-token track is a centre
        free = config['blocks']['decoder_free']
        free['readout'] = {**free['readout'], 'signal_cut': 0.0, 'min_hits': 2}
        config['blocks']['refiner']['member_signal_cut'] = 0.0
    return config


def parameter_sha256(model):
    digest = hashlib.sha256()
    for name, parameter in model.named_parameters():
        digest.update(name.encode())
        digest.update(parameter.detach().numpy().tobytes())
    return digest.hexdigest()


def run_family(family, build_tracker, set_targets, workdir):
    """{'sha256', 'terms', 'loss'} of the family's tiny tracker; a Refiner family first saves its tiny frozen
    tracker (the plan without the refiner block) under `workdir` as a Lightning checkpoint."""
    plan = json.loads((CONFIGS / f'{FAMILIES[family]}.json').read_text())
    config = tiny_config(plan)
    refiner = (config.get('blocks') or {}).get('refiner')
    if refiner:
        tracker_config = {**config, 'blocks': {k: v for k, v in config['blocks'].items() if k != 'refiner'}}
        tracker = build_tracker(tracker_config)
        path = Path(workdir) / f'{family}_tracker.ckpt'
        torch.save({'state_dict': {f'model.{k}': v for k, v in tracker.state_dict().items()}}, path)
        refiner.update(
            tracker_checkpoint=str(path), tracker_checkpoint_sha256=hashlib.sha256(path.read_bytes()).hexdigest()
        )
    model = build_tracker(config)
    sha = parameter_sha256(model)
    if family in WIDENED:
        return {'sha256': sha}
    inputs, targets = event(0)
    model.train()
    model.matching_report = {}
    set_targets(model, targets, 0)
    torch.manual_seed(1234)
    losses = model.loss(model(inputs), targets)[0]
    terms = {
        f'{layer}/{task}/{key}': float(value.detach())
        for layer, values in losses.items()
        for task, entries in values.items()
        for key, value in entries.items()
    }
    return {'sha256': sha, 'terms': terms, 'loss': sum(terms.values())}
