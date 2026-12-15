"""PU0 plan keys in mltr-train and in inference: checks, model building and the recorded code files.

The PU0 runs were built in this order (lightning_fresh.build_tracker of their training trees): the base model
(`mapped_init` or build_model + configure_repair), the `maskformer` options, the pT target weights (`switches`), the
widened hit input net (`hit_features`), the `loss_variant`, then the `blocks` (round-1 blocks, blocks_r3, the encoder
attention patterns, decoder_free, refiner). pilot.train.lightning_fresh.build_tracker follows it: `base_model` before
the PU200 options, `model_options` after maskformer_options.apply, and `apply_losses_and_blocks` last.
"""

from pathlib import Path

from .. import encoder_blocks as pu200_encoder_blocks
from . import blocks_r3, building_blocks, encoder_blocks, litemu_blocks, lsh_blocks, model_options, refiner_blocks

# loss_variant kinds of the PU0 plans (the module has more kinds; they trained no released run and are refused).
LOSS_KINDS = frozenset(
    {'dice_only', 'focal_only', 'final_only', 'softmax_ce_lossonly', 'shared_cost', 'sinkhorn_full', 'softmax_full'}
)
LOSS_KEYS = {'sinkhorn_full': {'kind', 'eps_scale'}}
# Options of the blocks of the PU0 plans; decoder_free and refiner check their own (litemu_blocks.validate,
# refiner_blocks.validate).
BLOCK_KEYS = {
    'denoising': {'drop', 'swap', 'swap_window', 'skip_loss_layers'},
    'infonce': {'weight', 'dim', 'tau', 'negatives', 'form'},
    'hinge': {'weight', 'dim', 'radius', 'negatives'},
    'oc_aux': {'weight', 'dim', 'q_min', 'noise_weight'},
    'influencer_aux': {'weight', 'dim', 'margin', 'negatives'},
    'ignore_nontarget': set(),
    'dynamic_knn': {'k', 'every'},
    'flex_headwin': {'heads', 'phi_scale', 'eta_scale'},
    'flex_knn': {'k', 'every'},
    'graph_free': {'pattern', 'k', 'every', 'registers'},
    'lsh': set(lsh_blocks.LSH_DEFAULTS),
    'decoder_free': None,
    'refiner': None,
}
MAPPED_INIT_KINDS = {'canonical_default'}
# Plan keys of the PU0 plans read here (lightning_fresh.APPLIED_KEYS lists them too).
PLAN_KEYS = frozenset({'loss_variant', 'mapped_init', 'param_sidecars'})


def uses_pu0_blocks(blocks):
    """True when `blocks` holds a key that only this package builds (the PU200 encoder_blocks know dynamic_knn). An
    unknown key leaves the plan to the PU200 encoder_blocks, which refuse it."""
    return bool(set(blocks or {}) & (set(BLOCK_KEYS) - pu200_encoder_blocks.KNOWN))


def is_pu0(config):
    """True when the plan needs this package (any key of PLAN_KEYS, a PU0 maskformer option or a PU0 block)."""
    return (
        bool(set(config) & PLAN_KEYS)
        or bool(model_options.split(config.get('maskformer'))[1])
        or uses_pu0_blocks(config.get('blocks'))
    )


def problems(plan):
    """Sub-keys and values of the PU0 plan keys that this port does not apply, as readable strings."""
    found = []
    if plan.get('mode', 'hybrid') not in ('hybrid', 'vanilla'):  # vanilla_dq: the dynamic-query runs, not ported
        found.append(f"mode={plan['mode']!r}")
    variant = plan.get('loss_variant')
    if variant is not None:
        kind = (variant or {}).get('kind')
        if kind not in LOSS_KINDS:
            found.append(f'loss_variant.kind={kind!r}')
        else:
            found += [f'loss_variant.{key}' for key in sorted(set(variant) - LOSS_KEYS.get(kind, {'kind'}))]
    mapped = plan.get('mapped_init')
    if mapped is not None and (set(mapped) != {'kind'} or mapped.get('kind') not in MAPPED_INIT_KINDS):
        found.append(f'mapped_init={mapped!r}')
    for name, block in (plan.get('blocks') or {}).items():
        if name not in BLOCK_KEYS:
            found.append(f'blocks.{name}')
        elif BLOCK_KEYS[name] is not None:
            found += [f'blocks.{name}.{key}' for key in sorted(set(block or {}) - BLOCK_KEYS[name] - {'enabled'})]
    found += [
        f'maskformer.{key}'
        for key in sorted(
            set(plan.get('maskformer') or {}) - model_options.KNOWN - {'bidirectional_ca', 'loss_weights'}
        )
    ]
    return found


def base_model(config):
    """The mapped-initialisation base model of a plan with `mapped_init` (dec4), else None."""
    if not config.get('mapped_init'):
        return None
    from . import mapped_init

    mapped_init.validate_options(
        config['mapped_init'], encoder_layers=config['encoder_layers'], decoder_layers=config['decoder_layers']
    )
    return mapped_init.build_mapped_base(config)


def apply_losses_and_blocks(model, config, load_tracker=True):
    """`loss_variant`, then the `blocks` through building_blocks (in place); returns what changed. With
    load_tracker False a Refiner does not read its frozen tracker (inference: the checkpoint holds its weights)."""
    changed = []
    if config.get('loss_variant'):
        from . import loss_variants

        loss_variants.apply(model, config['loss_variant'])
        changed.append(f"loss_variant {config['loss_variant']['kind']}")
    return changed + building_blocks.apply(model, config.get('blocks'), config['seed'], config, load_tracker)


def inference_model(model, config):
    """The PU0 parts of a released PU0 run config on `model` (built by build_model + configure_repair +
    maskformer_options): PU0 maskformer options, the widened hit input net, loss_variant and blocks. Parameters get
    their shapes here and their values from the checkpoint (pilot.infer.checkpoint.load_model, strict)."""
    from ..pilot.train import hit_features

    model_options.apply(model, model_options.split(config.get('maskformer'))[1])
    if config.get('hit_features'):
        hit_features.apply(model, config['hit_features'], config['seed'], config['dim'])
    apply_losses_and_blocks(model, config, load_tracker=False)
    return model


def needs_param_sidecars(config):
    """The decoder-free token head reads targets['particle_parameters'] (pilot.data.param_sidecars)."""
    blocks = config.get('blocks') or {}
    return 'hit_parameters' in blocks or (blocks.get('decoder_free') or {}).get('head') == 'token'


def code_files(config):
    """Source files of this package that set the numerics of a plan (for training_code_sha256)."""
    paths = []
    if config.get('loss_variant'):
        from . import appendix_matching, loss_variants

        paths += [Path(loss_variants.__file__), Path(appendix_matching.__file__)]
    if config.get('mapped_init'):
        from . import mapped_init

        paths.append(Path(mapped_init.__file__))
    if model_options.split(config.get('maskformer'))[1]:
        paths.append(Path(model_options.__file__))
    blocks = set(config.get('blocks') or {})
    if uses_pu0_blocks(blocks):
        paths += [Path(building_blocks.__file__), Path(blocks_r3.__file__)]
        for module in (encoder_blocks, lsh_blocks, litemu_blocks, refiner_blocks):
            if blocks & module.KNOWN:
                paths.append(Path(module.__file__))
    if needs_param_sidecars(config):
        from ..pilot.data import param_sidecars

        paths.append(Path(param_sidecars.__file__))
    return paths
