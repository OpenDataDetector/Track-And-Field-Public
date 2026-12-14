"""Protocol-mapped parameter initialisation against the canonical per-seed default tracker.

The ablation protocol requires every arm's surviving tensors to start bitwise
equal to the canonical default initialisation (12 encoder layers, 8 decoder layers) for the same seed. A plain rebuild
with `decoder_layers = 4` (`dec4`) draws fewer RNG values inside `MaskFormerDecoder.__init__` before constructing
`decoder.initial_queries`, `tasks` and `RelationalEncoder`, shifting 93 of 357 shared parameters.

Activated only when the plan sets `"mapped_init"`:
    {"kind": "canonical_default"}
Optional keys:
    "canonical_encoder_layers" (default 12),
    "canonical_decoder_layers" (default 8),
    "canonical_state_path" (optional path to a stored canonical init file written by `save_canonical_init`).
Absent `"mapped_init"`, the trainer does not import or call this module.
"""
import hashlib
from pathlib import Path

import torch

from ..paper_model import build_model, encoder_mask_arguments
from ..repair_model import configure_repair

KNOWN_KEYS = {'kind', 'canonical_encoder_layers', 'canonical_decoder_layers', 'canonical_state_path'}
CANONICAL_FORMAT = 'canonical_default_init_v1'
DEFAULT_CANONICAL_ENCODER_LAYERS = 12
DEFAULT_CANONICAL_DECODER_LAYERS = 8
TARGET_SEED_OFFSET = 104729


def parameter_sha256(model_or_named_params) -> str:
    """Deterministic sha256 over (name, raw tensor bytes) in `named_parameters()` order."""
    items = (model_or_named_params.named_parameters()
             if hasattr(model_or_named_params, 'named_parameters') else model_or_named_params)
    digest = hashlib.sha256()
    for name, tensor in items:
        digest.update(name.encode())
        digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def validate_options(options, *, encoder_layers: int, decoder_layers: int) -> dict:
    """Validate `config['mapped_init']` and return normalised integer/path fields."""
    if not isinstance(options, dict) or not options:
        raise ValueError('mapped_init must be a non-empty mapping.')
    unknown = set(options) - KNOWN_KEYS
    if unknown:
        raise ValueError(f'Unknown mapped_init keys: {sorted(unknown)}.')
    kind = options.get('kind')
    if kind != 'canonical_default':
        raise ValueError(f"mapped_init.kind must be 'canonical_default', not {kind!r}.")
    canonical_enc = int(options.get('canonical_encoder_layers', DEFAULT_CANONICAL_ENCODER_LAYERS))
    canonical_dec = int(options.get('canonical_decoder_layers', DEFAULT_CANONICAL_DECODER_LAYERS))
    enc, dec = int(encoder_layers), int(decoder_layers)
    if canonical_enc < 1 or canonical_dec < 1:
        raise ValueError('Canonical layer counts in mapped_init must be positive.')
    if not (1 <= enc <= canonical_enc):
        raise ValueError(f'encoder_layers ({enc}) must be in 1..{canonical_enc} for mapped_init.')
    if not (1 <= dec <= canonical_dec):
        raise ValueError(f'decoder_layers ({dec}) must be in 1..{canonical_dec} for mapped_init.')
    state_path = options.get('canonical_state_path')
    if state_path is not None and not str(state_path).strip():
        raise ValueError('mapped_init.canonical_state_path cannot be empty when set.')
    return {
        'kind': kind,
        'canonical_encoder_layers': canonical_enc,
        'canonical_decoder_layers': canonical_dec,
        'canonical_state_path': Path(state_path) if state_path is not None else None,
    }


def _build_base(config: dict, *, encoder_layers: int, decoder_layers: int):
    """Exact base construction of `lightning_fresh.build_tracker` before post-base option hooks."""
    model = build_model(
        mode=config['mode'],
        num_queries=config['cache_config']['queries'],
        dim=config['dim'],
        encoder_layers=encoder_layers,
        decoder_layers=decoder_layers,
        backend=config.get('backend', 'flash'),
        contiguous_decoder_masks=config.get('contiguous_decoder_masks', False),
        sparse_matching_costs=config.get('sparse_matching_costs', False),
        assignment_solver=config.get('assignment_solver', 'scipy'),
        **encoder_mask_arguments(config.get('encoder_mask'), config['mode']),
    )
    configure_repair(model, config['repair'])
    return model


def _allowed_omitted_prefixes(encoder_layers: int, canonical_enc: int,
                              decoder_layers: int, canonical_dec: int) -> tuple[str, ...]:
    prefixes = [f'decoder.decoder_layers.{idx}.' for idx in range(decoder_layers, canonical_dec)]
    for idx in range(encoder_layers, canonical_enc):
        prefixes.extend((
            f'encoder.layers.{idx}.',
            f'encoder.updates.{idx}.',
            f'encoder.edge_updates.{idx}.',
        ))
    return tuple(prefixes)


def build_parameter_map(target_model, canonical_state: dict, *, canonical_param_names: list[str],
                        encoder_layers: int, canonical_encoder_layers: int,
                        decoder_layers: int, canonical_decoder_layers: int) -> tuple[dict[str, str], list[str]]:
    """Construct and validate the surviving-tensor map from `target_model` into `canonical_state`."""
    target_state = target_model.state_dict()
    missing = sorted(set(target_state) - set(canonical_state))
    if missing:
        raise ValueError(f'Target model has state keys absent from canonical default init: {missing[:8]}.')
    for key, tensor in target_state.items():
        ref = canonical_state[key]
        if tensor.shape != ref.shape or tensor.dtype != ref.dtype:
            raise ValueError(
                f'Mapped init tensor mismatch at {key}: target {( tuple(tensor.shape), tensor.dtype )} '
                f'vs canonical {( tuple(ref.shape), ref.dtype )}.'
            )
    omitted_state_keys = sorted(set(canonical_state) - set(target_state))
    allowed_prefixes = _allowed_omitted_prefixes(
        encoder_layers, canonical_encoder_layers, decoder_layers, canonical_decoder_layers
    )
    unexpected_omitted = [key for key in omitted_state_keys if not key.startswith(allowed_prefixes)]
    if unexpected_omitted:
        raise ValueError(f'Canonical tensors unexpectedly omitted outside truncated layers: {unexpected_omitted[:8]}.')
    param_map = {name: name for name, _ in target_model.named_parameters()}
    omitted_params = [name for name in canonical_param_names if name not in param_map]
    return param_map, omitted_params


def save_canonical_init(config: dict, destination: Path, *,
                        canonical_encoder_layers: int = DEFAULT_CANONICAL_ENCODER_LAYERS,
                        canonical_decoder_layers: int = DEFAULT_CANONICAL_DECODER_LAYERS) -> dict:
    """Build and store the canonical default initialisation for `config['seed']`."""
    destination = Path(destination)
    seed = int(config['seed'])
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        canonical = _build_base(
            config, encoder_layers=canonical_encoder_layers, decoder_layers=canonical_decoder_layers
        )
        state_dict = {k: v.detach().cpu().clone() for k, v in canonical.state_dict().items()}
        param_names = [name for name, _ in canonical.named_parameters()]
        init_sha = parameter_sha256(canonical)
        post_base_rng = torch.get_rng_state().clone()
    payload = {
        'format': CANONICAL_FORMAT,
        'seed': seed,
        'mode': config['mode'],
        'dim': int(config['dim']),
        'queries': int(config['cache_config']['queries']),
        'encoder_layers': int(canonical_encoder_layers),
        'decoder_layers': int(canonical_decoder_layers),
        'initial_parameter_sha256': init_sha,
        'named_parameters': param_names,
        'state_dict': state_dict,
        'post_base_rng': post_base_rng,
    }
    destination.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, destination)
    with destination.open('rb') as stream:
        file_sha = hashlib.file_digest(stream, 'sha256').hexdigest()
    return {'path': str(destination), 'file_sha256': file_sha, 'initial_parameter_sha256': init_sha}


def _load_canonical_init(path: Path, config: dict, *, canonical_enc: int, canonical_dec: int):
    with path.open('rb') as stream:
        file_sha = hashlib.file_digest(stream, 'sha256').hexdigest()
        stream.seek(0)
        payload = torch.load(stream, map_location='cpu', weights_only=False)
    if payload.get('format') != CANONICAL_FORMAT:
        raise ValueError(f'Unsupported canonical init format {payload.get("format")!r} in {path}.')
    expected = {
        'seed': int(config['seed']),
        'mode': config['mode'],
        'dim': int(config['dim']),
        'queries': int(config['cache_config']['queries']),
        'encoder_layers': int(canonical_enc),
        'decoder_layers': int(canonical_dec),
    }
    for key, value in expected.items():
        if payload.get(key) != value:
            raise ValueError(f'Stored canonical init {key}={payload.get(key)!r} does not match plan {value!r}.')
    return (
        payload['state_dict'],
        list(payload['named_parameters']),
        payload['initial_parameter_sha256'],
        payload['post_base_rng'].clone(),
        file_sha,
    )


def build_mapped_base(config: dict):
    """Build the target base model and populate every surviving tensor from the canonical default initialisation."""
    enc = int(config['encoder_layers'])
    dec = int(config['decoder_layers'])
    spec = validate_options(config['mapped_init'], encoder_layers=enc, decoder_layers=dec)
    canonical_enc = spec['canonical_encoder_layers']
    canonical_dec = spec['canonical_decoder_layers']
    seed = int(config['seed'])

    file_sha = None
    if spec['canonical_state_path'] is not None:
        canonical_state, canonical_param_names, canonical_sha, post_base_rng, file_sha = _load_canonical_init(
            spec['canonical_state_path'], config, canonical_enc=canonical_enc, canonical_dec=canonical_dec
        )
    else:
        torch.manual_seed(seed)
        canonical = _build_base(config, encoder_layers=canonical_enc, decoder_layers=canonical_dec)
        canonical_state = {k: v.detach().clone() for k, v in canonical.state_dict().items()}
        canonical_param_names = [name for name, _ in canonical.named_parameters()]
        canonical_sha = parameter_sha256(canonical)
        post_base_rng = torch.get_rng_state().clone()
        del canonical

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed + TARGET_SEED_OFFSET)
        target = _build_base(config, encoder_layers=enc, decoder_layers=dec)

    param_map, omitted_params = build_parameter_map(
        target,
        canonical_state,
        canonical_param_names=canonical_param_names,
        encoder_layers=enc,
        canonical_encoder_layers=canonical_enc,
        decoder_layers=dec,
        canonical_decoder_layers=canonical_dec,
    )
    mapped_state = {key: canonical_state[key] for key in target.state_dict()}
    target.load_state_dict(mapped_state, strict=True)

    for target_name, canonical_name in param_map.items():
        if not torch.equal(dict(target.named_parameters())[target_name], canonical_state[canonical_name]):
            raise RuntimeError(f'Mapped parameter {target_name} is not bitwise equal to canonical {canonical_name}.')

    torch.set_rng_state(post_base_rng)

    provenance = {
        'kind': spec['kind'],
        'seed': seed,
        'canonical_encoder_layers': canonical_enc,
        'canonical_decoder_layers': canonical_dec,
        'target_encoder_layers': enc,
        'target_decoder_layers': dec,
        'mapped_parameter_count': len(param_map),
        'omitted_parameter_count': len(omitted_params),
        'canonical_initial_parameter_sha256': canonical_sha,
        'mapped_base_parameter_sha256': parameter_sha256(target),
    }
    if spec['canonical_state_path'] is not None:
        provenance['canonical_state_path'] = str(spec['canonical_state_path'])
        provenance['canonical_file_sha256'] = file_sha

    target.parameter_map = param_map
    target.omitted_canonical_parameters = omitted_params
    target.mapped_init_provenance = provenance
    return target


def verify_shared_tensors_equal(default_model, arm_model) -> dict:
    """Verify that every shared parameter and buffer between `default_model` and `arm_model` is bitwise equal."""
    default_params = dict(default_model.named_parameters())
    arm_params = dict(arm_model.named_parameters())
    shared_names = [name for name in arm_params if name in default_params]
    unequal_params = [name for name in shared_names if not torch.equal(default_params[name], arm_params[name])]

    default_buffers = dict(default_model.named_buffers())
    arm_buffers = dict(arm_model.named_buffers())
    shared_buffers = [name for name in arm_buffers if name in default_buffers]
    unequal_buffers = [name for name in shared_buffers if not torch.equal(default_buffers[name], arm_buffers[name])]

    return {
        'default_parameter_count': len(default_params),
        'arm_parameter_count': len(arm_params),
        'shared_parameter_count': len(shared_names),
        'arm_only_parameters': [name for name in arm_params if name not in default_params],
        'default_only_parameters': [name for name in default_params if name not in arm_params],
        'unequal_parameters': unequal_params,
        'shared_buffer_count': len(shared_buffers),
        'unequal_buffers': unequal_buffers,
        'all_shared_bitwise_equal': not unequal_params and not unequal_buffers,
    }
