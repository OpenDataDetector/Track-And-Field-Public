"""PU0 building-block screen, round 1.

Four switchable additions to the EdgeGeo MaskFormer, each applied after build_model / configure_repair /
maskformer_options so every parameter the control has is initialised identically (the new modules are created under
a forked RNG from their own seed, so the global RNG stream of the control is untouched). Plan key `"blocks": {...}`;
with no key (or every block disabled) the model, its forward and its losses are exactly the control's.

  infonce:       {"weight": w, "dim": 32, "tau": 0.1, "negatives": 256, "form": "supcon" | "paper"}
                 A projection head on the encoder output; multi-positive InfoNCE (cosine) over hits of training
                 targets: positives are the other hits of the same target, negatives the `negatives` most similar
                 hits of other particles (or of no target); anchor losses are averaged per target, then over targets.
                 `form`: `"supcon"` (round-1 default: mean positive logit) or `"paper"` (HEPTv2 Sec. 4.2.3:
                 logsumexp over positive logits). Training aid only: the head is not used at inference.
  quality_target: {"floor": 0.1, "power": 0.5}
                 Matched queries' object BCE target becomes max(floor, IoU^power) of the query's predicted mask
                 (sigmoid >= 0.5) with its matched target (detached, per decoder layer); unmatched queries keep 0.
                 Matching cost unchanged.
  denoising:     {"drop": 0.2, "swap": 0.1, "swap_window": 8}
                 One training-only denoising query per target: content = one learned embedding (MP-Former); its
                 attention mask in EVERY decoder layer is the noised true mask (MP-Former);
                 target = the true mask (no matching). Matched queries cannot attend to denoising queries
                 (self-attention) and hits cannot attend to them (hit-update cross-attention), so the matched-query and
                 hit streams are the control's. Losses: the matched mask (focal, Dice) and object weights. Noise from
                 its own generator seeded by (seed, update).
  hit_parameters: {"weight": 0.1}
                 Per-hit regression of the parent target's (q/pT, sin phi0, cos phi0, eta, z0/100 mm) from the encoder
                 output (SmoothL1 over hits of targets); the detached prediction enters the mask head as
                 key_embed + W p (W zero-initialised, equivalent to concatenation followed by a linear layer).
                 Needs targets['particle_parameters'] (pilot.data.param_sidecars).

Any block may carry "enabled": false: its modules are built (same parameter count, same RNG isolation) but never
used, which is how the screen checks that the code with the block switched off reproduces the control.
"""

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from ..audited_losses import mask_losses

KNOWN = {'infonce', 'quality_target', 'denoising', 'hit_parameters'}
SEED_OFFSET = 7919  # new modules: torch.manual_seed(plan seed + SEED_OFFSET) inside a forked RNG
PARAMETER_DIM = 5

# Composition with loss_variants (applied before the blocks; model.loss_variant_kind, None = control). infonce and
# hit_parameters add terms independent of the mask loss and combine with every kind. quality_target changes the object
# task's loss, so it only acts where that loss is used. denoising computes its own mask losses: with the control's
# mask task (control, dice_only, focal_only, focal_rescaled, ownership_attention_only: the task's losses dict, as
# changed by the kind) or, for softmax_ce, the CE form (loss_variants.install_denoising_ce). Every other combination
# is rejected rather than silently dropping or mixing a term.
QUALITY_KINDS = {None, 'dice_only', 'focal_only', 'focal_rescaled', 'final_only', 'ownership_attention_only'}
DENOISING_KINDS = {
    None,
    'dice_only',
    'focal_only',
    'focal_rescaled',
    'ownership_attention_only',
    'softmax_ce',
    'softmax_full',
}


def check_composition(options, kind):
    """Raise for block / loss_variant combinations whose objective is not defined (see QUALITY_KINDS)."""
    for block, kinds in (('quality_target', QUALITY_KINDS), ('denoising', DENOISING_KINDS)):
        if enabled(options, block) and kind not in kinds:
            raise ValueError(
                f'Block {block} does not compose with loss_variant {kind}; supported: '
                f'{sorted(k or "none" for k in kinds)}.'
            )


def enabled(options, name):
    block = (options or {}).get(name)
    return block is not None and block.get('enabled', True)


def apply(model, options, seed, config=None, load_tracker=True):
    """Attach the blocks in `options` to `model` (in place). Returns a list of what changed. Round-3 keys
    (blocks_r3.KNOWN) are attached by blocks_r3 after the round-1 blocks; without them nothing of blocks_r3 runs.
    Encoder attention-pattern keys (encoder_blocks.KNOWN: dynamic_knn, flex_headwin, ...; lsh_blocks.KNOWN) are attached by
    encoder_blocks and lsh_blocks; without them neither is imported."""
    from . import blocks_r3

    options = dict(options or {})
    r3 = {key: options.pop(key) for key in list(options) if key in blocks_r3.KNOWN}
    # Literature emulation round 2: decoder_free (litemu_blocks) is attached after every other block;
    # without the key litemu_blocks is not imported.
    le2 = {key: options.pop(key) for key in list(options) if key == 'decoder_free'}
    # Refiner arm: attached after decoder_free; without the key refiner_blocks is not imported.
    ref = {key: options.pop(key) for key in list(options) if key == 'refiner'}
    # LSH attention (lsh_blocks): attached where the training code attached it, with the encoder blocks; without the
    # key lsh_blocks is not imported.
    lsh = {key: options.pop(key) for key in list(options) if key == 'lsh'}
    enc = {}
    if set(options) - KNOWN:
        from . import encoder_blocks

        enc = {key: options.pop(key) for key in list(options) if key in encoder_blocks.KNOWN}
    unknown = set(options) - KNOWN
    if unknown:
        raise ValueError(f'Unknown building blocks: {sorted(unknown)}')
    check_composition(options, getattr(model, 'loss_variant_kind', None))
    model.block_options = options
    model.block_state = {}
    model.block_targets = None
    model.block_seed = int(seed)
    changed = _apply_r1(model, options, seed)
    if r3:
        changed = changed + blocks_r3.apply(model, r3, seed, options, config)
    if enc:
        from . import encoder_blocks

        changed = changed + encoder_blocks.apply(model, enc)
    if lsh:
        from . import lsh_blocks

        changed = changed + lsh_blocks.apply(model, lsh, other_encoder_blocks=sorted(enc))
    if le2:
        from . import litemu_blocks

        changed = changed + litemu_blocks.apply(model, le2)
    if ref:
        from . import refiner_blocks

        changed = changed + refiner_blocks.apply(model, ref, load_tracker)
    return changed


def _apply_r1(model, options, seed):
    if not options:
        return []
    dim = model.decoder.dim
    modules = nn.ModuleDict()
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(int(seed) + SEED_OFFSET)
        if 'infonce' in options:
            width = int(options['infonce'].get('dim', 32))
            modules['infonce'] = nn.Sequential(nn.Linear(dim, dim), nn.SiLU(), nn.Linear(dim, width))
        if 'hit_parameters' in options:
            modules['hit_parameters'] = nn.Sequential(nn.Linear(dim, 128), nn.SiLU(), nn.Linear(128, PARAMETER_DIM))
            modules['hit_feedback'] = nn.Linear(PARAMETER_DIM, dim, bias=False)
            nn.init.zeros_(modules['hit_feedback'].weight)
        if 'denoising' in options:
            modules['denoising'] = nn.ParameterDict({'content': nn.Parameter(torch.randn(dim) * 0.02)})
    model.blocks = modules
    _bind(model)
    changed = []
    if enabled(options, 'infonce') or enabled(options, 'hit_parameters') or enabled(options, 'denoising'):
        model.encoder.register_forward_hook(_encoder_hook)
    if enabled(options, 'hit_parameters'):
        _patch_mask_feedback(model)
        changed.append('per-hit track-parameter regression fed to the mask head')
    if enabled(options, 'denoising'):
        _patch_denoising_decoder(model)
        changed.append('mask denoising queries')
    if enabled(options, 'quality_target'):
        object_task = next(task for task in model.tasks if task.name == 'flow_valid')
        object_task.outputs = [*object_task.outputs, 'flow_iou']
        _patch_quality_loss(object_task, options['quality_target'])
        changed.append('quality-aware object target')
    if enabled(options, 'infonce'):
        changed.append('InfoNCE encoder loss')
    if changed:
        _patch_loss(model)
    return changed


def shared_parameter_sha256(model):
    """sha256 over the named parameters that are not block modules (equal across arms of one seed)."""
    import hashlib

    digest = hashlib.sha256()
    for name, parameter in model.named_parameters():
        if name.startswith(('blocks.', 'blocks_r3.')):
            continue
        digest.update(name.encode())
        digest.update(parameter.detach().cpu().numpy().tobytes())
    return digest.hexdigest()


def set_targets(model, targets, step):
    """Training only: the targets of the coming forward (denoising queries are built from them)."""
    if getattr(model, 'block_options', None):
        model.block_targets = targets
        model.block_step = int(step)


def _encoder_hook(encoder, args, output):
    model = encoder._block_model()
    options = model.block_options
    state = model.block_state = {'encoder': output}
    if enabled(options, 'hit_parameters'):
        prediction = model.blocks['hit_parameters'](output.float())
        state['hit_parameters'] = prediction
        state['hit_feedback'] = model.blocks['hit_feedback'](prediction.detach().to(output.dtype))
    return None


def _bind(model):
    # A weak back-reference that is not a registered submodule (no state-dict entries, no recursion).
    import weakref

    reference = weakref.ref(model)
    model.encoder._block_model = reference
    model.decoder._block_model = reference
    for task in model.tasks:
        task._block_model = reference


def _patch_mask_feedback(model):
    task = next(task for task in model.tasks if task.name == 'flow_sihit_assignment')
    source = task.forward

    def forward(x):
        feedback = task._block_model().block_state.get('hit_feedback')
        if feedback is not None:
            x = {**x, 'key_embed': x['key_embed'] + feedback.to(x['key_embed'].dtype)}
        return source(x)

    task.forward = forward


def _patch_quality_loss(task, options):
    floor, power = float(options.get('floor', 0.1)), float(options.get('power', 0.5))
    source = task.loss

    def loss(outputs, targets):
        # After matching, query i of this layer is matched to target i (outputs permuted with the same indices).
        iou = outputs['flow_iou'].diagonal(dim1=1, dim2=2).float()
        valid = targets['particle_valid']
        soft = torch.where(valid, iou.clamp_min(0).pow(power).clamp_min(floor), torch.zeros_like(iou))
        outputs = {key: value for key, value in outputs.items() if key != 'flow_iou'}
        return source(outputs, {**targets, 'particle_valid': soft})

    task.loss = loss


@torch.no_grad()
def mask_iou(logits, targets):
    """[B, queries, targets] IoU of thresholded predicted masks (sigmoid >= 0.5) with the true masks."""
    hits = targets['sihit_valid'][:, None]
    prediction = ((logits.detach() >= 0) & hits).float()
    truth = (targets['particle_sihit_valid'] & hits).float()
    intersection = prediction @ truth.transpose(-1, -2)
    union = prediction.sum(-1, keepdim=True) + truth.sum(-1).unsqueeze(1) - intersection
    return (intersection / union.clamp_min(1)).masked_fill(~targets['particle_valid'][:, None], 0)


def infonce_loss(embedding, targets, tau=0.1, negatives=256, form='supcon'):
    """Multi-positive InfoNCE over target hits of one event; mean over anchors of a target, then over targets.
    form 'supcon' (round 1): logsumexp(positives and hard negatives) - mean(positive logits). form 'paper'
    (round 3, HEPTv2 Sec. 4.2.3): logsumexp(positives and hard negatives) - logsumexp(positive logits)."""
    if form not in ('supcon', 'paper'):
        raise ValueError(f'Unknown InfoNCE form {form}.')
    with torch.autocast(device_type=embedding.device.type, enabled=False):
        z = F.normalize(embedding[0].float(), dim=-1)
        truth = targets['particle_sihit_valid'][0][targets['particle_valid'][0]]
        if not truth.shape[0]:
            return z.sum() * 0
        hits = z.shape[0]
        owner = torch.full((hits,), -1, dtype=torch.long, device=z.device)
        target_index, hit_index = truth.nonzero(as_tuple=True)
        owner[hit_index] = target_index
        sizes = torch.bincount(target_index, minlength=truth.shape[0])
        anchors = ((owner >= 0) & (sizes[owner.clamp_min(0)] >= 2)).nonzero().squeeze(-1)
        if anchors.numel() < 2:
            return z.sum() * 0
        similarity = z[anchors] @ z.T / tau
        same = owner[anchors][:, None] == owner[None, :]
        itself = anchors[:, None] == torch.arange(hits, device=z.device)[None, :]
        positive = same & ~itself
        negative = similarity.masked_fill(same, -torch.inf)
        hard = negative.topk(min(int(negatives), hits), dim=-1).values
        positive_logits = similarity.masked_fill(~positive, -torch.inf)
        denominator = torch.logsumexp(torch.cat([positive_logits, hard], dim=-1), dim=-1)
        if form == 'paper':
            per_anchor = denominator - torch.logsumexp(positive_logits, dim=-1)
        else:
            positive_mean = (similarity * positive).sum(-1) / positive.sum(-1).clamp_min(1)
            per_anchor = denominator - positive_mean
        anchor_owner = owner[anchors]
        count = torch.zeros(truth.shape[0], device=z.device).index_add_(0, anchor_owner, torch.ones_like(per_anchor))
        total = torch.zeros(truth.shape[0], device=z.device).index_add_(0, anchor_owner, per_anchor)
        used = count > 0
        return (total[used] / count[used]).mean()


def hit_parameter_targets(targets):
    """[N, 5] parent parameters of each hit and [N] mask of hits on a target with known parameters."""
    truth = targets['particle_sihit_valid'][0] & targets['particle_valid'][0][:, None]
    parameters = targets['particle_parameters'][0].float()
    covered = truth.any(0)
    owner = truth.float().argmax(0)
    return parameters[owner], covered


def _patch_loss(model):
    source = model.loss
    options = model.block_options

    def loss(outputs, targets):
        if enabled(options, 'quality_target'):
            for layer in outputs.values():
                if isinstance(layer, dict) and 'flow_valid' in layer and 'flow_sihit_assignment' in layer:
                    layer['flow_valid']['flow_iou'] = mask_iou(
                        layer['flow_sihit_assignment']['flow_sihit_logit'], targets
                    )
        losses, matched = source(outputs, targets)
        state = model.block_state
        aux = {}
        if enabled(options, 'infonce') and 'encoder' in state:
            block = options['infonce']
            value = infonce_loss(
                model.blocks['infonce'](state['encoder'].float()),
                targets,
                float(block.get('tau', 0.1)),
                int(block.get('negatives', 256)),
                block.get('form', 'supcon'),
            )
            aux['infonce'] = {'infonce': float(block['weight']) * value}
        if enabled(options, 'hit_parameters') and 'hit_parameters' in state:
            truth, covered = hit_parameter_targets(targets)
            prediction = state['hit_parameters'][0].float()
            value = (
                F.smooth_l1_loss(prediction[covered], truth[covered]) if bool(covered.any()) else prediction.sum() * 0
            )
            aux['hit_parameters'] = {'smooth_l1': float(options['hit_parameters'].get('weight', 0.1)) * value}
        if aux:
            losses['aux'] = aux
        if enabled(options, 'denoising') and state.get('denoising'):
            losses.update(_denoising_losses(model, state['denoising'], targets))
        return losses, matched

    model.loss = loss


# ---------------------------------------------------------------------------------------------------------------
# Mask denoising queries


@torch.no_grad()
def noised_masks(truth, phi, drop, swap, window, generator):
    """truth [M, N] bool -> noised [M, N]: each true hit dropped with p=drop, else swapped with p=swap for a hit
    within `window` phi ranks (periodic); a row left empty keeps its true mask."""
    rows, hits = truth.shape
    u = torch.rand((rows, hits), generator=generator, device=truth.device)
    dropped = truth & (u < drop)
    swapped = truth & ~dropped & (u < drop + swap)
    noised = truth & ~dropped & ~swapped
    if bool(swapped.any()):
        order = phi.argsort()
        rank = order.argsort()
        row, hit = swapped.nonzero(as_tuple=True)
        offset = torch.randint(1, window + 1, row.shape, generator=generator, device=truth.device)
        sign = torch.randint(0, 2, row.shape, generator=generator, device=truth.device) * 2 - 1
        neighbour = order[(rank[hit] + sign * offset) % hits]
        noised[row, neighbour] = True
    empty = ~noised.any(-1)
    noised[empty] = truth[empty]
    return noised


def _layer_forward(layer, q, kv, attn_mask, self_mask, hit_mask):
    """MaskFormerDecoderLayer.forward (no positional encodings) with an explicit self-attention mask for the queries
    and an explicit hit-update cross-attention mask."""
    q = layer.q_ca(q, kv=kv, attn_mask=attn_mask)
    q = layer.q_sa(q, attn_mask=self_mask)
    q = layer.q_dense(q)
    if layer.bidirectional_ca:
        kv = layer.kv_ca(kv, kv=q, attn_mask=hit_mask)
        kv = layer.kv_dense(kv)
    return q, kv


def _patch_denoising_decoder(model):
    decoder = model.decoder
    source = decoder.forward
    if decoder.posenc or decoder.local_strided_attn or not decoder.mask_attention or not decoder.unified_decoding:
        raise ValueError('Denoising queries support the unified mask-attention decoder without positional encodings.')
    block = model.block_options['denoising']
    drop, swap, window = float(block.get('drop', 0.2)), float(block.get('swap', 0.1)), int(block.get('swap_window', 8))
    seed = int(model.block_seed)

    def forward(x, input_names):
        model = decoder._block_model()
        targets = model.block_targets
        if not model.training or targets is None:
            return source(x, input_names)
        model.block_targets = None  # one forward per set of targets
        valid = targets['particle_valid'][0]
        truth = targets['particle_sihit_valid'][0][valid] & targets['sihit_valid'][0][None]
        truth = truth[truth.any(-1)]
        if not truth.shape[0]:
            return source(x, input_names)
        generator = torch.Generator(device=truth.device)
        generator.manual_seed(seed * 1_000_003 + int(model.block_step))
        noised = noised_masks(truth, x['inputs']['sihit_phi'][0], drop, swap, window, generator)
        batch = x['key_embed'].shape[0]
        if batch != 1:
            raise ValueError('Denoising queries need one event per update.')
        queries, extra = decoder.num_queries, truth.shape[0]
        # MP-Former: the content is one learned embedding; the noised mask (attention mask in every layer) carries
        # the target. (A content term from the mean hit embedding made the initial denoising loss 4x the matched one.)
        content = model.blocks['denoising']['content'].expand(extra, -1)
        x['query_embed'] = torch.cat(
            [decoder.initial_queries.expand(batch, -1, -1), content.to(x['key_embed'].dtype)[None]], dim=1
        )
        x['query_valid'] = torch.full((batch, queries + extra), True, device=x['key_embed'].device)
        total = queries + extra
        device = x['key_embed'].device
        self_mask = torch.ones((1, total, total), dtype=torch.bool, device=device)
        self_mask[:, :queries, queries:] = False  # matched queries never see denoising queries
        outputs, denoising = {}, {}
        for layer_index, layer in enumerate(decoder.decoder_layers):
            name = f'layer_{layer_index}'
            outputs[name], denoising[name] = {}, {}
            attn_mask = None
            for task in decoder.tasks:
                if not task.has_intermediate_loss or (layer_index == 0 and not task.has_first_layer_loss):
                    continue
                task_outputs = task(x)
                outputs[name][task.name] = {key: value[:, :queries] for key, value in task_outputs.items()}
                denoising[name][task.name] = {key: value[:, queries:] for key, value in task_outputs.items()}
                for mask in task.attn_mask(task_outputs).values():
                    attn_mask = mask if attn_mask is None else attn_mask | mask
            if attn_mask is None:
                raise ValueError('Denoising queries need the mask-attention task.')
            attn_mask = attn_mask.detach().clone()
            attn_mask[0, queries:] = noised
            attn_mask = torch.where(torch.all(~attn_mask, dim=-1, keepdim=True), True, attn_mask)
            outputs[name]['attn_mask'] = attn_mask[:, :queries]
            hit_mask = attn_mask.transpose(-2, -1).clone()
            hit_mask[..., queries:] = False  # hits are updated by the matched queries only
            arguments = (layer, x['query_embed'], x['key_embed'], attn_mask, self_mask, hit_mask)
            if torch.is_grad_enabled():
                x['query_embed'], x['key_embed'] = checkpoint(_layer_forward, *arguments, use_reentrant=False)
            else:
                x['query_embed'], x['key_embed'] = _layer_forward(*arguments)
        final = {
            'query_embed': x['query_embed'][:, queries:],
            'key_embed': x['key_embed'],
            'key_valid': x.get('key_valid'),
        }
        denoising['final'] = {task.name: task(final) for task in decoder.tasks}
        model.block_state['denoising'] = {'outputs': denoising, 'truth': truth}
        x['query_embed'] = x['query_embed'][:, :queries]
        x['query_valid'] = x['query_valid'][:, :queries]
        return x, outputs

    decoder.forward = forward


def _denoising_losses(model, record, targets):
    mask_task = next(task for task in model.tasks if task.name == 'flow_sihit_assignment')
    object_task = next(task for task in model.tasks if task.name == 'flow_valid')
    truth = record['truth'][None]
    hit_valid = targets['sihit_valid']
    object_valid = torch.ones(truth.shape[:2], dtype=torch.bool, device=truth.device)
    # Opt-in (round 1b): denoising option skip_loss_layers, e.g. ["layer_0"], drops those layers' dn_ loss terms only;
    # the denoising queries still run through every layer. Absent = every layer (round-1 behaviour).
    skip = set((model.block_options.get('denoising') or {}).get('skip_loss_layers', ()))
    # softmax_ce: the denoising mask loss takes the arm's CE form (loss_variants.install_denoising_ce).
    ce_form = getattr(model, 'loss_variant_denoising', None)
    result = {}
    for layer, tasks in record['outputs'].items():
        if layer in skip:
            continue
        terms = {}
        if mask_task.name in tasks and ce_form is not None:
            terms[mask_task.name] = ce_form(tasks[mask_task.name]['flow_sihit_logit'], truth, hit_valid)
        elif mask_task.name in tasks:
            values = mask_losses(
                tasks[mask_task.name]['flow_sihit_logit'], truth, object_valid, hit_valid, mask_task.null_weight
            )
            terms[mask_task.name] = {key: weight * values[key] for key, weight in mask_task.losses.items()}
        if object_task.name in tasks:
            logit = tasks[object_task.name]['flow_logit'].float()
            terms[object_task.name] = {
                key: weight * F.binary_cross_entropy_with_logits(logit, torch.ones_like(logit))
                for key, weight in object_task.losses.items()
            }
        if terms:
            result[f'dn_{layer}'] = terms
    return result
