"""PU0 round-3 loss building blocks.

Opt-in keys inside the plan's `"blocks"` dict, dispatched from `building_blocks.apply` after the round-1 keys.
Absent = the default model: no module is built, no function or hook is registered, and no RNG draw is made.

New modules are created under `model.blocks_r3` inside a forked RNG seeded with `plan_seed + SEED_OFFSET`, so every
shared parameter of the default model is initialised identically (`building_blocks.shared_parameter_sha256` skips them).
Any block may carry `"enabled": false`: its modules are still built under the forked RNG, while hooks and loss patches
stay off, reproducing the default forward and loss.

Ported loss arms:
  ignore_nontarget: {}
                    Matched mask loss (focal and Dice) ignores hits that belong to no valid target (neither positive
                    nor negative); matching cost and null-object `null_mask_focal` remain unchanged (Protocol
                    Convention 1). Requires the audited mask loss (`repair.safe_reductions`) and rejects
                    `loss_variant` and `denoising`.
  hinge:            {"weight": w, "dim": 32, "radius": 1.0, "negatives": 256}
                    2-layer SiLU projection head on the encoder output; per anchor hit of a training target with >= 2
                    hits, mean squared distance to other hits of its target plus mean relu(radius - d)^2 over its
                    `negatives` nearest hits of other particles (or noise); mean per target, then over targets.
                    Training aid only; head unused at inference.
  oc_aux:           {"weight": w, "dim": 8, "q_min": 0.1, "noise_weight": 1.0}
                    Object condensation (Kieseler, arXiv:2002.03605) on a separate head of the encoder output:
                    beta = sigmoid, q = atanh(beta)^2 + q_min; per target the condensation point is its highest-q hit;
                    attraction q_j q_a |x_j - x_a|^2 over the target's hits, repulsion q_j q_a max(0, 1 - |x_j - x_a|)
                    over all other valid hits, both summed over targets and divided by valid hit count; beta term
                    mean_k (1 - beta_a) + noise_weight * mean beta over noise hits. Training aid only.
  influencer_aux:   {"weight": w, "dim": 12, "margin": 1.0, "negatives": 256}
                    Influencer loss (Murnane, CHEP 2023) on user u and influencer v embeddings from the encoder output:
                    per target attraction = geometric mean over its influencer hits j of the mean over its user hits i
                    of |u_i - v_j|^2; user-influencer repulsion relu(margin - |u_i - v_j|)^2 over the `negatives`
                    nearest users i of other particles (or noise) per influencer j; influencer-influencer repulsion
                    relu(margin - |v_j - v_k|)^2 over influencer pairs of different targets; mean per target.
                    Training aid only.
"""

import weakref

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

KNOWN = {'ignore_nontarget', 'hinge', 'oc_aux', 'influencer_aux'}
EMBED_AUX = ('oc_aux', 'influencer_aux')
MASK_BLOCKS = ('ignore_nontarget',)
SEED_OFFSET = 15485863


def enabled(options, name):
    block = (options or {}).get(name)
    return block is not None and block.get('enabled', True)


def check_composition(options, r1_options, model, config=None):
    kind = getattr(model, 'loss_variant_kind', None)
    mask = [name for name in MASK_BLOCKS if enabled(options, name)]
    if mask and kind is not None:
        raise ValueError(f'Blocks {mask} replace the control mask loss; they do not compose with loss_variant {kind}.')
    if mask and (r1_options or {}).get('denoising') is not None:
        raise ValueError(f'Blocks {mask} do not compose with denoising (its own mask losses).')
    for name in ('hinge',) + EMBED_AUX:
        if enabled(options, name) and 'weight' not in options[name]:
            raise ValueError(f'Block {name} requires an explicit "weight" key.')


def apply(model, options, seed, r1_options=None, config=None):
    """Attach the round-3 loss blocks in `options` (in place). Returns the list of what changed."""
    options = dict(options or {})
    unknown = set(options) - KNOWN
    if unknown:
        raise ValueError(f'Unknown round-3 building blocks: {sorted(unknown)}')
    check_composition(options, r1_options, model, config)
    model.block_options_r3 = options
    model.block_seed_r3 = int(seed)
    model.r3_state = {}
    if not options:
        return []
    dim = model.decoder.dim
    modules = nn.ModuleDict()
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(int(seed) + SEED_OFFSET)
        if 'hinge' in options:
            width = int(options['hinge'].get('dim', 32))
            modules['hinge'] = nn.Sequential(nn.Linear(dim, dim), nn.SiLU(), nn.Linear(dim, width))
        if 'oc_aux' in options:  # beta logit + clustering coordinates
            modules['oc_aux'] = nn.Sequential(
                nn.Linear(dim, dim), nn.SiLU(), nn.Linear(dim, 1 + int(options['oc_aux'].get('dim', 8)))
            )
        if 'influencer_aux' in options:  # user and influencer embeddings
            width = int(options['influencer_aux'].get('dim', 12))
            modules['influencer_aux'] = nn.Sequential(nn.Linear(dim, dim), nn.SiLU(), nn.Linear(dim, 2 * width))
    model.blocks_r3 = modules
    model.encoder._r3_model = weakref.ref(model)
    changed = []
    if enabled(options, 'hinge') or any(enabled(options, name) for name in EMBED_AUX):
        model.encoder.register_forward_hook(_encoder_hook)
    if enabled(options, 'hinge'):
        changed.append('pairwise hinge auxiliary')
    if any(enabled(options, name) for name in MASK_BLOCKS):
        _patch_mask_loss(model, options)
        changed += [name for name in MASK_BLOCKS if enabled(options, name)]
    embed = [name for name in EMBED_AUX if enabled(options, name)]
    changed += embed
    if enabled(options, 'hinge') or embed:
        _patch_aux_loss(model, options)
    return changed


# ---------------------------------------------------------------------------------------------------------------
# Encoder-output auxiliary losses (hinge, oc_aux, influencer_aux)


def _encoder_hook(encoder, args, output):
    model = encoder._r3_model()
    model.r3_state = {'encoder': output}
    return None


def hinge_loss(embedding, targets, radius=1.0, negatives=256):
    """Same-target pairs pulled (squared distance), nearest other hits pushed outside `radius`; per target mean."""
    with torch.autocast(device_type=embedding.device.type, enabled=False):
        z = embedding[0].float()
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
        d2 = torch.cdist(z[anchors], z).square()
        same = owner[anchors][:, None] == owner[None, :]
        itself = anchors[:, None] == torch.arange(hits, device=z.device)[None, :]
        positive = same & ~itself
        pull = (d2 * positive).sum(-1) / positive.sum(-1).clamp_min(1)
        nearest = d2.masked_fill(same, torch.inf).topk(min(int(negatives), hits), dim=-1, largest=False).values
        finite = torch.isfinite(nearest)
        push = F.relu(radius - nearest.clamp_min(0).masked_fill(~finite, radius**2).add(1e-12).sqrt()).square()
        push = (push * finite).sum(-1) / finite.sum(-1).clamp_min(1)
        per_anchor = pull + push
        anchor_owner = owner[anchors]
        count = torch.zeros(truth.shape[0], device=z.device).index_add_(0, anchor_owner, torch.ones_like(per_anchor))
        total = torch.zeros(truth.shape[0], device=z.device).index_add_(0, anchor_owner, per_anchor)
        used = count > 0
        return (total[used] / count[used]).mean()


def oc_loss(beta_logit, coords, targets, q_min=0.1, noise_weight=1.0):
    with torch.autocast(device_type=coords.device.type, enabled=False):
        beta = beta_logit.float().sigmoid().clamp(1e-6, 1 - 1e-4)
        q = torch.atanh(beta).square() + q_min
        x = coords.float()
        hits = targets['sihit_valid'][0]
        valid = targets['particle_valid'][0]
        truth = targets['particle_sihit_valid'][0][valid] & hits[None]
        truth = truth[truth.any(-1)]
        if not truth.shape[0]:
            return x.sum() * 0
        alpha = q[None].expand_as(truth).masked_fill(~truth, -1.0).argmax(-1)  # [K]
        distance = torch.cdist(x, x[alpha]).T  # [K, N]
        q_pair = q[alpha][:, None] * q[None]  # [K, N]
        attract = (q_pair * distance.square() * truth).sum()
        repel = (q_pair * F.relu(1 - distance) * (~truth & hits[None])).sum()
        potential = (attract + repel) / hits.sum().clamp_min(1)
        noise = hits & ~truth.any(0)
        beta_term = (1 - beta[alpha]).mean() + noise_weight * (
            beta[noise].mean() if bool(noise.any()) else beta.sum() * 0
        )
        return potential + beta_term


def influencer_loss(user, influencer, targets, margin=1.0, negatives=256):
    with torch.autocast(device_type=user.device.type, enabled=False):
        u, v = user.float(), influencer.float()
        hits = targets['sihit_valid'][0]
        valid = targets['particle_valid'][0]
        truth = targets['particle_sihit_valid'][0][valid] & hits[None]
        truth = truth[truth.sum(-1) >= 2]
        if not truth.shape[0]:
            return u.sum() * 0
        owner = torch.full((u.shape[0],), -1, dtype=torch.long, device=u.device)
        target_index, hit_index = truth.nonzero(as_tuple=True)
        owner[hit_index] = target_index
        members = hit_index  # influencer hits (all target hits)
        d2 = torch.cdist(u, v[members]).square()  # [N users, M influencers]
        same = owner[:, None] == owner[members][None]
        # attraction: per influencer j, mean over same-target users; geometric mean over the target's influencers
        mean_user = (d2 * same).sum(0) / same.sum(0).clamp_min(1)  # [M]
        log_mean = torch.log(mean_user + 1e-6)
        sizes = torch.bincount(owner[members], minlength=truth.shape[0]).clamp_min(1)
        attract = torch.exp(
            torch.zeros(truth.shape[0], device=u.device).index_add_(0, owner[members], log_mean) / sizes
        )
        # user-influencer repulsion: nearest other-particle users of each influencer
        other = d2.masked_fill(same | ~hits[:, None], torch.inf)
        nearest = other.topk(min(int(negatives), other.shape[0]), dim=0, largest=False).values  # [k, M]
        finite = torch.isfinite(nearest)
        push = F.relu(margin - nearest.clamp_min(0).masked_fill(~finite, margin**2).add(1e-12).sqrt())
        push_user = (
            torch.zeros(truth.shape[0], device=u.device).index_add_(
                0, owner[members], (push * finite).sum(0) / finite.sum(0).clamp_min(1)
            )
            / sizes
        )
        # influencer-influencer repulsion across targets
        vv = torch.cdist(v[members], v[members])
        across = owner[members][:, None] != owner[members][None]
        push_inf = (F.relu(margin - vv) * across).sum(-1) / across.sum(-1).clamp_min(1)
        push_inf = torch.zeros(truth.shape[0], device=u.device).index_add_(0, owner[members], push_inf) / sizes
        return (attract + push_user + push_inf).mean()


def _patch_aux_loss(model, options):
    source = model.loss

    def loss(outputs, targets):
        losses, matched = source(outputs, targets)
        state = model.r3_state
        if enabled(options, 'hinge') and 'encoder' in state:
            block = options['hinge']
            value = hinge_loss(
                model.blocks_r3['hinge'](state['encoder'].float()),
                targets,
                float(block.get('radius', 1.0)),
                int(block.get('negatives', 256)),
            )
            aux = dict(losses.get('aux', {}))
            aux['hinge'] = {'hinge': float(block['weight']) * value}
            losses['aux'] = aux
        for name in EMBED_AUX:
            if enabled(options, name) and 'encoder' in state:
                out = model.blocks_r3[name](state['encoder'].float())[0]
                block = options[name]
                if name == 'oc_aux':
                    value = oc_loss(
                        out[:, 0],
                        out[:, 1:],
                        targets,
                        float(block.get('q_min', 0.1)),
                        float(block.get('noise_weight', 1.0)),
                    )
                else:
                    value = influencer_loss(
                        *out.chunk(2, dim=-1),
                        targets,
                        float(block.get('margin', 1.0)),
                        int(block.get('negatives', 256)),
                    )
                aux = dict(losses.get('aux', {}))
                aux[name] = {name: float(block['weight']) * value}
                losses['aux'] = aux
        return losses, matched

    model.loss = loss


# ---------------------------------------------------------------------------------------------------------------
# Matched mask loss ignoring non-target hits (ignore_nontarget)


def _weighted_terms(logits, truth, hit_mask, null_weight, scale, hit_weight):
    """audited_losses._query_terms with a per-query positive scale [q] and an optional per-hit positive weight [h]."""
    output = logits.float().masked_fill(~hit_mask, 0)
    target = truth.float().masked_fill(~hit_mask, 0)
    probabilities = output.sigmoid()
    positive = scale[:, None] if hit_weight is None else scale[:, None] * hit_weight[None]
    sample_weight = target * positive + null_weight * (1 - target)
    ce = F.binary_cross_entropy_with_logits(output, target, weight=sample_weight, reduction='none')
    pt = probabilities * target + (1 - probabilities) * (1 - target)
    focal = (ce * (1 - pt).square() * hit_mask).sum(-1) / hit_mask.sum(-1).clamp_min(1)
    prediction, target = probabilities * hit_mask, target * hit_mask
    dice = 1 - (2 * (prediction * target).sum(-1) + 1) / (prediction.sum(-1) + target.sum(-1) + 1)
    return focal, dice


def weighted_mask_losses(logits, truth, object_valid, hit_valid, null_weight=1.0, chunk=64, ignore_nontarget=False):
    """chunked_mask_losses with optional ignore_nontarget; with ignore_nontarget=False it computes the same values.
    ignore_nontarget: hits on no valid target drop out of the matched queries' focal and Dice (neither positive nor
    negative); the no-object queries' null term is unchanged."""
    if logits.shape != truth.shape or object_valid.shape != logits.shape[:2] or hit_valid.shape != logits.shape[::2]:
        raise ValueError('Mask, target, object padding and hit padding axes disagree.')
    chunk = int(chunk or logits.shape[1])
    with torch.autocast(device_type=logits.device.type, enabled=False):
        focal_terms, dice_terms = [], []
        for event in range(logits.shape[0]):
            hits = hit_valid[event]
            selected = object_valid[event] & hits.any()
            if not selected.any():
                continue
            queries = selected.nonzero().squeeze(-1)
            if ignore_nontarget:
                hits = hits & truth[event][object_valid[event]].any(0)
            scale = torch.ones(len(queries), dtype=torch.float32, device=logits.device)
            for start in range(0, len(queries), chunk):
                index = queries[start : start + chunk]
                hit_mask = hits[None].expand(len(index), -1)
                focal, dice = checkpoint(
                    _weighted_terms,
                    logits[event, index],
                    truth[event, index],
                    hit_mask,
                    null_weight,
                    scale[start : start + chunk],
                    None,
                    use_reentrant=False,
                )
                focal_terms.append(focal)
                dice_terms.append(dice)
        if not focal_terms:
            zero = logits.float().sum() * 0
            return {'mask_dice': zero, 'mask_focal': zero}
        return {'mask_dice': torch.cat(dice_terms).mean(), 'mask_focal': torch.cat(focal_terms).mean()}


def _patch_mask_loss(model, options):
    from types import MethodType

    from ..audited_losses import mask_losses, task_mask_loss

    task = next(task for task in model.tasks if task.name == 'flow_sihit_assignment')
    if getattr(task.loss, '__func__', None) is not task_mask_loss:
        raise ValueError('Round-3 mask-loss blocks need the audited mask loss (repair.safe_reductions).')

    def loss(self, outputs, targets):
        logits = outputs[self.output_object_hit + '_logit']
        values = weighted_mask_losses(
            logits,
            targets[self.target_object_hit + '_' + self.target_field],
            targets[self.target_object + '_valid'],
            targets[self.input_constituent + '_valid'],
            self.null_weight,
            getattr(self, 'mask_loss_chunk', None),
            enabled(options, 'ignore_nontarget'),
        )
        if set(self.losses) - set(values):
            raise ValueError('Audited mask reductions support only Dice and focal.')
        result = {key: weight * values[key] for key, weight in self.losses.items()}
        if getattr(self, 'null_mask_weight', 0):
            null = mask_losses(
                logits,
                torch.zeros_like(logits),
                ~targets[self.target_object + '_valid'],
                targets[self.input_constituent + '_valid'],
                chunk=getattr(self, 'mask_loss_chunk', None),
            )['mask_focal']
            result['null_mask_focal'] = self.null_mask_weight * null
        return result

    task.loss = MethodType(loss, task)
