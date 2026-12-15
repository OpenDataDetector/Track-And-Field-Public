"""Refiner arm: the frozen TrackFormers-inspired token tracker plus a local MaskFormer Refiner
after AlphaHits (2611.13222, Sec. 4.4-4.6, App. A.1.2), and NMS so each hit is in at most one track.

Plan key `"blocks": {"decoder_free": {"head": "token", ...}, "refiner": {...}}`, dispatched from building_blocks.apply
after litemu_blocks. Absent = this module is not imported and nothing changes.

R1 frozen tracker. `refiner.tracker_checkpoint` (with its file sha256 in `tracker_checkpoint_sha256`) is a run
   checkpoint of the same token plan; its weights are loaded into the freshly built tracker (strict) and every tracker
   parameter is frozen (requires_grad False). The tracker runs in eval mode and without gradient in training as well
   (model.train keeps the tracker modules in eval); only `model.blocks_ref` trains.
R2 candidates and neighbourhoods. Per event, from the tracker's head outputs: predicted token of a hit = per-axis
   argmax (the tracker's exact readout); centres = tokens with at least `min_hits` (the tracker readout's) hits of
   signal probability >= the tracker readout's signal_cut, i.e. exactly the tracker's tracks. Members of the
   neighbourhood of a centre = hits with signal probability >= `member_signal_cut` whose token lies within
   `window` bins of the centre on every axis (half-widths in the plan's axis order, e.g. [1, 1, 2] = 3x3x5 in
   (q/pT, eta, phi); periodic axes wrap); `central_window` replaces it for centres whose eta bin lies inside
   |eta| <= `central_eta` (AlphaHits 3x3x7 in the central region). No preconditioner, no Gate (every centre is
   refined).
R3 Refiner (a local MaskFormer from hepattn blocks). Per member hit: [RMSNorm(frozen encoder embedding), signed bin
   offsets to the centre (argmax and expected bin, periodic axes wrapped), per-axis top probability, signal
   probability, strong flag] -> Linear to `dim`; `hit_layers` hepattn EncoderLayer (self-attention inside the
   neighbourhood); `slots` learned queries (no fixed identity) through `decoder_layers` hepattn
   MaskFormerDecoderLayer (bidirectional cross-attention, mask attention from the previous layer's masks at 0.5);
   heads: existence logit (Linear), hit-slot mask logits (Dense(slot) . hit, as hepattn ObjectHitMaskTask), track
   parameters (Linear to q/pT, sin phi, cos phi, eta). Neighbourhoods of one event form one padded batch.
R4 Loss (AlphaHits): truth objects of a neighbourhood = valid targets with >= `target_min_hits` member hits (the
   `slots` largest); Hungarian matching per neighbourhood and per layer (hepattn Matcher, scipy) with cost
   C_assign + `cost_param` C_param (C_assign = hepattn mask_bce_cost per valid hit; C_param = mean L1 of the
   parameters, left out when the event has no parameters); loss = assign (hepattn mask_bce_loss) + exist (object
   BCE over all slots) + param (smooth L1, matched slots) + track (hepattn mask_dice_loss = soft F1), weights from
   the plan (1, 0.25, 0.20, 0.30), on the input of every decoder layer and the final output (as our MaskFormer).
R5 Readout (eval): proposals = slots with existence probability >= `exist_cut`, hits = members with mask probability
   >= `mask_cut`, score = existence probability (`rank` "exist") or existence x proposal size ("exist_x_hits");
   NMS: proposals in decreasing score, each takes its hits not yet
   assigned and is kept when at least `min_hits` and at least `keep_fraction` of its hits are free; each hit is in at
   most one track. The forward returns litemu_blocks.pseudo_outputs of that assignment, so the unchanged writer,
   in-loop ACTS validation, infer_ckpt.py and scoring run unchanged. `identity: true` replaces the network by the
   identity refiner (one proposal per centre = the centre token's strong hits), which reproduces the tracker's tracks.
AlphaHits-faithful tracker (only when the token head has the charge head): centres = the
   tracker's candidates from litemu_blocks.candidates (after the charge-aware preconditioner when the tracker readout
   has `precondition`), each with its token code and charge sign; split candidates share a code and so a window.
   Three more features per member: charge probability, the centre's charge sign, and whether the hit is in the
   centre's candidate (split candidates are told apart by it). The identity refiner returns the candidates, i.e. the
   preconditioned tracker readout.
"""

import hashlib

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

KNOWN = {'refiner'}
SEED_OFFSET = 130363
DEFAULT_READOUT = {'exist_cut': 0.5, 'mask_cut': 0.5, 'min_hits': 3, 'keep_fraction': 0.5, 'rank': 'exist'}
DEFAULTS = {
    'window': [1, 1, 2],
    'central_window': [1, 1, 3],
    'central_eta': 1.0,
    'member_signal_cut': 0.5,
    'slots': 32,
    'dim': 128,
    'heads': 8,
    'hit_layers': 2,
    'decoder_layers': 3,
    'target_min_hits': 3,
    'weights': {'assign': 1.0, 'exist': 0.25, 'param': 0.20, 'track': 0.30},
    'cost_param': 0.2,
    'mask_attention': True,
    'identity': False,
}
REQUIRED = ('tracker_checkpoint', 'tracker_checkpoint_sha256')
EXTRA_FEATURES = 11  # 3 argmax offsets, 3 expected offsets, 3 top probabilities, signal probability, strong flag
CHARGE_FEATURES = 3  # AlphaHits-faithful tracker: charge probability, centre charge sign, in the centre's candidate


def file_sha256(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as stream:
        for block in iter(lambda: stream.read(1 << 24), b''):
            digest.update(block)
    return digest.hexdigest()


def released_members(sha256):
    """Bundle members of models/manifest.json exported from the checkpoint with this sha256 (`source_sha256`): the
    released weights of a frozen tracker. [(artifact id, member record)]."""
    from tracking_core.released_models import Manifest

    found = []
    for name, record in Manifest().artifacts.items():
        for member in record.get('members') or ():
            if member.get('source_sha256') == sha256:
                found.append((name, member))
    return found


def accepted_sha256(spec):
    """sha256 of the files accepted as the frozen tracker: the plan's checkpoint and its released weights export
    (same tensors, optimizer and loop state removed; the strict load below checks every key and shape)."""
    return {spec['tracker_checkpoint_sha256']} | {
        member['sha256'] for _, member in released_members(spec['tracker_checkpoint_sha256'])
    }


def resolve_tracker(spec, source, out):
    """{'path', 'sha256', 'origin'} of the frozen tracker of a Refiner plan: `source` (a file, or a checkpoint bundle
    .tar from which the member <tracker_run>.weights.ckpt is extracted into <out>/tracker) or else the plan's
    tracker_checkpoint path. Raises unless its sha256 is accepted (accepted_sha256)."""
    from pathlib import Path

    path = Path(source) if source is not None else Path(spec['tracker_checkpoint'])
    if not path.is_file():
        members = released_members(spec['tracker_checkpoint_sha256'])
        names = ', '.join(f"{member['member']} of {name}" for name, member in members) or 'none'
        raise FileNotFoundError(
            f'The frozen tracker {path} is not here. Pass --tracker-checkpoint with it or with its '
            f'released weights ({names}; python scripts/models.py fetch <id>).'
        )
    if path.suffix == '.tar':
        import tarfile

        member = f"{spec['tracker_run']}.weights.ckpt"
        target = Path(out) / 'tracker' / member
        if not target.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            with tarfile.open(path) as archive:
                stream = archive.extractfile(member)
                if stream is None:
                    raise ValueError(f'{path} has no member {member}.')
                temporary = target.with_suffix('.part')
                with stream, temporary.open('wb') as handle:
                    for block in iter(lambda: stream.read(1 << 24), b''):
                        handle.write(block)
                temporary.replace(target)
        path = target
    digest = file_sha256(path)
    if digest not in accepted_sha256(spec):
        raise ValueError(f'{path} (sha256 {digest}) is neither the plan\'s tracker_checkpoint nor its released export.')
    origin = 'plan checkpoint' if digest == spec['tracker_checkpoint_sha256'] else 'released weights export'
    return {'path': str(path), 'sha256': digest, 'origin': origin}


def validate(spec):
    unknown = set(spec) - set(DEFAULTS) - set(REQUIRED) - {'readout', 'enabled', 'tracker_run'}
    if unknown:
        raise ValueError(f'Unknown refiner keys {sorted(unknown)}.')
    if not spec.get('identity') and any(key not in spec for key in REQUIRED):
        raise ValueError(f'The refiner needs {REQUIRED}.')
    full = {**DEFAULTS, **{k: v for k, v in spec.items() if k != 'readout'}}
    full['weights'] = {**DEFAULTS['weights'], **(spec.get('weights') or {})}
    if set(full['weights']) != set(DEFAULTS['weights']):
        raise ValueError(f'refiner.weights keys are {sorted(DEFAULTS["weights"])}.')
    readout = {**DEFAULT_READOUT, **(spec.get('readout') or {})}
    if set(readout) != set(DEFAULT_READOUT):
        raise ValueError(f'Unknown refiner readout keys {sorted(set(readout) - set(DEFAULT_READOUT))}.')
    if readout['rank'] not in ('exist', 'exist_x_hits'):
        raise ValueError('refiner readout rank is "exist" or "exist_x_hits".')
    full['readout'] = readout
    return full


# ------------------------------------------------------------------------------------------------------ network
class Refiner(nn.Module):
    """Local MaskFormer over the hits of a batch of neighbourhoods (see R3)."""

    def __init__(self, encoder_dim, spec, extra_features=EXTRA_FEATURES):
        super().__init__()
        from hepattn.models.decoder import MaskFormerDecoderLayer
        from hepattn.models.dense import Dense
        from hepattn.models.encoder import EncoderLayer

        dim, heads = int(spec['dim']), int(spec['heads'])
        layer = {
            'dim': dim,
            'norm': 'RMSNorm',
            'hybrid_norm': True,
            'dense_kwargs': {'activation': 'SwiGLU'},
            'attn_kwargs': {'attn_type': 'torch', 'num_heads': heads},
        }
        self.encoder_norm = nn.RMSNorm(encoder_dim)
        self.input = nn.Linear(encoder_dim + extra_features, dim)
        self.hit_layers = nn.ModuleList(
            [
                EncoderLayer(depth=i, **{**layer, 'attn_kwargs': dict(layer['attn_kwargs'])})
                for i in range(int(spec['hit_layers']))
            ]
        )
        self.decoder_layers = nn.ModuleList(
            [MaskFormerDecoderLayer(depth=i, **layer) for i in range(int(spec['decoder_layers']))]
        )
        self.slots = nn.Parameter(torch.randn(int(spec['slots']), dim))
        self.exist = nn.Linear(dim, 1)
        self.mask_net = Dense(dim, dim)
        self.param = nn.Linear(dim, 4)
        self.mask_attention = bool(spec['mask_attention'])

    def heads(self, q, kv, valid):
        mask = torch.einsum('bnc,bmc->bnm', self.mask_net(q), kv)
        mask = mask.masked_fill(~valid[:, None, :], torch.finfo(mask.dtype).min)
        return {'exist': self.exist(q).squeeze(-1), 'mask': mask, 'param': self.param(q)}

    def forward(self, encoder, extra, valid):
        """encoder [K, H, E], extra [K, H, EXTRA_FEATURES], valid [K, H] -> list of per-layer outputs (last = final)."""
        kv = self.input(torch.cat([self.encoder_norm(encoder), extra.to(encoder.dtype)], dim=-1))
        pair = valid[:, :, None] & valid[:, None, :]
        pair = pair | ~valid[:, :, None]  # padded rows attend everywhere (finite, never read)
        for block in self.hit_layers:
            kv = block(kv, attn_mask=pair)
        q = self.slots.to(kv.dtype).expand(kv.shape[0], -1, -1)
        outputs = []
        for block in self.decoder_layers:
            out = self.heads(q, kv, valid)
            outputs.append(out)
            attn = valid[:, None, :].expand(-1, q.shape[1], -1)
            if self.mask_attention:
                attn = (out['mask'].detach().float().sigmoid() >= 0.5) & attn
                attn = torch.where(attn.any(-1, keepdim=True), attn, valid[:, None, :])
            transpose = attn.transpose(-2, -1)
            transpose = torch.where(transpose.any(-1, keepdim=True), transpose, torch.ones_like(transpose))
            q, kv = block(q, kv, attn_mask=attn, attn_mask_transpose=transpose)
        outputs.append(self.heads(q, kv, valid))
        return outputs


# ------------------------------------------------------------------------------------------------------ install
def apply(model, options, load_tracker=True):
    options = dict(options or {})
    if set(options) - KNOWN:
        raise ValueError(f'Unknown refiner blocks: {sorted(set(options) - KNOWN)}')
    spec = validate(options['refiner'])
    le2 = getattr(model, 'le2_spec', None)
    if not le2 or le2['head'] != 'token' or le2['token'].get('joint'):
        raise ValueError('The refiner needs the factorised decoder_free token head.')
    if le2['readout']['grouping'] != 'exact':
        raise ValueError('The refiner centres are the exact-token tracks.')
    axes = le2['token']['axes']
    for key in ('window', 'central_window'):
        if len(spec[key]) != len(axes) or any(int(v) < 0 for v in spec[key]):
            raise ValueError(f'refiner.{key} needs one non-negative half-width per token axis.')
    if not spec['identity'] and load_tracker:  # inference: the checkpoint being loaded holds the tracker weights
        path = spec['tracker_checkpoint']
        if file_sha256(path) not in accepted_sha256(spec):
            raise ValueError(
                'refiner.tracker_checkpoint is neither the checkpoint of its sha256 nor its released weights export.'
            )
        state = torch.load(path, map_location='cpu', weights_only=False)
        model.load_state_dict(
            {k.removeprefix('model.'): v for k, v in state['state_dict'].items() if k.startswith('model.')}, strict=True
        )
        del state
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    frozen = [name for name, _ in model.named_children()]
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(int(model.block_seed) + SEED_OFFSET)
        charged = bool(le2['token'].get('charge_weight'))
        model.blocks_ref = Refiner(model.decoder.dim, spec, EXTRA_FEATURES + (CHARGE_FEATURES if charged else 0))
    model.ref_spec = spec
    model.ref_state = {}
    model.ref_axes = axis_tables(axes, spec)
    from hepattn.models.matcher import Matcher

    model.ref_matcher = Matcher(default_solver='scipy', adaptive_solver=False)
    tracker_forward = model.forward

    def train(mode=True):
        nn.Module.train(model, mode)
        for name in frozen:
            getattr(model, name).eval()
        return model

    def forward(inputs):
        with torch.no_grad():
            tracker_forward(inputs)  # input nets, frozen encoder, token head (eval-mode modules, no gradient)
        head, encoder = model.le2_state['head'], model.le2_state['encoder']
        nb = neighbourhoods(model, head)
        outputs = (
            []
            if spec['identity'] or nb['centres'] == 0
            else model.blocks_ref(encoder[0][nb['index']].detach(), nb['extra'], nb['valid'])
        )
        model.ref_state = {'nb': nb, 'outputs': outputs}
        if model.training:
            return {'final': {}}
        from .litemu_blocks import pseudo_outputs

        assignment = readout_assignment(model, model.ref_state, inputs, spec['readout'])
        return {'final': pseudo_outputs(assignment, encoder.device)}

    def loss(outputs, targets):
        return refiner_loss(model, model.ref_state, targets), targets

    model.train = train
    model.forward = forward
    model.loss = loss
    model.train(model.training)
    return [
        'frozen token tracker' + ('' if spec['identity'] else f' ({spec["tracker_checkpoint"]})'),
        'identity refiner' if spec['identity'] else 'local MaskFormer Refiner',
        'NMS readout',
    ]


def axis_tables(axes, spec):
    """Per axis: number of bins, periodic flag; per eta bin: central flag (|eta| <= central_eta inside the bin)."""
    sizes = [len(a['edges']) + 1 for a in axes]
    periodic = [bool(a.get('periodic')) for a in axes]
    central = None
    for i, axis in enumerate(axes):
        if axis['name'] == 'eta':
            edges = np.asarray(axis['edges'], dtype=np.float64)
            low = np.concatenate([[-np.inf], edges])
            high = np.concatenate([edges, [np.inf]])
            central = (i, torch.as_tensor((low >= -spec['central_eta']) & (high <= spec['central_eta'])))
    return {'sizes': sizes, 'periodic': periodic, 'central': central}


# ------------------------------------------------------------------------------------------------ neighbourhoods
@torch.no_grad()
def neighbourhoods(model, head):
    """Centres, members and refiner input features of one event (R2)."""
    spec, le2, tables = model.ref_spec, model.le2_spec, model.ref_axes
    readout = le2['readout']
    sizes, periodic = tables['sizes'], tables['periodic']
    signal = head['signal_logit'].float().sigmoid()
    logits = head['token_logits'].float()
    device = signal.device
    codes, probs, start = [], [], 0
    for size in sizes:
        part = logits[:, start : start + size]
        codes.append(part.argmax(-1))
        probs.append(part.softmax(-1))
        start += size
    code = torch.stack(codes, -1)  # [N, A]
    strong = signal >= readout['signal_cut']
    charged = 'charge_logit' in head
    if charged:  # AlphaHits-faithful tracker: the (preconditioned) candidates are the centres
        from .litemu_blocks import candidates

        found = candidates(
            le2['token'],
            signal.cpu().numpy(),
            logits.cpu().numpy(),
            head['charge_logit'].float().cpu().numpy(),
            readout,
        )
        centres = torch.as_tensor([c for _, c, _ in found], dtype=torch.long, device=device).reshape(-1, len(sizes))
        centre_sign = torch.as_tensor([q for _, _, q in found], dtype=torch.float32, device=device)
        candidate = torch.zeros((len(found), signal.shape[0]), dtype=torch.bool, device=device)
        for k, (hits, _, _) in enumerate(found):
            candidate[k, torch.as_tensor(hits, dtype=torch.long, device=device)] = True
    else:
        tokens, counts = torch.unique(code[strong], dim=0, return_counts=True)
        centres = tokens[counts >= int(readout['min_hits'])]  # [K, A], lexicographic order
    members = torch.nonzero(signal >= spec['member_signal_cut']).squeeze(-1)  # [M]
    result = {
        'centres': int(centres.shape[0]),
        'centre_codes': centres,
        'code': code,
        'strong': strong,
        'members': members,
    }
    if charged:
        result['candidate'] = candidate
    if centres.shape[0] == 0 or members.numel() == 0:
        width = EXTRA_FEATURES + (CHARGE_FEATURES if charged else 0)
        result.update(
            index=torch.zeros((0, 1), dtype=torch.long, device=device),
            valid=torch.zeros((0, 1), dtype=torch.bool, device=device),
            extra=torch.zeros((0, 1, width), device=device),
            centres=0,
        )
        return result
    half = torch.as_tensor(spec['window'], device=device).expand(centres.shape[0], -1).clone()
    if tables['central'] is not None:
        axis, flags = tables['central']
        central = flags.to(device)[centres[:, axis]]
        half[central] = torch.as_tensor(spec['central_window'], device=device)
    size_t = torch.as_tensor(sizes, device=device)
    period = torch.as_tensor(periodic, device=device)
    delta = code[members][None] - centres[:, None]  # [K, M, A] signed bin offsets
    wrapped = torch.remainder(delta + size_t // 2, size_t) - size_t // 2
    delta = torch.where(period, wrapped, delta)
    inside = (delta.abs() <= half[:, None]).all(-1)  # [K, M]
    width = int(inside.sum(-1).max())
    order = torch.argsort((~inside).int(), dim=-1, stable=True)[:, :width]  # members inside first, in order
    valid = torch.gather(inside, 1, order)
    index = members[order]  # [K, H] hit index (padding rows point at a member, masked by valid)
    # features: signed argmax offsets, expected-bin offsets, top probabilities, signal, strong
    expected = []
    for i, (size, p) in enumerate(zip(sizes, probs, strict=True)):
        if periodic[i]:
            angle = 2 * torch.pi * torch.arange(size, device=device) / size
            mean = torch.atan2(p @ torch.sin(angle), p @ torch.cos(angle)) * size / (2 * torch.pi)
            expected.append(mean)
        else:
            expected.append(p @ torch.arange(size, device=device, dtype=p.dtype))
    expected = torch.stack(expected, -1)  # [N, A]
    soft = expected[index] - centres[:, None].float()
    soft_wrapped = torch.remainder(soft + size_t / 2, size_t) - size_t / 2
    soft = torch.where(period, soft_wrapped, soft)
    hard = torch.gather(delta, 1, order[..., None].expand(-1, -1, delta.shape[-1])).float()
    top = torch.stack([p.max(-1).values for p in probs], -1)[index]
    extra = torch.cat([hard, soft, top, signal[index][..., None], strong[index][..., None].float()], dim=-1)
    if charged:
        charge = head['charge_logit'].float().sigmoid()
        inside_candidate = torch.gather(candidate, 1, index)
        extra = torch.cat(
            [
                extra,
                charge[index][..., None],
                centre_sign[:, None, None].expand(-1, index.shape[1], 1),
                inside_candidate[..., None].float(),
            ],
            dim=-1,
        )
    extra = extra * valid[..., None]
    result.update(index=index, valid=valid, extra=extra)
    return result


# ---------------------------------------------------------------------------------------------------------- loss
def _zero(model):
    return sum(p.sum() for p in model.blocks_ref.parameters()) * 0.0


def neighbourhood_truth(model, nb, targets):
    """[K, S, H] truth masks, [K, S] valid, [K, S, 4] parameters (or None) of the truth objects of each
    neighbourhood (R4), objects in decreasing member count."""
    from .litemu_blocks import hit_owner

    slots, low = int(model.ref_spec['slots']), int(model.ref_spec['target_min_hits'])
    owner = hit_owner(targets)
    local = torch.where(nb['valid'], owner[nb['index']], torch.full_like(nb['index'], -1))  # [K, H]
    targets_n = int(targets['particle_valid'].shape[-1])
    count = torch.zeros((local.shape[0], targets_n + 1), device=local.device, dtype=torch.long)
    count.scatter_add_(1, (local + 1).clamp_min(0), torch.ones_like(local))
    count = count[:, 1:]  # [K, T]
    count = torch.where(count >= low, count, torch.zeros_like(count))
    top = torch.topk(count, min(slots, targets_n), dim=-1)
    ids, valid = top.indices, top.values > 0  # [K, s]
    if ids.shape[1] < slots:
        pad = slots - ids.shape[1]
        ids = F.pad(ids, (0, pad))
        valid = F.pad(valid, (0, pad))
    masks = (local[:, None, :] == ids[:, :, None]) & valid[:, :, None] & nb['valid'][:, None, :]
    params = None
    if 'particle_parameters' in targets:
        raw = targets['particle_parameters'][0].float()  # q/pT, sin phi, cos phi, eta, z0
        params = raw[ids][..., :4]
    return masks.float(), valid, params


def refiner_loss(model, state, targets):
    from hepattn.models.loss import mask_bce_cost, mask_bce_loss, mask_dice_loss

    spec, nb, outputs = model.ref_spec, state['nb'], state['outputs']
    weights = spec['weights']
    if spec['identity'] or not outputs:
        return {'final': {'refiner': {'assign': _zero(model)}}}
    with torch.autocast(device_type=targets['sihit_valid'].device.type, enabled=False):
        truth, valid, params = neighbourhood_truth(model, nb, targets)
        hits = nb['valid']
        counts = hits.float().sum(-1).clamp_min(1)  # [K]
        losses = {}
        names = [f'layer_{i}' for i in range(len(outputs) - 1)] + ['final']
        for name, out in zip(names, outputs, strict=True):
            mask = out['mask'].float().clamp(-100, 100)
            exist, param = out['exist'].float(), out['param'].float()
            cost = mask_bce_cost(mask, truth, input_pad_mask=hits.float()) / counts[:, None, None]
            if params is not None and weights['param']:
                cost = cost + spec['cost_param'] * (param[:, :, None] - params[:, None]).abs().mean(-1)
            cost = torch.where(valid[:, None, :], cost, torch.zeros_like(cost))
            order = model.ref_matcher(cost, valid).to(mask.device)  # [K, S]: slot matched to truth object t
            pick = order.long()
            mask = torch.gather(mask, 1, pick[..., None].expand_as(mask))
            exist = torch.gather(exist, 1, pick)
            param = torch.gather(param, 1, pick[..., None].expand_as(param))
            terms = {'exist': weights['exist'] * F.binary_cross_entropy_with_logits(exist, valid.float())}
            if bool(valid.any()):
                k = valid.nonzero()[:, 0]
                pad = hits[k].float()
                pred, true = mask[valid][:, None], truth[valid][:, None]
                terms['assign'] = weights['assign'] * mask_bce_loss(pred, true, input_pad_mask=pad)
                terms['track'] = weights['track'] * mask_dice_loss(pred, true, input_pad_mask=pad)
                if params is not None and weights['param']:
                    terms['param'] = weights['param'] * F.smooth_l1_loss(param[valid], params[valid])
            else:
                terms['assign'] = mask.sum() * 0.0
            losses[name] = {'refiner': terms}
    return losses


# ------------------------------------------------------------------------------------------------------- readout
def proposals(model, state, readout):
    """List of (score, hit indices) of one event (numpy), before NMS."""
    spec, nb, outputs = model.ref_spec, state['nb'], state['outputs']
    if nb['centres'] == 0:
        return []
    if spec['identity'] and 'candidate' in nb:  # AlphaHits-faithful tracker: the candidates themselves
        return [(1.0, torch.nonzero(row).squeeze(-1).cpu().numpy()) for row in nb['candidate']]
    if spec['identity']:
        code, strong = nb['code'], nb['strong']
        found = []
        for centre in nb['centre_codes']:
            hits = torch.nonzero(strong & (code == centre).all(-1)).squeeze(-1)
            found.append((1.0, hits.cpu().numpy()))
        return found
    final = outputs[-1]
    exist = final['exist'].float().sigmoid().cpu().numpy()  # [K, S]
    member = ((final['mask'].float().sigmoid() >= readout['mask_cut']) & nb['valid'][:, None]).cpu().numpy()
    index = nb['index'].cpu().numpy()
    found = []
    for k, s in zip(*np.nonzero(exist >= readout['exist_cut']), strict=True):
        found.append((float(exist[k, s]), index[k][member[k, s]]))
    return found


def nms(found, hits, readout):
    """Greedy NMS (R5): [N] track id per hit, -1 unassigned."""
    from .litemu_blocks import keep_large

    assignment = np.full(hits, -1, dtype=np.int64)
    if readout.get('rank', 'exist') == 'exist':
        order = sorted(range(len(found)), key=lambda i: -found[i][0])  # stable: ties keep proposal order
    else:  # existence probability times proposal size: complete tracks before their fragments
        order = sorted(range(len(found)), key=lambda i: -found[i][0] * len(found[i][1]))
    label = 0
    for i in order:
        members = np.unique(found[i][1])
        if not len(members):
            continue
        free = members[assignment[members] < 0]
        if len(free) >= int(readout['min_hits']) and len(free) >= float(readout['keep_fraction']) * len(members):
            assignment[free] = label
            label += 1
    return keep_large(assignment, readout['min_hits'])


@torch.no_grad()
def readout_assignment(model, state, inputs, readout):
    readout = {**DEFAULT_READOUT, **(readout or {})}
    return nms(proposals(model, state, readout), int(inputs['sihit_valid'].shape[1]), readout)
