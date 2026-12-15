"""Literature emulation round 2: decoder-free track finders built from the encoder.

Plan key `"blocks": {"decoder_free": {...}}`, dispatched from building_blocks.apply after every other block. Absent =
this module is not imported and nothing changes.

X1 decoder-free training path. The query decoder runs no layer (`decoder.decoder_layers` is emptied after the model
   is built and seeded, so every remaining parameter keeps its default initial value) and there is no Hungarian
   matching: `model.loss` is the encoder objective of the head below at weight 1, nothing else. The hepattn final
   tasks still run on the 256 initial queries (a few small matrix products) but their outputs are discarded.
X2 clustering writers. In eval mode the forward returns, in place of the decoder's final outputs, one pseudo query per
   reconstructed cluster: object logit +10 and mask logit +10 on the cluster's hits, -10 elsewhere. The unchanged
   writer (prediction_writer.assign_hits, object 0.3, mask 0.5, legacy exclusive) then writes exactly the cluster
   assignment, so in-loop ACTS validation, end-of-run inference (infer_ckpt.py) and scoring run unchanged.
   Clusters with fewer than `min_hits` hits are dropped (their hits stay unassigned).

Heads (`"head"`), each a new module under `model.blocks_le2` created inside a forked RNG seeded with seed + SEED_OFFSET:

  "oc":    object condensation (Kieseler 2002.03605; Lieret, DeZoort 2312.03823). Head = Linear-SiLU-Linear to
           (beta logit, `oc.dim` coordinates); loss = blocks_r3.oc_loss (the oc_aux loss, q_min, noise_weight) at
           weight 1. Readout `{"t_beta", "t_d", "min_hits"}`: hits in decreasing beta; a hit with beta >= t_beta that
           is not yet assigned becomes a condensation point and takes every unassigned hit within t_d (Euclidean,
           cluster space).
  "edge":  edge classification (Exa.TrkX 2103.06995, GNN4ITk). The RelationalEncoder (EdgeGeo) forward is replaced
           by an identical copy that also keeps its last-layer edge state. Head = MLP([LN(h_receiver), LN(h_sender),
           edge state]) -> logit on every non-self attention edge (the module-map graph in both directions). Label:
           both hits belong to the same valid target. Loss = BCE (`edge.pos_weight` on true edges), mean over edges.
           Readout `{"cut", "junction", "min_hits"}`: undirected score = mean of the two directions' probabilities;
           edges with score > cut; with junction true an edge (a -> b, a closer to the origin in sqrt(r^2 + z^2)) is
           kept only if it is a's best outgoing and b's best incoming edge (junction removal); tracks = connected
           components.
  "token": per-hit binned-token head (AlphaHits 2611.13222; TrackFormers EncCla 2407.07179). Per hit of a valid
           target, the target's parameters (pilot.data.param_sidecars: q/pT, phi, eta, and p = cosh(eta)/|q/pT|,
           q = sign(q/pT)) are binned on fixed edges given in the plan (`token.axes`: list of {"name", "edges",
           "periodic"}). `token.joint` false: one softmax per axis (factorised codebook; token = the tuple of argmaxes);
           true: one softmax over the product of the axes (EncCla classes). `token.smoothing` s: the target puts 1 - s
           on the true bin and s on its neighbour bins (split evenly; periodic axes wrap; factorised only). A signal
           logit per hit (BCE, target: hit on a valid target, weight `token.signal_weight`) selects the hits that get a
           token. Readout `{"signal_cut", "grouping", "eps", "min_hits"}`: hits with signal probability >= signal_cut;
           grouping "exact" = hits with the same token form a track; "dbscan" (factorised only) = DBSCAN (min_samples
           1) with radius eps on the expected bin coordinate of every axis (periodic axes as a circle of the same
           circumference in bin units).

AlphaHits-faithful token head (every key absent = the token head above, unchanged):
  axis name "pt" (1 / |q/pT|) in `token.axes`; per-axis `"smoothing"` (overrides `token.smoothing` on that axis:
  AlphaHits' neighbour-smoothed ordinal CE, 0.04 / 0.06 / 0.08) and `"class_weights"` (one weight per bin: the per-hit
  CE is weighted by the weight of its true bin, sum(w ce) / sum(w); AlphaHits weights the pT axis); `token.reduce`
  "mean" (L_token = mean of the axes, AlphaHits App. A.1.1; default "sum"); `token.token_weight` (default 1);
  `token.charge_weight` w_q: one more head output, the charge-sign logit, BCE on hits of valid targets (target q > 0),
  weight w_q; `token.regression` {"weight", "delta", "mean", "std"}: four more outputs, Huber (delta) on the
  standardised (log pT, eta, sin phi, cos phi) of the hit's target, hits of valid targets, mean over the four, weight.
  Head output order: signal, token logits, [charge], [regression].
  Readout `"precondition"` {"confidence", "split_fraction", "split_min", "merge_max", "merge_min_target",
  "merge_ratio", "prefer_ratio"} (needs the charge head): AlphaHits' charge-aware preconditioner (App. A.1.2) on the
  exact-token candidates, see `candidates`.

Readouts at inference only: `readout_assignment(model, state, inputs, readout)` re-clusters stored head outputs
with other readout parameters (litemu2/readout_grid.py). `install_oc_readout(model, readout)` gives an existing
oc_aux checkpoint (blocks_r3) the OC readout in place of its decoder output (inference only).
"""

import math
import types
import weakref

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

KNOWN = {'decoder_free'}
HEADS = ('oc', 'edge', 'token')
SEED_OFFSET = 104729
PSEUDO_LOGIT = 10.0
DEFAULT_READOUT = {
    'oc': {'t_beta': 0.5, 't_d': 0.5, 'min_hits': 3},
    'edge': {'cut': 0.5, 'junction': True, 'min_hits': 3},
    'token': {'signal_cut': 0.5, 'grouping': 'exact', 'eps': 1.0, 'min_hits': 3},
}
AXES = ('qpt', 'phi', 'eta', 'p', 'q', 'pt')
PRECONDITION = {
    'confidence': 0.8,
    'split_fraction': 0.5,
    'split_min': 2,
    'merge_max': 2,
    'merge_min_target': 4,
    'merge_ratio': 2.0,
    'prefer_ratio': 2.0,
}


def enabled(options, name='decoder_free'):
    block = (options or {}).get(name)
    return block is not None and block.get('enabled', True)


def needs_parameters(blocks):
    """True when the plan's blocks need targets['particle_parameters'] (the token head)."""
    spec = (blocks or {}).get('decoder_free')
    return bool(spec) and spec.get('head') == 'token'


def validate(spec):
    head = spec.get('head')
    if head not in HEADS:
        raise ValueError(f'decoder_free.head must be one of {HEADS}.')
    unknown = set(spec) - {'head', 'enabled', head, 'readout'}
    if unknown:
        raise ValueError(f'Unknown decoder_free keys {sorted(unknown)}.')
    readout = {**DEFAULT_READOUT[head], **(spec.get('readout') or {})}
    extra = {'precondition'} if head == 'token' else set()
    if set(readout) - set(DEFAULT_READOUT[head]) - extra:
        raise ValueError(f'Unknown {head} readout keys {sorted(set(readout) - set(DEFAULT_READOUT[head]))}.')
    if head == 'token':
        token = spec.get('token') or {}
        axes = token.get('axes')
        if not axes or any(a.get('name') not in AXES or not isinstance(a.get('edges'), list) for a in axes):
            raise ValueError(f'token.axes must list {{"name" in {AXES}, "edges": [...]}}.')
        for a in axes:
            if list(a['edges']) != sorted(a['edges']):
                raise ValueError(f'token axis {a["name"]}: edges must be sorted.')
        if token.get('joint') and float(token.get('smoothing', 0)):
            raise ValueError('token smoothing is defined for the factorised codebook only.')
        if readout['grouping'] not in ('exact', 'dbscan') or (readout['grouping'] == 'dbscan' and token.get('joint')):
            raise ValueError('token grouping is "exact" or (factorised only) "dbscan".')
        validate_alphahits(token, readout)
    return readout


def validate_alphahits(token, readout):
    """Checks of the AlphaHits-faithful token keys (module doc); nothing to check when they are absent."""
    known = {'axes', 'joint', 'smoothing', 'signal_weight', 'reduce', 'token_weight', 'charge_weight', 'regression'}
    if set(token) - known:
        raise ValueError(f'Unknown token keys {sorted(set(token) - known)}.')
    for a in token['axes']:
        if set(a) - {'name', 'edges', 'periodic', 'smoothing', 'class_weights'}:
            raise ValueError(f'Unknown token axis keys {sorted(set(a) - {"name", "edges", "periodic"})}.')
        if 'class_weights' in a and len(a['class_weights']) != len(a['edges']) + 1:
            raise ValueError(f'token axis {a["name"]}: one class weight per bin.')
        if ('smoothing' in a or 'class_weights' in a) and token.get('joint'):
            raise ValueError('per-axis smoothing and class weights are defined for the factorised codebook only.')
    if token.get('reduce', 'sum') not in ('sum', 'mean'):
        raise ValueError('token.reduce is "sum" or "mean".')
    regression = token.get('regression')
    if regression is not None and (
        set(regression) != {'weight', 'delta', 'mean', 'std'}
        or len(regression['mean']) != 4
        or len(regression['std']) != 4
    ):
        raise ValueError('token.regression needs weight, delta, mean[4], std[4].')
    pre = readout.get('precondition')
    if pre is not None:
        if not token.get('charge_weight'):
            raise ValueError('the preconditioner needs the charge head (token.charge_weight).')
        if readout['grouping'] != 'exact' or token.get('joint'):
            raise ValueError('the preconditioner works on the exact factorised-token candidates.')
        if set(pre) - set(PRECONDITION):
            raise ValueError(f'Unknown precondition keys {sorted(set(pre) - set(PRECONDITION))}.')


def head_extras(token):
    """Number of extra head outputs after the token logits: charge (1), regression (4)."""
    return (1 if token.get('charge_weight') else 0) + (4 if token.get('regression') is not None else 0)


def apply(model, options):
    """Install the decoder-free head (in place). Returns the list of what changed."""
    options = dict(options or {})
    if set(options) - KNOWN:
        raise ValueError(f'Unknown literature-emulation blocks: {sorted(set(options) - KNOWN)}')
    spec = options['decoder_free']
    readout = validate(spec)
    head = spec['head']
    seed = int(model.block_seed)
    dim = model.decoder.dim
    if getattr(model, 'block_options', None) or getattr(model, 'block_options_r3', None):
        raise ValueError('decoder_free replaces the loss; it does not compose with other loss blocks.')
    if getattr(model, 'loss_variant_kind', None) is not None:
        raise ValueError('decoder_free does not compose with loss_variant.')
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed + SEED_OFFSET)
        modules = nn.ModuleDict()
        if head == 'oc':
            modules['oc'] = nn.Sequential(
                nn.Linear(dim, dim), nn.SiLU(), nn.Linear(dim, 1 + int(spec['oc'].get('dim', 8)))
            )
        elif head == 'edge':
            from ..relational_encoder import RelationalEncoder

            if type(model.encoder) is not RelationalEncoder or 'forward' in model.encoder.__dict__:
                raise ValueError('The edge head needs the EdgeGeo RelationalEncoder with its own forward.')
            width = int((spec.get('edge') or {}).get('hidden', 128))
            modules['edge_norm'] = nn.LayerNorm(dim)
            modules['edge'] = nn.Sequential(
                nn.Linear(2 * dim + model.encoder.edge_dim, width),
                nn.SiLU(),
                nn.Linear(width, width),
                nn.SiLU(),
                nn.Linear(width, 1),
            )
            model.encoder.forward = types.MethodType(_relational_forward_with_state, model.encoder)
        else:
            token = spec['token']
            sizes = [len(a['edges']) + 1 for a in token['axes']]
            out = math.prod(sizes) if token.get('joint') else sum(sizes)
            modules['token'] = nn.Sequential(
                nn.Linear(dim, dim), nn.SiLU(), nn.Linear(dim, out + 1 + head_extras(token))
            )
    model.blocks_le2 = modules
    model.le2_spec = {**spec, 'readout': readout}
    model.le2_state = {}
    model.decoder.decoder_layers = nn.ModuleList()  # X1: no decoder layer runs, no matching
    model.encoder._le2_model = weakref.ref(model)
    model.encoder.register_forward_hook(_encoder_hook)
    source = model.forward

    def forward(inputs):
        source(inputs)  # input nets, encoder (hooked), the decoder without layers; its outputs are discarded
        model.le2_state['head'] = head_outputs(model, model.le2_state)
        if model.training:
            return {'final': {}}
        assignment = readout_assignment(model, model.le2_state, inputs, model.le2_spec['readout'])
        return {'final': pseudo_outputs(assignment, model.le2_state['encoder'].device)}

    def loss(outputs, targets):
        return {'final': {f'le2_{head}': objective(model, model.le2_state['head'], targets)}}, targets

    model.forward = forward
    model.loss = loss
    return [f'decoder-free {head} head (no decoder layer, no matching)', f'{head} clustering writer']


def _encoder_hook(encoder, args, output):
    model = encoder._le2_model()
    model.le2_state = {'encoder': output, **{k: v for k, v in model.le2_state.items() if k.startswith('edge_')}}
    return None


def _relational_forward_with_state(self, x, x_sort_value=None, kv_mask=None, **kwargs):
    """relational_encoder.RelationalEncoder.forward, unchanged, plus the attention edges and the last layer's edge state
    kept on the model (edge head)."""
    from functools import partial

    from ..graph_attention import GRAPH, HIT_COORDINATES, attention_edges
    from ..relational_encoder import relative_edge_features

    if x.shape[0] != 1 or (kv_mask is not None and not bool(kv_mask.all())):
        raise ValueError('Relational encoder requires one unpadded event.')
    edges = GRAPH.get()
    if edges is None:
        raise ValueError('Event graph is required.')
    edges = getattr(self, '_inference_topology', attention_edges)(edges, x.shape[1])
    geometry = None
    if self.relative_geometry:
        coordinates = HIT_COORDINATES.get()
        if coordinates is None or coordinates.shape[1] != x.shape[1]:
            raise ValueError('Relative geometry requires matching hit coordinates.')
        geometry = (
            relative_edge_features(coordinates, edges)
            if getattr(self, 'edge_features', True)
            else x.new_zeros((edges.shape[1], 5), dtype=torch.float32)
        )
    state = x.new_zeros((edges.shape[1], self.edge_dim))
    for index in range(len(self.layers)):
        block = partial(self.block, index, geometry=geometry)
        if self.checkpoint_layers and self.training and torch.is_grad_enabled():
            x, state = checkpoint(block, x, state, edges, use_reentrant=False)
        else:
            x, state = block(x, state, edges)
    model = self._le2_model()
    model.le2_state = {'edge_index': edges, 'edge_state': state}
    return x


# ---------------------------------------------------------------------------------------------------------- heads
def head_outputs(model, state):
    spec = model.le2_spec
    encoder = state['encoder']
    if spec['head'] == 'oc':
        out = model.blocks_le2['oc'](encoder.float())[0]
        return {'beta_logit': out[:, 0], 'coords': out[:, 1:]}
    if spec['head'] == 'token':
        out = model.blocks_le2['token'](encoder.float())[0]
        token = spec['token']
        if not head_extras(token):
            return {'signal_logit': out[:, 0], 'token_logits': out[:, 1:]}
        width = sum(len(a['edges']) + 1 for a in token['axes'])
        result = {'signal_logit': out[:, 0], 'token_logits': out[:, 1 : 1 + width]}
        start = 1 + width
        if token.get('charge_weight'):
            result['charge_logit'] = out[:, start]
            start += 1
        if token.get('regression') is not None:
            result['regression'] = out[:, start : start + 4]
        return result
    edges = state['edge_index']
    keep = edges[0] != edges[1]
    receiver, sender = edges[0][keep], edges[1][keep]
    h = model.blocks_le2['edge_norm'](encoder[0].float())
    features = torch.cat([h[receiver], h[sender], state['edge_state'][keep].float()], dim=-1)
    return {'edge_logit': model.blocks_le2['edge'](features).squeeze(-1), 'receiver': receiver, 'sender': sender}


def hit_owner(targets):
    """[N] index of the valid target each hit belongs to (the first one for a shared hit), -1 for none."""
    truth = targets['particle_sihit_valid'][0] & targets['particle_valid'][0][:, None] & targets['sihit_valid'][0][None]
    on = truth.any(0)
    return torch.where(on, truth.float().argmax(0), torch.full_like(on, -1, dtype=torch.long))


def objective(model, head, targets):
    spec = model.le2_spec
    name = spec['head']
    with torch.autocast(device_type=targets['sihit_valid'].device.type, enabled=False):
        if name == 'oc':
            from .blocks_r3 import oc_loss

            options = spec['oc']
            if options.get('normalisation', 'hits') == 'object':  # emulation round 3
                return {
                    'oc': oc_loss_object(
                        head['beta_logit'],
                        head['coords'],
                        targets,
                        float(options.get('q_min', 0.1)),
                        float(options.get('noise_weight', 1.0)),
                        float(options.get('s_rep', 1.0)),
                    )
                }
            if options.get('normalisation', 'hits') != 'hits':
                raise ValueError('oc.normalisation is "hits" (blocks_r3.oc_loss) or "object".')
            return {
                'oc': oc_loss(
                    head['beta_logit'],
                    head['coords'],
                    targets,
                    float(options.get('q_min', 0.1)),
                    float(options.get('noise_weight', 1.0)),
                )
            }
        if name == 'edge':
            owner = hit_owner(targets)
            a, b = owner[head['receiver']], owner[head['sender']]
            label = ((a >= 0) & (a == b)).float()
            logit = head['edge_logit'].float()
            weight = torch.where(label > 0, float((spec.get('edge') or {}).get('pos_weight', 1.0)), 1.0)
            if not logit.numel():
                return {'edge_bce': logit.sum() * 0}
            return {'edge_bce': F.binary_cross_entropy_with_logits(logit, label, weight=weight)}
        return token_loss(spec['token'], head, targets)


def oc_loss_object(beta_logit, coords, targets, q_min=0.1, noise_weight=1.0, s_rep=1.0):
    """Emulation round 3: blocks_r3.oc_loss with per-object normalisation of the potential (Kieseler 2002.03605
    Eqs. 4-5 form): attraction averaged over each object's hits, repulsion averaged over each object's repulsive
    neighbourhood (non-member hits closer than 1 to its condensation point), both then averaged over objects; the
    repulsion weighted by s_rep. Same condensation points (highest-charge hit per object), charge q = atanh(beta)^2 +
    q_min, and beta term as blocks_r3.oc_loss."""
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
        attract = ((q_pair * distance.square() * truth).sum(1) / truth.sum(1).clamp_min(1)).mean()
        near = ~truth & hits[None] & (distance.detach() < 1)
        repel = ((q_pair * F.relu(1 - distance) * near).sum(1) / near.sum(1).clamp_min(1)).mean()
        noise = hits & ~truth.any(0)
        beta_term = (1 - beta[alpha]).mean() + noise_weight * (
            beta[noise].mean() if bool(noise.any()) else beta.sum() * 0
        )
        return attract + s_rep * repel + beta_term


# ------------------------------------------------------------------------------------------------------ token head
def axis_values(parameters, names):
    """[T, len(names)] values of the named axes from param_sidecars parameters (q/pT, sin phi, cos phi, eta, z0)."""
    qpt, phi, eta = parameters[:, 0], torch.atan2(parameters[:, 1], parameters[:, 2]), parameters[:, 3]
    values = {
        'qpt': qpt,
        'phi': phi,
        'eta': eta,
        'p': torch.cosh(eta) / qpt.abs().clamp_min(1e-6),
        'q': torch.sign(qpt),
        'pt': 1.0 / qpt.abs().clamp_min(1e-6),
    }
    return torch.stack([values[name] for name in names], dim=-1)


def token_bins(token, parameters):
    """[T, axes] bin index of every target on every axis."""
    names = [a['name'] for a in token['axes']]
    values = axis_values(parameters.float(), names)
    columns = []
    for i, axis in enumerate(token['axes']):
        edges = torch.tensor(axis['edges'], dtype=values.dtype, device=values.device)
        columns.append(torch.bucketize(values[:, i].contiguous(), edges, right=True))
    return torch.stack(columns, dim=-1)


def smoothed_targets(index, bins, smoothing, periodic):
    """[H, bins] target distribution: 1 - s on the true bin, s split over its neighbour bins."""
    target = torch.zeros((index.shape[0], bins), device=index.device)
    target.scatter_(1, index[:, None], 1.0)
    if not smoothing or bins == 1:
        return target
    target *= 1 - smoothing
    left, right = index - 1, index + 1
    if periodic:
        left, right = left % bins, right % bins
        has_left = has_right = torch.ones_like(index, dtype=torch.bool)
    else:
        has_left, has_right = left >= 0, right < bins
    share = smoothing / (has_left.float() + has_right.float()).clamp_min(1)
    rows = torch.arange(index.shape[0], device=index.device)
    target.index_put_((rows[has_left], left[has_left]), share[has_left], accumulate=True)
    target.index_put_((rows[has_right], right[has_right]), share[has_right], accumulate=True)
    return target


def token_loss(token, head, targets):
    owner = hit_owner(targets)
    on = owner >= 0
    signal = F.binary_cross_entropy_with_logits(head['signal_logit'].float(), on.float())
    result = {'signal_bce': float(token.get('signal_weight', 1.0)) * signal}
    logits = head['token_logits'].float()
    if not bool(on.any()):
        result['token_ce'] = logits.sum() * 0
        return result
    bins = token_bins(token, targets['particle_parameters'][0])[owner[on]]  # [H, axes]
    sizes = [len(a['edges']) + 1 for a in token['axes']]
    if token.get('joint'):
        index = torch.zeros_like(bins[:, 0])
        for i, size in enumerate(sizes):
            index = index * size + bins[:, i]
        result['token_ce'] = F.cross_entropy(logits[on], index)
        return result
    total, start = 0, 0
    for i, (axis, size) in enumerate(zip(token['axes'], sizes, strict=True)):
        part = logits[on, start : start + size]
        smoothing = float(axis.get('smoothing', token.get('smoothing', 0.0)))
        target = smoothed_targets(bins[:, i], size, smoothing, bool(axis.get('periodic')))
        ce = torch.sum(-target * F.log_softmax(part, dim=-1), dim=-1)
        if 'class_weights' in axis:
            weight = torch.as_tensor(axis['class_weights'], dtype=ce.dtype, device=ce.device)[bins[:, i]]
            total = total + (weight * ce).sum() / weight.sum().clamp_min(1e-12)
        else:
            total = total + ce.mean()
        start += size
    if token.get('reduce', 'sum') == 'mean':
        total = total / len(sizes)
    result['token_ce'] = float(token.get('token_weight', 1.0)) * total
    parameters = targets['particle_parameters'][0].float()[owner[on]]  # [H, 5]: q/pT, sin phi, cos phi, eta, z0
    if token.get('charge_weight'):
        charge = (parameters[:, 0] > 0).float()
        result['charge_bce'] = float(token['charge_weight']) * F.binary_cross_entropy_with_logits(
            head['charge_logit'].float()[on], charge
        )
    regression = token.get('regression')
    if regression is not None:
        values = torch.stack(
            [
                torch.log(1.0 / parameters[:, 0].abs().clamp_min(1e-6)),
                parameters[:, 3],
                parameters[:, 1],
                parameters[:, 2],
            ],
            dim=-1,
        )
        mean = torch.as_tensor(regression['mean'], dtype=values.dtype, device=values.device)
        std = torch.as_tensor(regression['std'], dtype=values.dtype, device=values.device)
        result['regression_huber'] = float(regression['weight']) * F.huber_loss(
            head['regression'].float()[on], (values - mean) / std, delta=float(regression['delta'])
        )
    return result


# --------------------------------------------------------------------------------------------------------- readouts
def keep_large(assignment, min_hits):
    """Cluster ids relabelled 0..K-1 in order of first appearance; clusters under min_hits hits set to -1."""
    out = np.full(assignment.shape, -1, dtype=np.int64)
    valid = assignment >= 0
    if not valid.any():
        return out
    labels, inverse, counts = np.unique(assignment[valid], return_inverse=True, return_counts=True)
    big = counts >= int(min_hits)
    new = np.full(len(labels), -1, dtype=np.int64)
    new[big] = np.arange(int(big.sum()))
    out[valid] = new[inverse]
    return out


def oc_assignment(beta, coords, t_beta, t_d, min_hits):
    """Condensation-point clustering (numpy): see the module doc."""
    beta, coords = np.asarray(beta, dtype=np.float64), np.asarray(coords, dtype=np.float64)
    assignment = np.full(beta.shape[0], -1, dtype=np.int64)
    cluster = 0
    for i in np.argsort(-beta, kind='stable'):
        if beta[i] < t_beta:
            break
        if assignment[i] >= 0:
            continue
        free = assignment < 0
        distance = np.sqrt(((coords - coords[i]) ** 2).sum(-1))
        assignment[free & (distance < t_d)] = cluster
        cluster += 1
    return keep_large(assignment, min_hits)


def edge_assignment(receiver, sender, probability, radius, nodes, cut, junction, min_hits):
    """Connected components of the edges above `cut`, optionally after junction removal (numpy/scipy)."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    receiver, sender = np.asarray(receiver, dtype=np.int64), np.asarray(sender, dtype=np.int64)
    probability = np.asarray(probability, dtype=np.float64)
    low, high = np.minimum(receiver, sender), np.maximum(receiver, sender)
    keys, inverse = np.unique(low * nodes + high, return_inverse=True)
    score = np.bincount(inverse, weights=probability, minlength=len(keys)) / np.bincount(inverse, minlength=len(keys))
    a, b = keys // nodes, keys % nodes
    keep = score > cut
    a, b, score = a[keep], b[keep], score[keep]
    if junction and len(a):
        radius = np.asarray(radius, dtype=np.float64)
        inner = np.where(radius[a] <= radius[b], a, b)
        outer = np.where(radius[a] <= radius[b], b, a)
        best_out = np.full(nodes, -np.inf)
        best_in = np.full(nodes, -np.inf)
        np.maximum.at(best_out, inner, score)
        np.maximum.at(best_in, outer, score)
        keep = (score >= best_out[inner]) & (score >= best_in[outer])
        a, b = inner[keep], outer[keep]
    if not len(a):
        return np.full(nodes, -1, dtype=np.int64)
    graph = coo_matrix((np.ones(len(a)), (a, b)), shape=(nodes, nodes))
    _, labels = connected_components(graph, directed=False)
    touched = np.zeros(nodes, dtype=bool)
    touched[a] = touched[b] = True
    return keep_large(np.where(touched, labels, -1), min_hits)


def _probabilities(logits, sizes):
    out, start = [], 0
    for size in sizes:
        part = logits[:, start : start + size]
        p = np.exp(part - part.max(-1, keepdims=True))
        out.append(p / p.sum(-1, keepdims=True))
        start += size
    return out


def candidates(token, signal, logits, charge, readout):
    """Tracker candidates of one event (numpy): list of (hit indices, token code tuple, charge sign or 0).

    Without `readout["precondition"]`: hits with signal >= signal_cut grouped by exact argmax token, groups with
    >= min_hits hits, in lexicographic token order (= token_assignment "exact"), charge 0.
    With it (AlphaHits App. A.1.2 charge-aware preconditioner; numbers in the plan, ours where the paper gives none):
      split: a group whose hits are charge-confident (max(p, 1 - p) > confidence, p = sigmoid(charge logit)) for at
             least split_fraction of its hits, with >= split_min confident hits of each sign, is split by p >= 0.5;
      merge: every remaining group of <= merge_max hits (a fragment) joins a neighbouring candidate (token within one
             bin on every axis, periodic axes wrapped) of the same charge sign (mean p on the same side of 0.5) that
             has >= merge_min_target hits and >= merge_ratio x the fragment's hits, if that candidate is clearly
             preferred: its preference (mean over the fragment's hits of the product over axes of the softmax
             probability of the candidate's bin) is >= prefer_ratio x the second best (or it is the only one).
             Fragments are merged in decreasing size, then token order, onto the groups as they were after the split.
      tracks: groups with >= min_hits hits, in lexicographic (token, charge) order; unmerged fragments are dropped.
    """
    signal, logits = np.asarray(signal, dtype=np.float64), np.asarray(logits, dtype=np.float64)
    sizes = [len(a['edges']) + 1 for a in token['axes']]
    selected = np.flatnonzero(signal >= readout['signal_cut'])
    if not len(selected):
        return []
    codes = np.stack(
        [logits[selected, s : s + n].argmax(-1) for s, n in zip(np.cumsum([0] + sizes[:-1]), sizes, strict=True)], -1
    )
    keys, inverse = np.unique(codes, axis=0, return_inverse=True)
    inverse = inverse.reshape(-1)
    groups = [(selected[inverse == g], tuple(int(v) for v in keys[g]), 0) for g in range(len(keys))]
    pre = readout.get('precondition')
    if pre is None:
        return [g for g in groups if len(g[0]) >= int(readout['min_hits'])]
    pre = {**PRECONDITION, **pre}
    p = 1.0 / (1.0 + np.exp(-np.asarray(charge, dtype=np.float64)))
    split = []
    for hits, code, _ in groups:
        q = p[hits]
        confident = np.maximum(q, 1 - q) > pre['confidence']
        pos, neg = int((confident & (q >= 0.5)).sum()), int((confident & (q < 0.5)).sum())
        if confident.mean() >= pre['split_fraction'] and pos >= pre['split_min'] and neg >= pre['split_min']:
            split.append((hits[q >= 0.5], code, 1))
            split.append((hits[q < 0.5], code, -1))
        else:
            split.append((hits, code, 1 if q.mean() >= 0.5 else -1))
    fragments = [i for i, g in enumerate(split) if len(g[0]) <= pre['merge_max']]
    targets = [i for i, g in enumerate(split) if len(g[0]) >= pre['merge_min_target']]
    probs = _probabilities(logits, sizes)
    periodic = [bool(a.get('periodic')) for a in token['axes']]
    added = {i: [] for i in targets}
    merged = set()
    if targets:
        tcodes = np.asarray([split[i][1] for i in targets])
        tsize = np.asarray([len(split[i][0]) for i in targets])
        tsign = np.asarray([split[i][2] for i in targets])
        for f in sorted(fragments, key=lambda i: (-len(split[i][0]), split[i][1], split[i][2])):
            hits, code, sign = split[f]
            d = np.abs(tcodes - np.asarray(code))
            for a, size in enumerate(sizes):
                if periodic[a]:
                    d[:, a] = np.minimum(d[:, a], size - d[:, a])
            ok = (d <= 1).all(-1) & (tsign == sign) & (tsize >= pre['merge_ratio'] * len(hits))
            if not ok.any():
                continue
            index = np.flatnonzero(ok)
            score = np.ones((len(index), len(hits)))
            for a in range(len(sizes)):
                score *= probs[a][hits][:, tcodes[index, a]].T
            score = score.mean(-1)
            order = np.argsort(-score, kind='stable')
            best = order[0]
            if len(order) == 1 or score[best] >= pre['prefer_ratio'] * score[order[1]]:
                added[targets[index[best]]].append(hits)
                merged.add(f)
    out = []
    for i, (hits, code, sign) in enumerate(split):
        if i in merged:
            continue
        if added.get(i):
            hits = np.sort(np.concatenate([hits] + added[i]))
        if len(hits) >= int(readout['min_hits']):
            out.append((hits, code, sign))
    return sorted(out, key=lambda g: (g[1], g[2]))


def token_assignment(token, signal, logits, readout, charge=None):
    """Group hits by predicted token (numpy): see the module doc."""
    if readout.get('precondition') is not None:
        assignment = np.full(np.asarray(signal).shape[0], -1, dtype=np.int64)
        for label, (hits, _, _) in enumerate(candidates(token, signal, logits, charge, readout)):
            assignment[hits] = label
        return keep_large(assignment, readout['min_hits'])
    signal, logits = np.asarray(signal, dtype=np.float64), np.asarray(logits, dtype=np.float64)
    selected = signal >= readout['signal_cut']
    assignment = np.full(signal.shape[0], -1, dtype=np.int64)
    if not selected.any():
        return assignment
    sizes = [len(a['edges']) + 1 for a in token['axes']]
    rows = logits[selected]
    if token.get('joint'):
        codes = rows.argmax(-1)
    elif readout['grouping'] == 'exact':
        codes, start = np.zeros(rows.shape[0], dtype=np.int64), 0
        for size in sizes:
            codes = codes * size + rows[:, start : start + size].argmax(-1)
            start += size
    else:
        from sklearn.cluster import DBSCAN

        columns, start = [], 0
        for axis, size in zip(token['axes'], sizes, strict=True):
            part = rows[:, start : start + size]
            p = np.exp(part - part.max(-1, keepdims=True))
            p /= p.sum(-1, keepdims=True)
            if axis.get('periodic'):
                angle = 2 * np.pi * (np.arange(size) + 0.5) / size
                c, s = p @ np.cos(angle), p @ np.sin(angle)
                mean = np.arctan2(s, c)
                columns += [size / (2 * np.pi) * np.cos(mean), size / (2 * np.pi) * np.sin(mean)]
            else:
                columns.append(p @ np.arange(size))
            start += size
        codes = DBSCAN(eps=float(readout['eps']), min_samples=1).fit_predict(np.stack(columns, axis=-1))
    assignment[selected] = np.unique(codes, return_inverse=True)[1]
    return keep_large(assignment, readout['min_hits'])


@torch.no_grad()
def readout_assignment(model, state, inputs, readout):
    """[N] cluster id of every hit (-1: unassigned) from the stored head outputs of one event."""
    spec = model.le2_spec
    head = state['head']
    readout = {**DEFAULT_READOUT[spec['head']], **readout}
    if spec['head'] == 'oc':
        beta = head['beta_logit'].float().sigmoid().detach().cpu().numpy()
        return oc_assignment(
            beta, head['coords'].float().detach().cpu().numpy(), readout['t_beta'], readout['t_d'], readout['min_hits']
        )
    if spec['head'] == 'edge':
        r, z = inputs['sihit_r'][0].float(), inputs['sihit_z'][0].float()
        return edge_assignment(
            head['receiver'].detach().cpu().numpy(),
            head['sender'].detach().cpu().numpy(),
            head['edge_logit'].float().sigmoid().detach().cpu().numpy(),
            torch.sqrt(r * r + z * z).detach().cpu().numpy(),
            int(inputs['sihit_valid'].shape[1]),
            readout['cut'],
            readout['junction'],
            readout['min_hits'],
        )
    charge = head['charge_logit'].float().detach().cpu().numpy() if 'charge_logit' in head else None
    return token_assignment(
        spec['token'],
        head['signal_logit'].float().sigmoid().detach().cpu().numpy(),
        head['token_logits'].float().detach().cpu().numpy(),
        readout,
        charge,
    )


def pseudo_outputs(assignment, device):
    """Final outputs with one query per cluster (see X2 in the module doc)."""
    assignment = torch.as_tensor(assignment, dtype=torch.long, device=device)
    clusters = int(assignment.max()) + 1 if assignment.numel() else 0
    if clusters == 0:  # one query below the object threshold: the writer assigns nothing
        return {
            'flow_valid': {'flow_logit': torch.full((1, 1), -PSEUDO_LOGIT, device=device)},
            'flow_sihit_assignment': {
                'flow_sihit_logit': torch.full((1, 1, assignment.numel()), -PSEUDO_LOGIT, device=device)
            },
        }
    member = assignment[None] == torch.arange(clusters, device=device)[:, None]
    logits = torch.where(member, PSEUDO_LOGIT, -PSEUDO_LOGIT)[None].float()
    return {
        'flow_valid': {'flow_logit': torch.full((1, clusters), PSEUDO_LOGIT, device=device)},
        'flow_sihit_assignment': {'flow_sihit_logit': logits},
    }


# ------------------------------------------------------------------------------------------- oc_aux readout (X2 only)
def install_oc_readout(model, readout):
    """Inference only: the forward of an oc_aux checkpoint (blocks_r3) returns the OC readout of its oc_aux head in
    place of the decoder's final outputs. The decoder still runs (its outputs are dropped); weights are unchanged."""
    options = getattr(model, 'block_options_r3', None) or {}
    if 'oc_aux' not in options or 'oc_aux' not in getattr(model, 'blocks_r3', {}):
        raise ValueError('install_oc_readout needs a model with the oc_aux block.')
    readout = {**DEFAULT_READOUT['oc'], **(readout or {})}
    model.le2_spec = {'head': 'oc', 'oc': options['oc_aux'], 'readout': readout}
    source = model.forward

    def forward(inputs):
        source(inputs)
        out = model.blocks_r3['oc_aux'](model.r3_state['encoder'].float())[0]
        model.le2_state = {
            'encoder': model.r3_state['encoder'],
            'head': {'beta_logit': out[:, 0], 'coords': out[:, 1:]},
        }
        assignment = readout_assignment(model, model.le2_state, inputs, model.le2_spec['readout'])
        return {'final': pseudo_outputs(assignment, out.device)}

    model.forward = forward
    return model
