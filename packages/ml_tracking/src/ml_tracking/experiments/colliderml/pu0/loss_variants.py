"""PU0 loss-simplification arms. Plan key `loss_variant`: {"kind": ..., ...}.

Applied after configure_repair, maskformer_options and the high-pT switches (build_tracker and infer.checkpoint),
so with no `loss_variant` the model is unchanged. Notation: Q queries, P real targets (valid-first),
H valid hits, x mask logits, s = sigmoid(x), y truth, z object logits, sp = softplus, w per-target weights
(targets['particle_loss_weight'] when present, else 1; mean 1 over real targets, so sum_p w_p = P).

  dice_only     drop mask_focal from the mask task's losses and costs (C1).
  focal_only    drop mask_dice from the mask task's losses and costs (C2).
  shared_focal  one focal loss used as cost and loss (C3): L = 0.1 mean_q B_q + 50 sum_p w_p F / P
                + 5 mean_U F0, Hungarian on C_qp = 50 w_p F_qp + 0.1 (P/Q)(sp(-z_q) - sp(z_q)) - 5 (P/U) F0_q.
  sinkhorn      C3's loss as a square [Q, Q] cost (P real columns, Q - P dustbin columns), entropic soft
                assignment Pi (eps, n_iters), L = sum Pi C / P, gradient through Pi (C4). No Hungarian in training.
  softmax_ce    per-hit softmax over the Q queries plus a learned noise logit; one cross-entropy replaces Dice,
                focal and the null-mask term (C5); hits belong to their argmax slot in the decoder attention
                masks and at inference.
  final_only    the control loss on the final decoder output only (C6).

Round-1 kinds keep their round-1 training numerics. Two round-2 fixes apply to them only where the round-1 code failed
or was ambiguous: a non-finite Hungarian cost is now replaced by a finite stand-in and reported in
model.matching_report['nonfinite_cost_layers'] (the trainer skips that update, as for the control) instead of raising
inside SciPy; and the softmax_ce writer scores keep every non-owner below the 0.5 mask threshold (round 1 let two
queries at an exact 0.5 tie both pass). They still call SciPy for the assignment (round-1 behaviour, kept).

Round-2 kinds. Every round-2
Hungarian kind solves with the model's configured solver through parallel_matching.solve_layers, after the control's
finite_costs guard, exactly as the control's matching path.

  softmax_ce_lossonly        round-1 softmax CE as the loss (object BCE 0.1 + 2 CE over the queries and a noise slot),
                             with the noise logit FIXED at 0 and no forward change. The forward (decoder attention
                             masks and predictions) is the control's, on the same mask head: sigmoid(x_qh) >= 0.5. With
                             b = 0, sigmoid(x_qh) = pi_qh / (pi_qh + pi_noise,h), the probability that query q beats the
                             noise slot for hit h, so the control's 0.5 threshold reads "q beats noise". No new parameter.
  ownership_attention_only   control loss and predictions; decoder attention masks are detached argmax ownership over
                             the Q queries and a noise slot with logit 0 (q attends h iff x_qh is the largest logit for
                             h and x_qh > 0). No new parameter.
  softmax_ce_tracknorm_noobj per-hit softmax CE (queries + learned noise slot, as round-1 softmax_ce), each target hit
                             weighted w_p / n_p and each noise hit 1 / nbar (nbar = mean target size), normalised by the
                             weight sum; no object BCE. Existence score of query q = max pi_qh over the hits q owns (0 if
                             none). Ownership attention and ownership decoding as softmax_ce.
  lovasz_matched             Lovasz hinge (Berman et al. 2018) per matched pair replaces Dice and focal; object BCE 0.1
                             and the null-mask focal 5 kept; Hungarian cost = the control's structure with 2 D + 50 F
                             replaced by the same Lovasz term (option cost='dice' uses 2 D instead).
  pairwise_coassign          no matching: per-hit softmax S over queries + learned noise slot, co-assignment
                             c_ij = sum_q S_qi S_qj; balanced BCE of c against the same-target matrix (positives per
                             target, negatives normalised over all negative pairs). Existence and forward as tracknorm.
  focal_rescaled             focal_only with the focal weight (loss and cost) multiplied by `scale` (required;
                             the control's initial Dice + focal
                             over its focal, 3 training events).
  sinkhorn_converged         round-1 sinkhorn's square cost, Sinkhorn iterated to max row and column error < tol
                             (cap max_iters); loss = the entropic OT value (1/P)[<Pi, C> + eps sum Pi (log Pi - 1)] at
                             the converged, detached plan, so its gradient is the envelope gradient Pi / P.

model.loss_variant_kind names the installed kind (building_blocks rejects unsupported combinations with it).
"""

from types import MethodType

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from .appendix_matching import APPENDIX_DEFAULTS, APPENDIX_KINDS, install_appendix_loss

ROUND1_KINDS = {'dice_only', 'focal_only', 'shared_focal', 'sinkhorn', 'softmax_ce', 'final_only'}
ROUND2_KINDS = {
    'softmax_ce_lossonly',
    'ownership_attention_only',
    'softmax_ce_tracknorm_noobj',
    'lovasz_matched',
    'pairwise_coassign',
    'focal_rescaled',
    'sinkhorn_converged',
}
KINDS = ROUND1_KINDS | ROUND2_KINDS | APPENDIX_KINDS
OBJECT_TASK, MASK_TASK = 'flow_valid', 'flow_sihit_assignment'
DEFAULTS = {
    'shared_focal': {'object': 0.1, 'focal': 50.0, 'null': 5.0},
    'sinkhorn': {'object': 0.1, 'focal': 50.0, 'null': 5.0, 'eps': 0.03, 'n_iters': 50},
    'softmax_ce': {'object': 0.1, 'ce': 2.0},
    'softmax_ce_lossonly': {'object': 0.1, 'ce': 2.0},
    'softmax_ce_tracknorm_noobj': {'ce': 2.0},
    'lovasz_matched': {'object': 0.1, 'lovasz': 2.0, 'null': 5.0, 'cost': 'lovasz', 'cost_chunk': 2048},
    'pairwise_coassign': {'pair': 2.0, 'chunk': 1024},
    'sinkhorn_converged': {'object': 0.1, 'focal': 50.0, 'null': 5.0, 'eps': 0.03, 'tol': 1e-3, 'max_iters': 1000},
    **APPENDIX_DEFAULTS,
}
# Kinds whose forward (attention masks or predictions) differs from the control's.
OWNERSHIP_ATTENTION = {
    'softmax_ce',
    'softmax_full',
    'ownership_attention_only',
    'softmax_ce_tracknorm_noobj',
    'pairwise_coassign',
}
OWNERSHIP_EXISTENCE = {'softmax_ce_tracknorm_noobj', 'pairwise_coassign'}
LEARNED_NOISE = {'softmax_ce', 'softmax_full', 'softmax_ce_tracknorm_noobj', 'pairwise_coassign'}


# Section: per-event terms (fp32; x [Q, H], y [P, H] over valid hits only)


def focal_terms(x, y):
    """F [Q, P] per-hit-mean focal of query q against target p; F0 [Q] against an empty mask."""
    s = x.sigmoid()
    hits = max(x.shape[1], 1)
    positive, negative = (1 - s).square() * F.softplus(-x), s.square() * F.softplus(x)
    yf = y.float()
    pair = (positive @ yf.T + negative @ (1 - yf).T) / hits
    return pair, negative.sum(-1) / hits


def shared_cost(pair, null, z, w, weights):
    """C3 cost [Q, P]: the exact change of the C3 loss (times P) when query q moves from unmatched to target p."""
    queries, particles = pair.shape
    unmatched = max(queries - particles, 1)
    return (
        weights['focal'] * w[None] * pair
        + weights['object'] * particles / queries * (F.softplus(-z) - F.softplus(z))[:, None]
        - weights['null'] * particles / unmatched * null[:, None]
    )


def solve(cost, report=None, name=None):
    """Hungarian on [Q, P] (Q >= P) with SciPy (round-1 kinds): matched query of each target, then the unmatched
    queries. Non-finite costs are replaced by the control's finite stand-ins and `name` is appended to
    report['nonfinite_cost_layers'] (the trainer then skips the update), as in graph_attention.finite_costs."""
    queries, particles = cost.shape
    order = np.empty(queries, dtype=np.int64)
    if particles and not bool(torch.isfinite(cost).all()):
        from ..graph_attention import COST_STANDIN

        if report is not None:
            report.setdefault('nonfinite_cost_layers', []).append(name)
        cost = torch.nan_to_num(cost.float(), nan=COST_STANDIN, posinf=COST_STANDIN, neginf=-COST_STANDIN)
    if particles:
        rows, columns = linear_sum_assignment(cost.detach().double().cpu().numpy())
        order[columns] = rows
        rest = np.setdiff1d(np.arange(queries), rows)
    else:
        rest = np.arange(queries)
    order[particles:] = rest
    return torch.as_tensor(order, device=cost.device)


def shared_loss(pair, null, z, w, order, weights):
    """C3 loss terms for the assignment `order` (matched queries first)."""
    queries, particles = pair.shape
    matched, unmatched = order[:particles], order[particles:]
    t = torch.zeros(queries, device=z.device)
    t[matched] = 1
    terms = {'object_bce': weights['object'] * F.binary_cross_entropy_with_logits(z, t)}
    if particles:
        terms['mask_focal'] = (
            weights['focal'] * (w * pair[matched, torch.arange(particles, device=z.device)]).sum() / w.sum()
        )
    else:
        terms['mask_focal'] = pair.sum() * 0
    terms['null_mask_focal'] = weights['null'] * null[unmatched].mean() if len(unmatched) else null.sum() * 0
    return terms


def square_cost(pair, null, z, w, weights):
    """C4 square cost [Q, Q]: real columns (matched loss of the pair) and Q - P dustbin columns (unmatched loss)."""
    queries, particles = pair.shape
    unmatched = max(queries - particles, 1)
    real = weights['focal'] * w[None] * pair + weights['object'] * particles / queries * F.softplus(-z)[:, None]
    dust = weights['object'] * particles / queries * F.softplus(z) + weights['null'] * particles / unmatched * null
    return torch.cat([real, dust[:, None].expand(queries, queries - particles)], dim=1)


def sinkhorn_plan(cost, eps, n_iters):
    """Entropic transport plan with unit row and column sums (log domain), differentiable."""
    log_k = -cost / eps
    for _ in range(n_iters):
        log_k = log_k - torch.logsumexp(log_k, dim=1, keepdim=True)
        log_k = log_k - torch.logsumexp(log_k, dim=0, keepdim=True)
    return log_k.exp()


def softmax_logp(x, noise):
    """log pi [Q + 1, H]: per-hit log-softmax over the queries and the noise slot (last row)."""
    full = torch.cat([x, noise.float().expand(1, x.shape[1])], dim=0)
    return full.log_softmax(0)


def softmax_cost(logp, y, z, w, weights):
    """C5 cost [Q, P]: 2 w_p (1/H) sum_h y_ph (-log pi_qh) + 0.1 (1/Q)(sp(-z_q) - sp(z_q))."""
    queries, hits = logp.shape[0] - 1, max(logp.shape[1], 1)
    ce = -(logp[:queries] @ y.float().T) / hits
    return weights['ce'] * w[None] * ce + weights['object'] / queries * (F.softplus(-z) - F.softplus(z))[:, None]


def softmax_loss(logp, y, z, w, order, weights):
    queries, particles, hits = logp.shape[0] - 1, y.shape[0], max(logp.shape[1], 1)
    matched = order[:particles]
    t = torch.zeros(queries, device=z.device)
    t[matched] = 1
    yf = y.float()
    on_target = (w[:, None] * yf * logp[matched]).sum() if particles else logp.sum() * 0
    noise_hits = 1 - yf.sum(0).clamp(max=1) if particles else torch.ones(logp.shape[1], device=logp.device)
    on_noise = (noise_hits * logp[-1]).sum()
    return {
        'object_bce': weights['object'] * F.binary_cross_entropy_with_logits(z, t),
        'mask_ce': weights['ce'] * -(on_target + on_noise) / hits,
    }


# Section: model-level loss


def event_inputs(layer, targets, event):
    mask = layer[MASK_TASK]['flow_sihit_logit'][event]
    hits = targets['sihit_valid'][event]
    valid = targets['particle_valid'][event]
    particles = int(valid.sum())
    if not bool(valid[:particles].all()):
        raise ValueError('Loss variants need valid-first targets.')
    y = targets['particle_sihit_valid'][event, :particles][:, hits]
    if 'particle_loss_weight' in targets:
        w = targets['particle_loss_weight'][event, :particles].float().to(mask.device)
    else:
        w = torch.ones(particles, device=mask.device)
    if OBJECT_TASK in layer:
        z = layer[OBJECT_TASK]['flow_logit'][event].float()
    else:  # decoder layer 0: the object task has no first-layer output (has_first_layer_loss false), mask terms only
        z = torch.zeros(mask.shape[0], device=mask.device)
    return mask[:, hits].float(), z, y, w


def install_loss(model, kind, weights):
    noise = getattr(model, 'loss_variant_noise', None)

    @torch.no_grad()
    def assign(x, z, y, w, weights, report, name):
        """Assignment (matched queries first) that minimises the arm's own loss for the current outputs."""
        if kind == 'softmax_ce':
            return solve(softmax_cost(softmax_logp(x, noise), y, z, w, weights), report, name)
        pair, null = focal_terms(x, y)
        return solve(shared_cost(pair, null, z, w, weights), report, name)

    def event_terms(x, z, y, w, order, weights):
        """Loss terms of one event and layer; `order` is fixed (Hungarian arms) or unused (Sinkhorn)."""
        if kind == 'softmax_ce':
            return softmax_loss(softmax_logp(x, noise), y, z, w, order, weights)
        pair, null = focal_terms(x, y)
        if kind == 'shared_focal':
            return shared_loss(pair, null, z, w, order, weights)
        particles = y.shape[0]
        if not particles:
            return {'sinkhorn': weights['object'] * F.softplus(z).mean() + weights['null'] * null.mean()}
        cost = square_cost(pair, null, z, w, weights)
        plan = sinkhorn_plan(cost, weights['eps'], int(weights['n_iters']))
        return {'sinkhorn': (plan * cost).sum() / particles}

    def loss(self, outputs, targets):
        report = self.matching_report = {'nonfinite_cost_layers': [], 'solver_fallbacks': 0}
        # Sinkhorn trains without an assignment; validation still permutes by the Hungarian solution of the C3 cost
        # so that the diagnostic metrics compare each query with its target.
        need_order = kind != 'sinkhorn' or not self.training
        batch = targets['particle_valid'].shape[0]
        losses, orders = {}, {}
        with torch.autocast(device_type=targets['particle_valid'].device.type, enabled=False):
            for name, layer in outputs.items():
                if MASK_TASK not in layer:
                    continue
                # A layer without an object output (layer 0) keeps only the mask terms, as in the control.
                layer_weights = weights if OBJECT_TASK in layer else {**weights, 'object': 0.0}
                per_event, layer_orders = [], []
                for event in range(batch):
                    x, z, y, w = event_inputs(layer, targets, event)
                    order = assign(x, z, y, w, layer_weights, report, name) if need_order else None
                    if torch.is_grad_enabled() and x.requires_grad:
                        terms = checkpointed_terms(x, z, y, w, order, layer_weights)
                    else:
                        terms = event_terms(x, z, y, w, order, layer_weights)
                    per_event.append(terms)
                    layer_orders.append(order)
                losses[name] = {
                    MASK_TASK: {key: torch.stack([terms[key] for terms in per_event]).mean() for key in per_event[0]}
                }
                orders[name] = layer_orders
        if need_order:
            for name, layer_orders in orders.items():
                index = torch.stack(layer_orders)
                rows = torch.arange(batch, device=index.device)[:, None]
                for task in self.tasks:
                    if task.name in outputs[name] and getattr(task, 'permute_loss', True):
                        for key in task.outputs:
                            outputs[name][task.name][key] = outputs[name][task.name][key][rows, index]
        return losses, targets

    names = {
        'softmax_ce': ('mask_ce', 'object_bce'),
        'shared_focal': ('mask_focal', 'null_mask_focal', 'object_bce'),
        'sinkhorn': ('sinkhorn',),
    }[kind]

    def checkpointed_terms(x, z, y, w, order, weights):
        """event_terms under activation checkpointing: backward recomputes the [Q, H] temporaries."""

        def values(x, z):
            terms = event_terms(x, z, y, w, order, weights)
            return tuple(terms[key] for key in names)

        return dict(zip(names, checkpoint(values, x, z, use_reentrant=False), strict=True))

    model.loss = MethodType(loss, model)


# Section: softmax ownership (forward change of C5)


def ownership(logits, noise, valid=None):
    """[B, Q, H] bool: query q owns hit h (argmax over the queries and the noise slot); probabilities pi [B, Q, H]."""
    full = torch.cat([logits.float(), noise.float().expand(logits.shape[0], 1, logits.shape[2])], dim=1)
    probabilities = full.softmax(1)
    owner = probabilities.argmax(1)
    owns = owner[:, None, :] == torch.arange(logits.shape[1], device=logits.device)[None, :, None]
    if valid is not None:
        owns = owns & valid[:, None, :]
    return owns, probabilities[:, :-1]


NON_OWNER_MAX = 0.49  # softmax_ce writer scores: every non-owner stays below the writer's 0.5 mask threshold


def install_ownership_attention(model, noise):
    """Decoder attention masks = detached argmax ownership over the matched queries and a noise slot with logit
    noise(x) (q attends the hits it owns; a query owning no hit attends all, in the decoder, as upstream).

    Ownership is computed over the first decoder.num_queries rows only. building_blocks denoising appends its queries
    after them; they must not take hits from the matched queries, and their rows are replaced by the noised masks."""
    task = next(task for task in model.tasks if task.name == MASK_TASK)
    key = task.output_object_hit + '_logit'
    single_input = any(cls.__name__ == 'SingleInputMaskMixin' for cls in type(task).__mro__)
    queries = model.decoder.num_queries

    def attn_mask(self, outputs, threshold=None):
        logits = outputs[key].detach()
        owns, _ = ownership(logits[:, :queries], noise(logits).detach())
        if logits.shape[1] > queries:
            owns = torch.cat([owns, owns.new_zeros((logits.shape[0], logits.shape[1] - queries, logits.shape[2]))], 1)
        return {'key' if single_input else self.input_constituent: owns}

    task.attn_mask = MethodType(attn_mask, task)
    return task


def install_softmax_forward(model):
    model.loss_variant_noise = nn.Parameter(torch.zeros(()))
    noise = model.loss_variant_noise
    task = install_ownership_attention(model, lambda logits: noise)
    key = task.output_object_hit + '_logit'
    source_predict = model.predict

    def predict(self, outputs):
        predictions = source_predict(outputs)
        for layer, tasks in outputs.items():
            if MASK_TASK not in tasks:
                continue
            owns, probabilities = ownership(tasks[MASK_TASK][key].detach(), noise.detach())
            entry = predictions[layer].setdefault(MASK_TASK, {})
            entry[task.output_object_hit + '_valid'] = owns
            # The writer thresholds at 0.5: owned hits are raised to 0.5 and every other query is kept below it, so
            # exactly the owner passes (round 1 left non-owners unchanged: at an exact 0.5 tie both queries passed).
            entry[task.output_object_hit + '_valid_prob'] = torch.where(
                owns, probabilities.clamp(min=0.5), probabilities.clamp(max=NON_OWNER_MAX)
            )
        return predictions

    model.predict = MethodType(predict, model)


def ownership_scores(owns, probabilities):
    """Writer mask scores that encode ownership: owners 0.5 + 0.5 pi (>= 0.5), others 0.5 pi (<= 0.25 < 0.5), so the
    writer's 0.5 threshold passes exactly the owner and the order of pi is kept within each group."""
    return torch.where(owns, 0.5 + 0.5 * probabilities, 0.5 * probabilities)


def existence_scores(owns, probabilities):
    """[B, Q] existence score: the largest pi_qh over the hits q owns (0 if it owns none). The writer's object threshold
    0.3 then means "q is the argmax owner of at least one hit with probability >= 0.3"."""
    return (probabilities * owns).amax(-1) if owns.shape[-1] else probabilities.new_zeros(owns.shape[:2])


def install_ownership_predict(model):
    """Predictions of the no-object-head kinds: ownership masks (ownership_scores) and existence from ownership
    (existence_scores) in place of the object head's sigmoid."""
    task = next(task for task in model.tasks if task.name == MASK_TASK)
    key = task.output_object_hit + '_logit'
    noise = model.loss_variant_noise
    source_predict = model.predict

    def predict(self, outputs):
        predictions = source_predict(outputs)
        for layer, tasks in outputs.items():
            if MASK_TASK not in tasks:
                continue
            owns, probabilities = ownership(tasks[MASK_TASK][key].detach(), noise.detach())
            entry = predictions[layer].setdefault(MASK_TASK, {})
            entry[task.output_object_hit + '_valid'] = owns
            entry[task.output_object_hit + '_valid_prob'] = ownership_scores(owns, probabilities)
            existence = existence_scores(owns, probabilities)
            objects = predictions[layer].setdefault(OBJECT_TASK, {})
            objects['flow_valid_prob'] = existence
            objects['flow_valid'] = existence >= 0.5
        return predictions

    model.predict = MethodType(predict, model)


def install_final_only(model):
    source_loss = model.loss

    def loss(self, outputs, targets):
        return source_loss({'final': outputs['final']}, targets)

    model.loss = MethodType(loss, model)


def install_denoising_ce(model, ce_weight):
    """Composition contract softmax_ce + building_blocks denoising: the denoising mask loss takes the CE form of the
    arm. Per hit, a softmax over the D denoising queries and the arm's noise slot (the matched queries take no part:
    the two streams are separate); denoising query i targets truth row i (no matching); hits on no truth row target
    the noise slot; L = ce (1/H) sum_h -log pi_g(h)h, the softmax_ce mask term with the identity assignment. The
    denoising object term stays the control's BCE(1) x object weight (softmax_ce keeps object BCE)."""
    noise = model.loss_variant_noise

    def terms(logits, truth, hit_valid):
        with torch.autocast(device_type=logits.device.type, enabled=False):
            if logits.shape[0] != 1:
                raise ValueError('Denoising queries need one event per update.')
            hits = hit_valid[0]
            x, y = logits[0][:, hits].float(), truth[0][:, hits]
            count = x.shape[0]
            order = torch.arange(count, device=x.device)
            values = softmax_loss(
                softmax_logp(x, noise),
                y,
                x.new_zeros(count),
                x.new_ones(count),
                order,
                {'object': 0.0, 'ce': ce_weight},
            )
            return {'mask_ce': values['mask_ce']}

    model.loss_variant_denoising = terms


# Section: round-2 per-event terms (fp32; x [Q, H], y [P, H] over valid hits only)


def tracknorm_weights(y, w):
    """Per-hit CE weights of softmax_ce_tracknorm_noobj: a hit of target p gets w_p / n_p (each target sums to w_p);
    a hit on no target gets 1 / nbar, nbar = mean target size, so the target / noise weight split equals round-1's
    (sum_p n_p : N_noise). Returns (w_p / n_p [P], noise weights [H], weight sum)."""
    particles, hits = y.shape
    sizes = y.float().sum(1)
    per_target = w / sizes.clamp_min(1)
    on_target = y.any(0) if particles else torch.zeros(hits, dtype=torch.bool, device=y.device)
    nbar = sizes.mean().clamp_min(1) if particles else sizes.new_ones(())
    noise = (~on_target).float() / nbar
    total = (per_target * sizes).sum() + noise.sum()
    return per_target, noise, total.clamp_min(1e-12)


def tracknorm_cost(logp, y, w, weights):
    """[Q, P]: ce (w_p / n_p) sum_h y_ph (-log pi_qh) / weight sum, the exact assignment-dependent part of the loss."""
    queries = logp.shape[0] - 1
    per_target, _, total = tracknorm_weights(y, w)
    return weights['ce'] * -(logp[:queries] @ y.float().T) * per_target[None] / total


def tracknorm_loss(logp, y, w, order, weights):
    particles = y.shape[0]
    per_target, noise, total = tracknorm_weights(y, w)
    on_target = (per_target[:, None] * y.float() * logp[order[:particles]]).sum() if particles else logp.sum() * 0
    on_noise = (noise * logp[-1]).sum()
    return {'mask_ce': weights['ce'] * -(on_target + on_noise) / total}


def lovasz_hinge_rows(x, y):
    """[R] Lovasz hinge of each row of logits x [R, H] against binary truth y [R, H] (Berman, Rannen Triki and
    Blaschko 2018, lovasz_hinge_flat): errors 1 - x sign(y), sorted descending, dotted with the gradient of the Lovasz
    extension of the Jaccard loss at that order. Gradient through the sorted errors only."""
    if not x.shape[1]:
        return x.sum(1) * 0
    errors = 1 - x * (2 * y.float() - 1)
    errors_sorted, permutation = errors.sort(dim=1, descending=True)
    truth = y.float().gather(1, permutation)
    positives = truth.sum(1, keepdim=True)
    jaccard = 1 - (positives - truth.cumsum(1)) / (positives + (1 - truth).cumsum(1))
    gradient = torch.cat([jaccard[:, :1], jaccard[:, 1:] - jaccard[:, :-1]], dim=1)
    return (F.relu(errors_sorted) * gradient).sum(1)


def null_focal(x):
    """[Q] focal of each query against an empty mask (the control's null-mask term), mean over valid hits."""
    s = x.sigmoid()
    return (s.square() * F.softplus(x)).sum(-1) / max(x.shape[1], 1)


def lovasz_pairs(x, y, chunk):
    """[Q, P] Lovasz hinge of every query-target pair, in chunks of `chunk` pairs (no gradient: matching cost)."""
    queries, particles = x.shape[0], y.shape[0]
    values = x.new_empty(queries * particles)
    for start in range(0, queries * particles, chunk):
        index = torch.arange(start, min(start + chunk, queries * particles), device=x.device)
        values[index] = lovasz_hinge_rows(x[index // particles], y[index % particles])
    return values.view(queries, particles)


def lovasz_cost(x, z, y, weights):
    """[Q, P]: the control's cost with 2 D + 50 F replaced by lovasz x L_qp (or Dice with cost='dice'):
    -object sigmoid(z_q) + lovasz L_qp - null (P / U) F0_q, the null baseline as repair_model.null_adjusted_cost."""
    queries, particles = x.shape[0], y.shape[0]
    if weights['cost'] == 'dice':
        s, yf = x.sigmoid(), y.float()
        mask = 1 - (2 * s @ yf.T + 1) / (s.sum(1)[:, None] + yf.sum(1)[None] + 1)
    else:
        mask = lovasz_pairs(x, y, int(weights['cost_chunk']))
    unmatched = queries - particles
    scale = weights['null'] * particles / unmatched if unmatched > 0 else 0.0
    return weights['lovasz'] * mask - weights['object'] * z.sigmoid()[:, None] - scale * null_focal(x)[:, None]


def lovasz_loss(x, z, y, w, order, weights):
    queries, particles = x.shape[0], y.shape[0]
    matched, unmatched = order[:particles], order[particles:]
    t = torch.zeros(queries, device=z.device)
    t[matched] = 1
    terms = {'object_bce': weights['object'] * F.binary_cross_entropy_with_logits(z, t)}
    if particles:
        terms['mask_lovasz'] = weights['lovasz'] * (w * lovasz_hinge_rows(x[matched], y)).sum() / w.sum()
    else:
        terms['mask_lovasz'] = x.sum() * 0
    terms['null_mask_focal'] = weights['null'] * null_focal(x[unmatched]).mean() if len(unmatched) else x.sum() * 0
    return terms


def hit_owner(y):
    """[H] index of the target each hit is on (-1: none). Targets are disjoint in the caches (one hit, one target);
    for an overlapping hit the last target wins."""
    owner = torch.full((y.shape[1],), -1, dtype=torch.long, device=y.device)
    target, hit = y.nonzero(as_tuple=True)
    owner[hit] = target
    return owner


NEGATIVE_EPS = 1e-6  # -log(1 - c) is continued linearly above c = 1 - eps (finite value, gradient kept)


def _negative_chunk(s_rows, s, owner_rows, owner, rows):
    """Sum over one row chunk of -log(1 - c_ij) over negative pairs (i != j, not on the same target)."""
    c = s_rows.T @ s
    same = (owner_rows[:, None] == owner[None]) & (owner_rows[:, None] >= 0)
    same[torch.arange(len(rows), device=s.device), rows] = True  # i = j is no pair
    capped = c.clamp(max=1 - NEGATIVE_EPS)
    return ((-torch.log1p(-capped) + (c - capped) / NEGATIVE_EPS) * ~same).sum()


def pairwise_terms(x, noise, y, w, weights):
    """pairwise_coassign terms of one event and layer (no assignment).

    S = softmax over [x_1h..x_Qh, b] restricted to the Q query rows; c_ij = sum_q S_qi S_qj (the noise slot does not
    co-assign). Positives: ordered pairs i != j on the same target p (n_p >= 2), weight w_p / (n_p (n_p - 1)) / W,
    W = sum of those w_p, so every target counts equally. Negatives: every other ordered pair i != j over the valid
    hits (hits on no target are negatives with every hit), mean over their count. L = pair (L_pos + L_neg) / 2."""
    queries, hits = x.shape
    log_s = torch.cat([x, noise.float().expand(1, hits)], dim=0).log_softmax(0)[:queries]
    s = log_s.exp()
    zero = x.sum() * 0
    owner = hit_owner(y)
    sizes = y.float().sum(1)
    positive, negative = zero, zero
    eligible = sizes >= 2
    if y.shape[0] and bool(eligible.any()):
        # Positive pairs only (sum_p n_p (n_p - 1) of them), log c in log space: no underflow for split targets.
        on_target = (owner >= 0).nonzero().squeeze(-1)
        target = owner[on_target]
        same = target[:, None] == target[None]
        same.fill_diagonal_(False)
        first, second = same.nonzero(as_tuple=True)
        log_c = torch.logsumexp(log_s[:, on_target[first]] + log_s[:, on_target[second]], dim=0)
        size = sizes[target[first]]
        weight = w[target[first]] / (size * (size - 1)) / w[eligible].sum()
        positive = (weight * -log_c).sum()
    count = hits * (hits - 1) - float((sizes * (sizes - 1)).sum())
    if count > 0:
        chunk = int(weights['chunk'])
        for start in range(0, hits, chunk):
            rows = torch.arange(start, min(start + chunk, hits), device=x.device)
            arguments = (s[:, rows], s, owner[rows], owner, rows)
            if torch.is_grad_enabled() and s.requires_grad:
                negative = negative + checkpoint(_negative_chunk, *arguments, use_reentrant=False)
            else:
                negative = negative + _negative_chunk(*arguments)
        negative = negative / count
    return {'pair_positive': weights['pair'] * positive / 2, 'pair_negative': weights['pair'] * negative / 2}


@torch.no_grad()
def sinkhorn_converged_plan(cost, eps, tol, max_iters, check_every=10):
    """Log-domain Sinkhorn (float64) on a square cost with unit row and column sums, iterated until the largest row
    and column marginal error is below `tol` (checked every `check_every` iterations) or `max_iters`.
    Returns (plan, log plan, iterations, residual); a non-finite cost returns the uniform plan, 0 iterations, nan."""
    size = cost.shape[0]
    if not bool(torch.isfinite(cost).all()):
        plan = torch.full_like(cost, 1 / size, dtype=torch.float64)
        return plan, plan.log(), 0, float('nan')
    log_k = -cost.double() / eps
    a, b = log_k.new_zeros(size), log_k.new_zeros(size)
    iterations, residual = 0, float('inf')
    while iterations < max_iters:
        a = -torch.logsumexp(log_k + b[None], dim=1)
        b = -torch.logsumexp(log_k + a[:, None], dim=0)
        iterations += 1
        if iterations % check_every == 0 or iterations == max_iters:
            plan = (log_k + a[:, None] + b[None]).exp()
            residual = max(float((plan.sum(1) - 1).abs().max()), float((plan.sum(0) - 1).abs().max()))
            if residual < tol:
                break
    log_plan = log_k + a[:, None] + b[None]
    return log_plan.exp(), log_plan, iterations, residual


def sinkhorn_converged_terms(x, z, y, w, weights, log, name):
    """Entropic OT value at the converged plan: (1/P)[<Pi, C> + eps sum Pi (log Pi - 1)], Pi detached, so the
    gradient is the envelope gradient Pi / P with respect to the square cost C (round-1 sinkhorn's square_cost)."""
    pair, null = focal_terms(x, y)
    particles = y.shape[0]
    if not particles:
        return {'sinkhorn': weights['object'] * F.softplus(z).mean() + weights['null'] * null.mean()}
    cost = square_cost(pair, null, z, w, weights)
    plan, log_plan, iterations, residual = sinkhorn_converged_plan(
        cost.detach(), weights['eps'], weights['tol'], int(weights['max_iters'])
    )
    entropy = float((plan * (log_plan - 1)).sum())
    log[f'train/sinkhorn/{name}/iterations'] = max(log.get(f'train/sinkhorn/{name}/iterations', 0), iterations)
    log[f'train/sinkhorn/{name}/residual'] = max(log.get(f'train/sinkhorn/{name}/residual', 0.0), residual)
    return {'sinkhorn': ((plan.to(cost.dtype) * cost).sum() + weights['eps'] * entropy) / particles}


# Section: round-2 model-level loss


def install_round2_loss(model, kind, weights):
    """model.loss for the round-2 kinds with a replaced loss. Hungarian kinds solve every decoder layer of an event at
    once with the model's configured solver (parallel_matching.solve_layers, the control's matching path) after the
    control's non-finite guard (graph_attention.finite_costs), which fills model.matching_report; pairwise_coassign and
    sinkhorn_converged train without an assignment and solve one only in evaluation, for the diagnostic metrics."""
    from ..graph_attention import finite_costs
    from ..parallel_matching import solve_layers

    learned = getattr(model, 'loss_variant_noise', None)
    hungarian = kind in {'softmax_ce_lossonly', 'softmax_ce_tracknorm_noobj', 'lovasz_matched'}
    names = {
        'softmax_ce_lossonly': ('mask_ce', 'object_bce'),
        'softmax_ce_tracknorm_noobj': ('mask_ce',),
        'lovasz_matched': ('mask_lovasz', 'null_mask_focal', 'object_bce'),
    }.get(kind)

    def noise(x):
        return learned if learned is not None else x.new_zeros(())

    @torch.no_grad()
    def cost_of(x, z, y, w, weights):
        if kind == 'softmax_ce_lossonly':
            return softmax_cost(softmax_logp(x, noise(x)), y, z, w, weights)
        if kind == 'softmax_ce_tracknorm_noobj':
            return tracknorm_cost(softmax_logp(x, noise(x)), y, w, weights)
        if kind == 'lovasz_matched':
            return lovasz_cost(x, z, y, weights)
        if kind == 'pairwise_coassign':  # evaluation only: the CE assignment, for the diagnostic metrics
            return softmax_cost(softmax_logp(x, noise(x)), y, z, w, {'object': 0.0, 'ce': 1.0})
        pair, null = focal_terms(x, y)
        return shared_cost(pair, null, z, w, weights)

    def matched_terms(x, z, y, w, order, weights):
        if kind == 'softmax_ce_lossonly':
            return softmax_loss(softmax_logp(x, noise(x)), y, z, w, order, weights)
        if kind == 'softmax_ce_tracknorm_noobj':
            return tracknorm_loss(softmax_logp(x, noise(x)), y, w, order, weights)
        return lovasz_loss(x, z, y, w, order, weights)

    def checkpointed(x, z, y, w, order, weights):
        def values(x, z):
            terms = matched_terms(x, z, y, w, order, weights)
            return tuple(terms[key] for key in names)

        return dict(zip(names, checkpoint(values, x, z, use_reentrant=False), strict=True))

    def loss(self, outputs, targets):
        report = self.matching_report = {'nonfinite_cost_layers': [], 'solver_fallbacks': 0}
        log = self.loss_variant_log = {}
        need_order = hungarian or not self.training
        batch = targets['particle_valid'].shape[0]
        layers = [name for name, layer in outputs.items() if MASK_TASK in layer]
        per_event = {name: [] for name in layers}
        orders = {name: [] for name in layers}
        with torch.autocast(device_type=targets['particle_valid'].device.type, enabled=False):
            for event in range(batch):
                values = {name: event_inputs(outputs[name], targets, event) for name in layers}
                # A layer without an object output (layer 0) keeps only the mask terms, as in the control.
                layer_weights = {
                    name: weights
                    if OBJECT_TASK in outputs[name] or 'object' not in weights
                    else {**weights, 'object': 0.0}
                    for name in layers
                }
                event_orders = dict.fromkeys(layers)
                if need_order:
                    costs = {name: cost_of(*values[name], layer_weights[name])[None] for name in layers}
                    particles = next(iter(values.values()))[2].shape[0]
                    valid = torch.ones((1, particles), dtype=torch.bool)
                    costs = finite_costs(costs, valid, report)
                    solved = solve_layers(
                        list(costs.values()),
                        valid,
                        self.matcher.solver,
                        max(int(getattr(self, 'parallel_matching', 0) or 0), 1),
                        report=report,
                    )
                    event_orders = {
                        name: order[0].to(targets['particle_valid'].device)
                        for name, order in zip(costs, solved, strict=True)
                    }
                for name in layers:
                    x, z, y, w = values[name]
                    weights_here, order = layer_weights[name], event_orders[name]
                    if kind == 'pairwise_coassign':
                        terms = pairwise_terms(x, noise(x), y, w, weights_here)
                    elif kind == 'sinkhorn_converged':
                        terms = sinkhorn_converged_terms(x, z, y, w, weights_here, log, name)
                    elif torch.is_grad_enabled() and x.requires_grad:
                        terms = checkpointed(x, z, y, w, order, weights_here)
                    else:
                        terms = matched_terms(x, z, y, w, order, weights_here)
                    per_event[name].append(terms)
                    orders[name].append(order)
        losses = {
            name: {
                MASK_TASK: {
                    key: torch.stack([terms[key] for terms in per_event[name]]).mean() for key in per_event[name][0]
                }
            }
            for name in layers
        }
        if need_order:
            rows = torch.arange(batch, device=targets['particle_valid'].device)[:, None]
            for name in layers:
                index = torch.stack(orders[name])
                for task in self.tasks:
                    if task.name in outputs[name] and getattr(task, 'permute_loss', True):
                        for key in task.outputs:
                            outputs[name][task.name][key] = outputs[name][task.name][key][rows, index]
        return losses, targets

    model.loss = MethodType(loss, model)


def _parameters(kind, spec):
    unknown = set(spec) - set(DEFAULTS[kind])
    if unknown:
        raise ValueError(f'Unknown {kind} parameters {sorted(unknown)}.')
    return {
        **DEFAULTS[kind],
        **{key: value if isinstance(DEFAULTS[kind][key], str) else float(value) for key, value in spec.items()},
    }


def apply(model, spec):
    """Install `spec` on `model`; returns the normalised record (stored in the run config)."""
    if not spec:
        return None
    spec = dict(spec)
    kind = spec.pop('kind', None)
    if kind not in KINDS:
        raise ValueError(f'loss_variant kind must be one of {sorted(KINDS)}.')
    model.loss_variant_kind = kind
    mask_task = next(task for task in model.tasks if task.name == MASK_TASK)
    if kind in {'dice_only', 'focal_only'}:
        if spec:
            raise ValueError(f'{kind} takes no parameters.')
        drop = 'mask_focal' if kind == 'dice_only' else 'mask_dice'
        mask_task.losses = {k: v for k, v in mask_task.losses.items() if k != drop}
        mask_task.costs = {k: v for k, v in mask_task.costs.items() if k != drop}
        return {'kind': kind, 'mask_losses': dict(mask_task.losses), 'mask_costs': dict(mask_task.costs)}
    if kind == 'focal_rescaled':
        if set(spec) != {'scale'} or not float(spec['scale']) > 0:
            raise ValueError('focal_rescaled takes exactly one positive parameter, scale.')
        scale = float(spec['scale'])
        mask_task.losses = {
            k: v * scale if k == 'mask_focal' else v for k, v in mask_task.losses.items() if k != 'mask_dice'
        }
        mask_task.costs = {
            k: v * scale if k == 'mask_focal' else v for k, v in mask_task.costs.items() if k != 'mask_dice'
        }
        return {
            'kind': kind,
            'scale': scale,
            'mask_losses': dict(mask_task.losses),
            'mask_costs': dict(mask_task.costs),
        }
    if kind in {'final_only', 'ownership_attention_only'}:
        if spec:
            raise ValueError(f'{kind} takes no parameters.')
        if kind == 'final_only':
            install_final_only(model)
        else:
            install_ownership_attention(model, lambda logits: logits.new_zeros(()))
        return {'kind': kind}
    weights = _parameters(kind, spec)
    if kind == 'lovasz_matched' and weights['cost'] not in {'lovasz', 'dice'}:
        raise ValueError("lovasz_matched cost must be 'lovasz' or 'dice'.")
    if kind in {'softmax_ce', 'softmax_full'}:
        install_softmax_forward(model)
        install_denoising_ce(model, weights['ce'])
    elif kind in OWNERSHIP_EXISTENCE:
        model.loss_variant_noise = nn.Parameter(torch.zeros(()))
        noise = model.loss_variant_noise
        install_ownership_attention(model, lambda logits: noise)
        install_ownership_predict(model)
    if kind in ROUND1_KINDS:
        install_loss(model, kind, weights)
    elif kind in APPENDIX_KINDS:
        install_appendix_loss(model, kind, weights)
    else:
        install_round2_loss(model, kind, weights)
    return {'kind': kind, **weights}
