"""PU0 ablation-appendix matching and decoding arms.

Arms implemented here behind opt-in plan keys / inference flags (absent in the default plan):
  shared_cost   loss_variant: {"kind": "shared_cost"}
                Full default loss (Dice 2, focal 50, object BCE 0.1, null-mask focal 5) used as both matching cost
                and training loss, solved per decoder output with the model's configured locked solver
                (parallel_matching.solve_layers + graph_attention.finite_costs).
  sinkhorn      loss_variant: {"kind": "sinkhorn_full"}
                Entropic transport on the full square [Q, Q] default cost C (P real columns, Q - P dustbin columns,
                Dice included, unit row and column marginals), iterated in log domain (float64) at eps = 0.03 until
                max(|Pi 1 - 1|_inf, |Pi^T 1 - 1|_inf) < 1e-3 with cap 5,000; Pi_eps detached, loss = <Pi_eps, C>
                (no entropy term), with per-output and step-level cap-hit logging in model.loss_variant_log.
                Plan key eps_scale ('none' = the first sinkhorn_eg arm, the default;
                'targets' = plan solved on P * C, arm sinkhorn_ts; 'range'); the decoder outputs of an event are
                solved in one batched call (sinkhorn_full_plans), with the serial solver's per-output results.
  softmax_full  loss_variant: {"kind": "softmax_full"}
                Round-1 softmax_ce objective, learned noise logit, ownership attention, and ownership decoding,
                solved with the model's configured locked solver (assignment_solver) instead of hardcoded SciPy.
  own_decoding  Inference-only flag (--decoding ownership / decoding='ownership' / install_ownership_decoding):
                argmax ownership over the Q queries and a fixed zero-logit noise slot applied to default checkpoints,
                keeping the trained object head's flow_valid_prob unchanged.
"""

import math
from contextlib import contextmanager
from types import MethodType

import torch
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

OBJECT_TASK, MASK_TASK = 'flow_valid', 'flow_sihit_assignment'
DECODING_MODES = ('default', 'ownership')

APPENDIX_KINDS = {'shared_cost', 'sinkhorn_full', 'softmax_full'}
APPENDIX_DEFAULTS = {
    'shared_cost': {'object': 0.1, 'dice': 2.0, 'focal': 50.0, 'null': 5.0},
    'sinkhorn_full': {
        'object': 0.1,
        'dice': 2.0,
        'focal': 50.0,
        'null': 5.0,
        'eps': 0.03,
        'tol': 1e-3,
        'max_iters': 5000,
        'eps_scale': 'none',
    },
    'softmax_full': {'object': 0.1, 'ce': 2.0},
}


def dice_and_focal_terms(x, y):
    """Pair Dice D [Q, P], pair per-hit-mean focal F [Q, P], and null focal F0 [Q] over valid hits (fp32)."""
    queries, hits = x.shape
    particles = y.shape[0]
    if not hits:
        return x.new_zeros((queries, particles)), x.new_zeros((queries, particles)), x.new_zeros(queries)
    s = x.sigmoid()
    yf = y.float()
    positive = (1 - s).square() * F.softplus(-x)
    negative = s.square() * F.softplus(x)
    null = negative.sum(-1) / hits
    if not particles:
        return x.new_zeros((queries, 0)), x.new_zeros((queries, 0)), null
    dice = 1 - (2 * (s @ yf.T) + 1) / (s.sum(1)[:, None] + yf.sum(1)[None] + 1)
    focal = (positive @ yf.T + negative @ (1 - yf).T) / hits
    return dice, focal, null


def full_square_cost(x, z, y, w, weights):
    """Protocol section 2.2 (F4) square cost C [Q, Q]: <Pi, C> equals the default loss for every permutation Pi."""
    queries, particles = x.shape[0], y.shape[0]
    unmatched = queries - particles
    dice, focal, null = dice_and_focal_terms(x, y)
    bce_one = F.binary_cross_entropy_with_logits(z, torch.ones_like(z), reduction='none')
    bce_zero = F.binary_cross_entropy_with_logits(z, torch.zeros_like(z), reduction='none')
    if particles:
        denom = w.sum().clamp_min(1e-12)
        real = (weights['dice'] * dice + weights['focal'] * focal) * (w / denom)[None] + (
            weights['object'] / queries
        ) * bce_one[:, None]
    else:
        real = x.new_zeros((queries, 0))
    if unmatched > 0:
        dust = (weights['object'] / queries) * bce_zero + (weights['null'] / unmatched) * null
        dust_columns = dust[:, None].expand(queries, unmatched)
    else:
        dust_columns = x.new_zeros((queries, 0))
    return torch.cat([real, dust_columns], dim=1)


def full_rect_cost(x, z, y, w, weights):
    """Rectangular [Q, P] cost C_qp^real - C_q^dust equivalent to minimising <Pi, C> over Q x Q permutations."""
    queries, particles = x.shape[0], y.shape[0]
    if not particles:
        return x.new_zeros((queries, 0))
    unmatched = queries - particles
    dice, focal, null = dice_and_focal_terms(x, y)
    bce_diff = F.binary_cross_entropy_with_logits(
        z, torch.ones_like(z), reduction='none'
    ) - F.binary_cross_entropy_with_logits(z, torch.zeros_like(z), reduction='none')
    denom = w.sum().clamp_min(1e-12)
    cost = (weights['dice'] * dice + weights['focal'] * focal) * (w / denom)[None] + (
        weights['object'] / queries
    ) * bce_diff[:, None]
    if unmatched > 0:
        cost = cost - (weights['null'] / unmatched) * null[:, None]
    return cost


def full_loss(x, z, y, w, order, weights):
    """Default loss terms at query permutation `order` (matched queries order[:P], unmatched order[P:])."""
    queries, particles, hits = x.shape[0], y.shape[0], x.shape[1]
    matched, unmatched = order[:particles], order[particles:]
    target = torch.zeros(queries, device=z.device)
    target[matched] = 1
    terms = {'object_bce': weights['object'] * F.binary_cross_entropy_with_logits(z, target)}
    if particles and hits:
        xm = x[matched]
        sm, yf = xm.sigmoid(), y.float()
        dice_rows = 1 - (2 * (sm * yf).sum(-1) + 1) / (sm.sum(-1) + yf.sum(-1) + 1)
        pos_m = (1 - sm).square() * F.softplus(-xm)
        neg_m = sm.square() * F.softplus(xm)
        focal_rows = (yf * pos_m + (1 - yf) * neg_m).sum(-1) / hits
        denom = w.sum().clamp_min(1e-12)
        terms['mask_dice'] = weights['dice'] * (w * dice_rows).sum() / denom
        terms['mask_focal'] = weights['focal'] * (w * focal_rows).sum() / denom
    else:
        zero = x.sum() * 0
        terms['mask_dice'] = zero
        terms['mask_focal'] = zero
    if len(unmatched) and hits:
        xu = x[unmatched]
        su = xu.sigmoid()
        terms['null_mask_focal'] = weights['null'] * ((su.square() * F.softplus(xu)).sum(-1) / hits).mean()
    else:
        terms['null_mask_focal'] = x.sum() * 0
    return terms


EPS_SCALES = ('none', 'targets', 'range')


def cost_scale(cost, particles, mode):
    """Factor the square cost is multiplied by before the Sinkhorn solve (the loss stays <Pi, C>).

    C is the default loss normalised per target, so its entries are O(1/P); eps 0.03 was chosen for the pilot square
    cost, which is P times larger (loss_variants.square_cost). 'none' = the sinkhorn_eg arm (plan on C, near-uniform at
    eps 0.03); 'targets' = plan on P * C (eps_eff = eps / P); 'range' = plan on
    C / (range of the double-centred C)."""
    if mode == 'targets':
        return float(max(particles, 1))
    if mode == 'range' and cost.numel() and bool(torch.isfinite(cost).all()):
        # row and column constants do not change a plan with fixed marginals: use the range of the double-centred C
        c = cost.double()
        inter = c - c.mean(1, keepdim=True) - c.mean(0, keepdim=True) + c.mean()
        return 1.0 / max(float(inter.max() - inter.min()), 1e-12)
    return 1.0


@torch.no_grad()
def sinkhorn_batched_plans(cost, eps, tol, max_iters, check_every=10):
    """Log-domain Sinkhorn (float64) on a batch of finite square costs [B, N, N], unit row and column sums.

    Same updates as loss_variants.sinkhorn_converged_plan run on each cost separately: every output is checked every
    `check_every` iterations and frozen (its potentials stop changing) as soon as its largest marginal error is below
    `tol`, so each output's plan, iteration count and residual are those of the serial solver; one host sync per check
    for the whole batch instead of one per output. Returns (plans [B, N, N] float64, iterations list, residual list)."""
    batch, size = cost.shape[0], cost.shape[1]
    if not batch or not size:
        return cost.double().clone(), [0] * batch, [0.0] * batch
    log_k = -cost.double() / eps
    a, b = log_k.new_zeros((batch, size)), log_k.new_zeros((batch, cost.shape[2]))
    active = torch.ones(batch, dtype=torch.bool, device=cost.device)
    open_ = list(range(batch))
    iterations, residuals = [0] * batch, [float('inf')] * batch
    step = 0
    while step < max_iters and open_:
        a_new = -torch.logsumexp(log_k + b[:, None], dim=2)
        b_new = -torch.logsumexp(log_k + a_new[:, :, None], dim=1)
        a = torch.where(active[:, None], a_new, a)
        b = torch.where(active[:, None], b_new, b)
        step += 1
        if step % check_every == 0 or step == max_iters:
            plan = (log_k + a[:, :, None] + b[:, None]).exp()
            res = torch.maximum((plan.sum(2) - 1).abs().amax(1), (plan.sum(1) - 1).abs().amax(1)).tolist()
            still = []
            for i in open_:
                iterations[i], residuals[i] = step, res[i]
                if res[i] < tol:
                    active[i] = False
                else:
                    still.append(i)
            open_ = still
    return (log_k + a[:, :, None] + b[:, None]).exp(), iterations, residuals


@torch.no_grad()
def sinkhorn_full_plans(entries, log, report):
    """Detached Sinkhorn plans on the full square cost C of several decoder outputs of one event, solved together.

    entries: list of (name, x, z, y, w, weights); eps, tol, max_iters and eps_scale are taken from the first entry
    (they are arm-level parameters; only 'object' differs between outputs). Non-finite costs get the uniform plan,
    0 iterations and a nan residual, as in the serial solver. Logs per output: iterations, residual and capped (max
    over the events of the update), cost_scale, row_entropy (mean row entropy / log Q) and targets_mass_gt_half
    (fraction of real targets whose largest plan entry exceeds 0.5). Returns [(plan, capped)] in entry order."""
    if not entries:
        return []
    first = entries[0][5]
    max_iters = int(first['max_iters'])
    eps, tol = float(first['eps']), float(first['tol'])
    mode = first.get('eps_scale', 'none')
    costs, scales, particles = [], [], []
    for _name, x, z, y, w, weights in entries:
        cost = full_square_cost(x.detach(), z.detach(), y, w, weights)
        costs.append(cost)
        particles.append(y.shape[0])
        scales.append(cost_scale(cost, y.shape[0], mode))
    finite = [bool(f) for f in torch.stack([torch.isfinite(c).all() for c in costs]).tolist()]
    plans = [None] * len(entries)
    iters, resid = [0] * len(entries), [float('nan')] * len(entries)
    groups = {}
    for i, cost in enumerate(costs):
        if finite[i]:
            groups.setdefault(tuple(cost.shape), []).append(i)
        else:
            plans[i] = torch.full_like(cost, 1 / max(cost.shape[0], 1), dtype=torch.float64)
            name = entries[i][0]
            if report is not None and name not in report.setdefault('nonfinite_cost_layers', []):
                report['nonfinite_cost_layers'].append(name)
    for index in groups.values():
        stacked = torch.stack([costs[i] * scales[i] for i in index])
        solved, its, res = sinkhorn_batched_plans(stacked, eps, tol, max_iters, check_every=min(10, max_iters))
        for k, i in enumerate(index):
            plans[i], iters[i], resid[i] = solved[k], its[k], res[k]
    stats = []
    for i, plan in enumerate(plans):
        if plan.numel():
            rows = plan / plan.sum(1, keepdim=True).clamp_min(1e-300)
            entropy = -(rows * rows.clamp_min(1e-300).log()).sum(1).mean() / math.log(max(plan.shape[0], 2))
            mass = (plan[:, : particles[i]].amax(0) > 0.5).sum() / particles[i] if particles[i] else plan.new_ones(())
            stats.append(torch.stack([entropy, mass.to(plan.dtype)]))
        else:
            stats.append(torch.full((2,), float('nan'), dtype=torch.float64, device=plan.device))
    stats = torch.stack(stats).tolist()
    out = []
    for i, (name, x, *_rest) in enumerate(entries):
        iterations, residual = iters[i], resid[i]
        capped = bool(finite[i] and iterations >= max_iters and not (residual < tol))
        log[f'train/sinkhorn/{name}/iterations'] = max(log.get(f'train/sinkhorn/{name}/iterations', 0), iterations)
        prev_res = log.get(f'train/sinkhorn/{name}/residual')
        log[f'train/sinkhorn/{name}/residual'] = (
            residual if prev_res is None or math.isnan(residual) else max(prev_res, residual)
        )
        log[f'train/sinkhorn/{name}/capped'] = max(log.get(f'train/sinkhorn/{name}/capped', 0.0), float(capped))
        log[f'train/sinkhorn/{name}/cost_scale'] = scales[i]
        log[f'train/sinkhorn/{name}/row_entropy'] = stats[i][0]
        log[f'train/sinkhorn/{name}/targets_mass_gt_half'] = stats[i][1]
        out.append((plans[i].to(dtype=x.dtype), capped))
    return out


def sinkhorn_full_plan(x, z, y, w, weights, log, report, name):
    """Detached Sinkhorn plan of one decoder output (sinkhorn_full_plans with a single entry)."""
    return sinkhorn_full_plans([(name, x, z, y, w, weights)], log, report)[0]


def validate_appendix_parameters(kind, weights):
    if kind == 'sinkhorn_full':
        max_iters = weights['max_iters']
        if not float(weights['eps']) > 0:
            raise ValueError('sinkhorn_full eps must be positive.')
        if not float(weights['tol']) >= 0:
            raise ValueError('sinkhorn_full tol must be non-negative.')
        if int(max_iters) != max_iters or int(max_iters) < 1:
            raise ValueError('sinkhorn_full max_iters must be a positive integer.')
        weights['max_iters'] = int(max_iters)
        if weights.get('eps_scale', 'none') not in EPS_SCALES:
            raise ValueError(f'sinkhorn_full eps_scale must be one of {EPS_SCALES}.')


def install_appendix_loss(model, kind, weights):
    """Install model.loss for shared_cost, sinkhorn_full, or softmax_full."""
    from ..graph_attention import finite_costs
    from ..parallel_matching import solve_layers
    from .loss_variants import event_inputs, softmax_cost, softmax_logp, softmax_loss

    validate_appendix_parameters(kind, weights)
    learned = getattr(model, 'loss_variant_noise', None)
    hungarian = kind in {'shared_cost', 'softmax_full'}
    names = {
        'shared_cost': ('object_bce', 'mask_dice', 'mask_focal', 'null_mask_focal'),
        'softmax_full': ('mask_ce', 'object_bce'),
        'sinkhorn_full': ('sinkhorn',),
    }[kind]
    if kind == 'sinkhorn_full':
        model.sinkhorn_cap_counts = {'capped_outputs': 0, 'total_outputs': 0}

    def noise(x):
        return learned if learned is not None else x.new_zeros(())

    @torch.no_grad()
    def cost_of(x, z, y, w, weights_here):
        if kind == 'softmax_full':
            return softmax_cost(softmax_logp(x, noise(x)), y, z, w, weights_here)
        return full_rect_cost(x, z, y, w, weights_here)

    def matched_terms(x, z, y, w, order, weights_here):
        if kind == 'softmax_full':
            return softmax_loss(softmax_logp(x, noise(x)), y, z, w, order, weights_here)
        return full_loss(x, z, y, w, order, weights_here)

    def checkpointed_matched(x, z, y, w, order, weights_here):
        def values(x, z):
            terms = matched_terms(x, z, y, w, order, weights_here)
            return tuple(terms[key] for key in names)

        return dict(zip(names, checkpoint(values, x, z, use_reentrant=False), strict=True))

    def sinkhorn_value(x, z, y, w, plan, weights_here):
        def value_fn(x, z):
            return ((plan * full_square_cost(x, z, y, w, weights_here)).sum(),)

        if torch.is_grad_enabled() and (x.requires_grad or z.requires_grad):
            (val,) = checkpoint(value_fn, x, z, use_reentrant=False)
            return {'sinkhorn': val}
        return {'sinkhorn': (plan * full_square_cost(x, z, y, w, weights_here)).sum()}

    def loss(self, outputs, targets):
        report = self.matching_report = {'nonfinite_cost_layers': [], 'solver_fallbacks': 0}
        log = self.loss_variant_log = {}
        need_order = hungarian or not self.training
        batch = targets['particle_valid'].shape[0]
        layers = [name for name, layer in outputs.items() if MASK_TASK in layer]
        per_event = {name: [] for name in layers}
        orders = {name: [] for name in layers}
        capped_outputs, total_outputs = 0, 0
        with torch.autocast(device_type=targets['particle_valid'].device.type, enabled=False):
            for event in range(batch):
                values = {name: event_inputs(outputs[name], targets, event) for name in layers}
                layer_weights = {
                    name: weights
                    if OBJECT_TASK in outputs[name] or 'object' not in weights
                    else {**weights, 'object': 0.0}
                    for name in layers
                }
                event_orders = dict.fromkeys(layers)
                if kind == 'sinkhorn_full':
                    solved_plans = dict(
                        zip(
                            layers,
                            sinkhorn_full_plans(
                                [(name, *values[name], layer_weights[name]) for name in layers],
                                log,
                                report,
                            ),
                            strict=True,
                        )
                    )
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
                    if kind == 'sinkhorn_full':
                        plan, capped = solved_plans[name]
                        terms = sinkhorn_value(x, z, y, w, plan, weights_here)
                        capped_outputs += int(capped)
                        total_outputs += 1
                    elif torch.is_grad_enabled() and (x.requires_grad or z.requires_grad):
                        terms = checkpointed_matched(x, z, y, w, order, weights_here)
                    else:
                        terms = matched_terms(x, z, y, w, order, weights_here)
                    per_event[name].append(terms)
                    orders[name].append(order)
        if kind == 'sinkhorn_full':
            log['train/sinkhorn/capped_outputs'] = float(capped_outputs)
            log['train/sinkhorn/total_outputs'] = float(total_outputs)
            log['train/sinkhorn/capped_fraction'] = float(capped_outputs) / max(total_outputs, 1)
            if self.training:
                self.sinkhorn_cap_counts['capped_outputs'] += capped_outputs
                self.sinkhorn_cap_counts['total_outputs'] += total_outputs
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


def install_ownership_decoding(model):
    """Standalone inference-only ownership decoding on default checkpoints (fixed zero noise logit).

    Transforms mask predictions via per-hit softmax over [x_1h..x_Qh, 0] and argmax ownership (owners mapped to
    0.5 + 0.5 * pi >= 0.5, non-owners to 0.5 * pi <= 0.25 < 0.4), while preserving the trained object head's
    flow_valid_prob and leaving forward, attention masks, state_dict, and loss untouched.
    """
    from .loss_variants import OWNERSHIP_EXISTENCE, ownership, ownership_scores

    kind = getattr(model, 'loss_variant_kind', None)
    if kind in OWNERSHIP_EXISTENCE | {'softmax_ce', 'softmax_full'}:
        raise ValueError(f'Model with loss_variant {kind!r} already decodes by ownership.')
    if getattr(model, 'ownership_decoding', False):
        return model
    task = next(task for task in model.tasks if task.name == MASK_TASK)
    key = task.output_object_hit + '_logit'
    source_predict = model.predict

    def predict(self, outputs):
        predictions = source_predict(outputs)
        for layer, tasks in outputs.items():
            if MASK_TASK not in tasks:
                continue
            logits = tasks[MASK_TASK][key].detach()
            owns, probabilities = ownership(logits, logits.new_zeros(()))
            entry = predictions[layer].setdefault(MASK_TASK, {})
            entry[task.output_object_hit + '_valid'] = owns
            entry[task.output_object_hit + '_valid_prob'] = ownership_scores(owns, probabilities)
        return predictions

    model._default_predict = source_predict
    model.predict = MethodType(predict, model)
    model.ownership_decoding = True
    return model


@contextmanager
def ownership_decoding_context(model, decoding='default'):
    """Temporarily apply standalone ownership decoding when decoding == 'ownership'; no-op for 'default'."""
    if decoding not in DECODING_MODES:
        raise ValueError(f'decoding must be one of {DECODING_MODES}, got {decoding!r}.')
    if decoding == 'default':
        yield model
        return
    already = bool(getattr(model, 'ownership_decoding', False))
    install_ownership_decoding(model)
    try:
        yield model
    finally:
        if not already:
            model.predict = model._default_predict
            del model._default_predict
            model.ownership_decoding = False
