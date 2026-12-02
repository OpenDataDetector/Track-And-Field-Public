"""Explicit, opt-in ablations around the immutable paper model."""
from types import MethodType

import torch
from hepattn.models.task import Task
from torch import nn
from torch.nn import functional as F

VARIANTS = {
    'control': {},
    'cosine': {},
    'normalized': {'normalize_focal': True},
    'auxiliary': {'auxiliary': True},
    'normalized_auxiliary': {'normalize_focal': True, 'auxiliary': True},
    'property_matching': {'normalize_focal': True, 'auxiliary': True, 'property_matching': True},
    'quality': {'quality': True},
    'geometry': {'geometry': True},
    'rank': {'rank': True},
}


def attach_sidecar(batch, sidecar, options):
    """Join by persisted IDs, never by incidental row order; labels stay in targets."""
    inputs, targets = (dict(part) for part in batch)
    if int(targets['event_id']) != sidecar['event_id']:
        raise ValueError('Sidecar event mismatch.')
    if options.get('geometry'):
        order = sidecar['hit_id'].argsort()
        ids = inputs['sihit_original_hit_id'][0]
        positions = torch.searchsorted(sidecar['hit_id'][order], ids)
        if bool((positions >= len(order)).any()) or not torch.equal(sidecar['hit_id'][order[positions]], ids):
            raise ValueError('Sidecar hit-ID mismatch.')
        inputs['sihit_strip_geometry'] = sidecar['geometry'][order[positions]].unsqueeze(0)
    if options.get('auxiliary') or options.get('rank'):
        valid = targets['particle_valid']
        ids = targets['particle_id'][valid]
        positions = torch.searchsorted(sidecar['particle_id'], ids)
        if bool((positions >= len(sidecar['particle_id'])).any()) or not torch.equal(sidecar['particle_id'][positions], ids):
            raise ValueError('Sidecar particle-ID mismatch.')
        targets['particle_parameters'] = torch.zeros((*valid.shape, 4))
        targets['particle_parameters'][valid] = sidecar['parameters'][positions]
        targets['particle_pt'] = torch.zeros(valid.shape)
        targets['particle_pt'][valid] = sidecar['pt'][positions]
    return inputs, targets


def ranked_targets(targets):
    """Stable descending pT with invalid slots last; all particle fields move together."""
    valid = targets['particle_valid']
    rank = targets['particle_pt'].masked_fill(~valid, -torch.inf).argsort(dim=1, descending=True, stable=True)
    result = dict(targets)
    for name, value in targets.items():
        if name.startswith('particle_') and value.ndim >= 2 and value.shape[:2] == valid.shape:
            index = rank.reshape(*rank.shape, *([1] * (value.ndim - 2))).expand_as(value)
            result[name] = value.gather(1, index)
    return result


class TrackParameterTask(Task):
    def __init__(self, dim, property_matching=False):
        super().__init__(has_intermediate_loss=False)
        self.name = 'track_parameters'
        self.outputs = ['flow_parameters']
        self.net = nn.Sequential(nn.Linear(dim, 128), nn.SiLU(), nn.Linear(128, 4))
        self.property_matching = property_matching
        self.match_weight = 0.

    def forward(self, x):
        return {'flow_parameters': self.net(x['query_embed'])}

    def predict(self, outputs):
        return {'flow_parameters': outputs['flow_parameters'].detach()}

    def loss(self, outputs, targets):
        valid = targets['particle_valid']
        pred = outputs['flow_parameters'].float()
        loss = F.smooth_l1_loss(pred[valid], targets['particle_parameters'][valid]) if valid.any() else pred.sum() * 0
        return {'smooth_l1': .1 * loss}

    def cost(self, outputs, targets):
        if not self.property_matching or self.match_weight == 0:
            return {}
        pred = outputs['flow_parameters'].detach().float().unsqueeze(2)
        truth = targets['particle_parameters'].float().unsqueeze(1)
        delta = (pred - truth).abs()
        return {'parameters': self.match_weight * torch.where(delta < 1, .5 * delta.square(), delta - .5).mean(-1)}


def quality_targets(mask_logits, targets):
    """Detached best double-majority quality; duplicates deliberately remain an evaluated risk."""
    with torch.no_grad():
        pred = (mask_logits >= 0).float() * targets['sihit_valid'][:, None]
        truth = targets['particle_sihit_valid'].float()
        overlap = pred @ truth.transpose(-1, -2)
        purity = overlap / pred.sum(-1, keepdim=True).clamp_min(1)
        recall = overlap / truth.sum(-1).unsqueeze(1).clamp_min(1)
        return torch.minimum(purity, recall).masked_fill(~targets['particle_valid'][:, None], 0).amax(-1)


def configure_repair(model, options):
    """Call after loading base weights for training, before strict state loading for inference."""
    model.repair_options = dict(options)
    if options.get('relational_encoder'):
        from .relational_encoder import RelationalEncoder
        model.encoder = RelationalEncoder(model.encoder, **options['relational_encoder'])
    if 'graph_keep_fraction' in options:
        # Fraction of module-map edges kept (graph_attention.keep_edges); the graph-efficiency study.
        model.graph_keep_fraction = float(options['graph_keep_fraction'])
        if not 0 < model.graph_keep_fraction <= 1:
            raise ValueError('graph_keep_fraction must be in (0, 1].')
    if options.get('graph_oracle'):
        # Oracle graph purity x efficiency study (graph_attention.oracle_edges).
        oracle = options['graph_oracle']
        model.graph_oracle = (float(oracle['target_efficiency']), float(oracle['other_fraction']))
        if not all(0 <= value <= 1 for value in model.graph_oracle):
            raise ValueError('graph_oracle fractions must be in [0, 1].')
    if options.get('parallel_matching'):
        # Worker processes for per-layer matching (graph_attention.GraphAwareMaskFormer.loss).
        model.parallel_matching = int(options['parallel_matching'])
    if options.get('geometric_flex'):
        from .geometric_flex import GeometricFlexEncoder
        model.encoder = GeometricFlexEncoder(model.encoder, **options['geometric_flex'])
    if options.get('rotary_geometry'):
        from .rotary_window import RotaryWindowEncoder
        model.encoder = RotaryWindowEncoder(model.encoder)
    if options.get('graph_window'):
        from .graph_attention import GraphEncoder
        if not isinstance(model.encoder, GraphEncoder):
            raise ValueError('Graph/window schedule applies only to the hybrid encoder.')
        if model.encoder.union_start is not None:
            raise ValueError('The plan encoder_mask already fixed the union schedule; drop the graph_window repair.')
        schedule = options['graph_window']
        model.encoder.configure_window_union(schedule['graph_layers'], schedule.get('window_size', 512))
    if options.get('geometry'):
        input_net = model.input_nets[0]
        original = input_net.net.net[0]
        extended = nn.Linear(original.in_features + 6, original.out_features, bias=original.bias is not None)
        with torch.no_grad():
            extended.weight.zero_()
            extended.weight[:, :original.in_features].copy_(original.weight)
            if original.bias is not None:
                extended.bias.copy_(original.bias)
        input_net.net.net[0] = extended
        input_net.fields = [*input_net.fields, 'strip_geometry']
    if options.get('auxiliary'):
        model.tasks.append(TrackParameterTask(model.tasks[0].dim, options.get('property_matching', False)))
    mask_task = next(task for task in model.tasks if task.name == 'flow_sihit_assignment')
    multipliers = options.get('loss_multipliers', {})
    if set(multipliers) - {'object_bce', 'mask_dice', 'mask_focal'}:
        raise ValueError('Unknown calibrated loss component.')
    for task in model.tasks:
        if hasattr(task, 'losses'):
            task.losses = {key: value * multipliers.get(key, 1.) for key, value in task.losses.items()}
    if any(not 0 < value <= 8 for value in multipliers.values()):
        raise ValueError('Calibrated loss multipliers must be positive and at most8.')
    if options.get('normalize_focal'):
        source_cost = mask_task.cost

        def normalized_cost(self, outputs, targets):
            costs = source_cost(outputs, targets)
            return {key: value / targets['sihit_valid'].sum(-1).clamp_min(1)[:, None, None]
                    if 'focal' in key else value for key, value in costs.items()}

        mask_task.cost = MethodType(normalized_cost, mask_task)
    if options.get('safe_reductions'):
        from .audited_losses import task_mask_loss
        mask_task.loss = MethodType(task_mask_loss, mask_task)
        if options.get('chunked_mask_loss'):
            # Queries per checkpointed chunk; same loss values, bounded backward memory (PU200).
            mask_task.mask_loss_chunk = int(options['chunked_mask_loss'])
        source_precision_cost = mask_task.cost

        def fp32_cost(self, outputs, targets):
            with torch.autocast(device_type=next(iter(outputs.values())).device.type, enabled=False):
                return source_precision_cost(outputs, targets)

        mask_task.cost = MethodType(fp32_cost, mask_task)
    if options.get('null_mask_weight'):
        if not options.get('safe_reductions') or not options.get('normalize_focal'):
            raise ValueError('Null mask supervision requires audited normalized losses.')
        mask_task.null_mask_weight = float(options['null_mask_weight'])
        if not 0 < mask_task.null_mask_weight <= 50:
            raise ValueError('Invalid null mask focal weight.')
        positive_cost = mask_task.cost

        def null_adjusted_cost(self, outputs, targets):
            costs = positive_cost(outputs, targets)
            with torch.autocast(device_type=next(iter(outputs.values())).device.type, enabled=False):
                logits = outputs[self.output_object_hit+'_logit'].detach().float()
                hits = targets[self.input_constituent+'_valid']
                negative_focal = (logits.sigmoid().square()*F.softplus(logits)*hits[:, None]).sum(-1)/hits.sum(-1).clamp_min(1)[:, None]
                real = targets[self.target_object+'_valid'].sum(-1)
                nulls = logits.shape[1]-real
                # Assigning a query to a real object removes its no-object mask
                # loss. Account for the respective matched/null means in LAP.
                scale = torch.where(nulls > 0, self.null_mask_weight*real/nulls.clamp_min(1), 0.)
                costs['null_mask_baseline'] = -(negative_focal*scale[:, None])[:, :, None].expand_as(next(iter(costs.values())))
            return costs

        mask_task.cost = MethodType(null_adjusted_cost, mask_task)
    if options.get('quality'):
        object_task = next(task for task in model.tasks if task.name == 'flow_valid')
        object_task.outputs = [*object_task.outputs, 'flow_quality_target']

        def quality_loss(self, outputs, targets):
            return {'bce': .1 * F.binary_cross_entropy_with_logits(outputs['flow_logit'].float(), outputs['flow_quality_target'])}

        object_task.loss = MethodType(quality_loss, object_task)
    if options.get('rank') or options.get('quality') or options.get('safe_reductions'):
        source_loss = model.loss

        def repaired_loss(self, outputs, targets):
            if options.get('safe_reductions'):
                valid = targets['particle_valid']
                prefix = torch.arange(valid.shape[1], device=valid.device)[None] < valid.sum(-1, keepdim=True)
                if valid.shape[1] != self.decoder.num_queries or not torch.equal(valid, prefix):
                    raise ValueError('The pinned matcher requires query-sized target arrays with valid targets first.')
            if options.get('quality'):
                for layer in outputs.values():
                    if 'flow_valid' in layer:
                        layer['flow_valid']['flow_quality_target'] = quality_targets(
                            layer['flow_sihit_assignment']['flow_sihit_logit'], targets)
            if not options.get('rank'):
                return source_loss(outputs, targets)
            targets = ranked_targets(targets)
            # No cost construction and no Hungarian call in this ablation.
            return {name: {task.name: task.loss(layer[task.name], targets)
                           for task in self.tasks if task.name in layer}
                    for name, layer in outputs.items()}, targets

        model.loss = MethodType(repaired_loss, model)
    return model


def set_repair_step(model, step):
    for task in model.tasks:
        if isinstance(task, TrackParameterTask):
            # Same auxiliary warmup in both arms; property costs ramp after 500 updates.
            task.match_weight = min(1., max(0., (step - 500) / 500))


def transfer_optimizer(optimizer, model, source_names, source_state):
    """Preserve Lion momentum by parameter name, zero-padding only added input columns."""
    groups = source_state['param_groups']
    if len(groups) != 1 or len(groups[0]['params']) != len(source_names):
        raise ValueError('Unexpected source optimizer layout.')
    old = dict(zip(source_names, groups[0]['params'], strict=True))
    copied = 0
    for name, parameter in model.named_parameters():
        if name not in old or old[name] not in source_state['state']:
            continue
        state = {}
        for key, value in source_state['state'][old[name]].items():
            if torch.is_tensor(value):
                if value.shape == parameter.shape or value.ndim == 0:
                    value = value.to(parameter.device).clone()
                elif name == 'input_nets.0.net.net.0.weight' and parameter.shape[1] == value.shape[1] + 6:
                    extended = torch.zeros_like(parameter)
                    extended[:, :value.shape[1]] = value.to(parameter.device)
                    value = extended
                else:
                    raise ValueError(f'Unexpected optimizer shape change: {name}')
            state[key] = value
        optimizer.state[parameter] = state
        copied += 1
    for key, value in groups[0].items():
        if key != 'params':
            optimizer.param_groups[0][key] = value
    return copied
