"""Opt-in FP32 mask reductions with aligned padding and defined empty-event losses."""
import torch
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint


def _query_terms(logits, truth, hit_mask, null_weight):
    """Per-query focal and Dice for one chunk [queries, hits]; hit_mask is the chunk's hit padding."""
    output = logits.float().masked_fill(~hit_mask, 0)
    target = truth.float().masked_fill(~hit_mask, 0)
    probabilities = output.sigmoid()
    sample_weight = target + null_weight*(1-target)
    ce = F.binary_cross_entropy_with_logits(output, target, weight=sample_weight, reduction='none')
    pt = probabilities*target + (1-probabilities)*(1-target)
    focal = (ce*(1-pt).square()*hit_mask).sum(-1)/hit_mask.sum(-1).clamp_min(1)
    prediction, target = probabilities*hit_mask, target*hit_mask
    dice = 1-(2*(prediction*target).sum(-1)+1)/(prediction.sum(-1)+target.sum(-1)+1)
    return focal, dice


def chunked_mask_losses(logits, truth, object_valid, hit_valid, null_weight=1., chunk=64):
    """Same values as mask_losses, computed over query chunks under activation checkpointing.

    mask_losses keeps several fp32 [queries, hits] temporaries per decoder layer for backward; at PU200
    (1408 queries x 226k hits) that exceeds 80 GB. Here backward recomputes each chunk's temporaries.
    """
    if logits.shape != truth.shape or object_valid.shape != logits.shape[:2] or hit_valid.shape != logits.shape[::2]:
        raise ValueError('Mask, target, object padding and hit padding axes disagree.')
    with torch.autocast(device_type=logits.device.type, enabled=False):
        focal_terms, dice_terms = [], []
        for event in range(logits.shape[0]):
            hits = hit_valid[event]
            selected = object_valid[event] & hits.any()
            if not selected.any():
                continue
            queries = selected.nonzero().squeeze(-1)
            for start in range(0, len(queries), chunk):
                index = queries[start:start+chunk]
                hit_mask = hits[None].expand(len(index), -1)
                focal, dice = checkpoint(_query_terms, logits[event, index], truth[event, index], hit_mask, null_weight,
                                         use_reentrant=False)
                focal_terms.append(focal)
                dice_terms.append(dice)
        if not focal_terms:
            zero = logits.float().sum()*0
            return {'mask_dice': zero, 'mask_focal': zero}
        return {'mask_dice': torch.cat(dice_terms).mean(), 'mask_focal': torch.cat(focal_terms).mean()}


def mask_losses(logits, truth, object_valid, hit_valid, null_weight=1., chunk=None):
    if chunk:
        return chunked_mask_losses(logits, truth, object_valid, hit_valid, null_weight, chunk)
    if logits.shape != truth.shape or object_valid.shape != logits.shape[:2] or hit_valid.shape != logits.shape[::2]:
        raise ValueError('Mask, target, object padding and hit padding axes disagree.')
    with torch.autocast(device_type=logits.device.type, enabled=False):
        output = logits.float()[object_valid]
        target = truth.float()[object_valid]
        # Preserve the event axis until the same selection is applied to its hit mask.
        hit_mask = hit_valid[:, None, :].expand_as(logits)[object_valid]
        active = hit_mask.any(-1)
        output, target, hit_mask = output[active], target[active], hit_mask[active]
        if not output.numel():
            zero = logits.float().sum()*0
            return {'mask_dice': zero, 'mask_focal': zero}
        output = output.masked_fill(~hit_mask, 0)
        target = target.masked_fill(~hit_mask, 0)
        probabilities = output.sigmoid()
        sample_weight = target + null_weight*(1-target)
        ce = F.binary_cross_entropy_with_logits(output, target, weight=sample_weight, reduction='none')
        pt = probabilities*target + (1-probabilities)*(1-target)
        focal = (ce*(1-pt).square()*hit_mask).sum(-1)/hit_mask.sum(-1)
        prediction, target = probabilities*hit_mask, target*hit_mask
        dice = 1-(2*(prediction*target).sum(-1)+1)/(prediction.sum(-1)+target.sum(-1)+1)
        return {'mask_dice': dice.mean(), 'mask_focal': focal.mean()}


def safe_filter_bce(logits, truth, hit_valid):
    with torch.autocast(device_type=logits.device.type, enabled=False):
        output, target = logits.float()[hit_valid], truth.float()[hit_valid]
        if not output.numel():
            return logits.float().sum()*0
        positives = target.sum()
        weight = target.numel()/positives.clamp_min(1)
        weight = torch.where(positives > 0, weight, weight.new_ones(()))
        return F.binary_cross_entropy_with_logits(output, target, pos_weight=weight)


def task_mask_loss(self, outputs, targets):
    values = mask_losses(outputs[self.output_object_hit+'_logit'], targets[self.target_object_hit+'_'+self.target_field],
                         targets[self.target_object+'_valid'], targets[self.input_constituent+'_valid'], self.null_weight,
                         getattr(self, 'mask_loss_chunk', None))
    if set(self.losses)-set(values):
        raise ValueError('Audited mask reductions support only Dice and focal.')
    result = {key: weight*values[key] for key, weight in self.losses.items()}
    if getattr(self, 'null_mask_weight', 0):
        logits = outputs[self.output_object_hit+'_logit']
        null = mask_losses(logits, torch.zeros_like(logits), ~targets[self.target_object+'_valid'],
                           targets[self.input_constituent+'_valid'], chunk=getattr(self, 'mask_loss_chunk', None))['mask_focal']
        result['null_mask_focal'] = self.null_mask_weight*null
    return result
