"""pT-weighted mask losses of the released trainings (plan key `switches.target_weights`).

    "switches": {"target_weights": {"kind": "pt", "scale": 2.0, "cap": 5.0}}

Each real target of an event gets the weight w = min(cap, max(1, pT / scale)), normalised to mean 1 over the real
targets of the event (`target_weights`; the trainer puts them in targets['particle_loss_weight'] from the pT sidecars,
pilot.data.pt_sidecars). The matched Dice and focal mask losses of every decoder layer then become weighted means over
the matched targets, sum_t w_t l_t / sum_t w_t, computed in the chunks and FP32 reductions of
audited_losses.chunked_mask_losses (`weighted_mask_losses`). Matching costs and the null-mask term are unchanged.
Validation passes weight 1 for every real target, so validation losses are unweighted means.
"""

from types import MethodType

import torch
from torch.utils.checkpoint import checkpoint

from .audited_losses import _query_terms, mask_losses

TARGET_WEIGHT_KEYS = frozenset({'kind', 'scale', 'cap'})


def check_switches(switches):
    """Raise unless `switches` is the one switch the trainer applies: target_weights of kind pt."""
    if set(switches) != {'target_weights'}:
        raise ValueError(f'Only the switch target_weights is supported, got {sorted(switches)}.')
    spec = switches['target_weights']
    if not isinstance(spec, dict) or spec.get('kind') != 'pt' or set(spec) - TARGET_WEIGHT_KEYS:
        raise ValueError(f'switches.target_weights must be {{"kind": "pt", "scale": s, "cap": c}}, got {spec!r}.')


def target_weights(spec, pt, valid_count, queries):
    """[1, queries] weights of the valid-first target slots: min(cap, max(1, pT / scale)), mean 1 over the real
    targets (FP64 arithmetic, stored as FP32; padding slots 0)."""
    pt = torch.as_tensor(pt, dtype=torch.float64)
    if len(pt) != valid_count:
        raise ValueError('Sidecar and cached targets disagree on the number of real targets.')
    weights = (pt / float(spec.get('scale', 2.0))).clamp(min=1.0, max=float(spec.get('cap', 5.0)))
    if valid_count:
        weights = weights / weights.mean()
    result = torch.zeros((1, queries), dtype=torch.float32)
    result[0, :valid_count] = weights.float()
    return result


def weighted_mask_losses(logits, truth, object_valid, hit_valid, row_weights, null_weight=1.0, chunk=64):
    """audited_losses.chunked_mask_losses (same chunks, checkpointing and FP32 reductions) with per-target weights
    row_weights [events, queries]: Dice and focal are sum_t w_t l_t / sum_t w_t over the selected targets."""
    if logits.shape != truth.shape or object_valid.shape != logits.shape[:2] or hit_valid.shape != logits.shape[::2]:
        raise ValueError('Mask, target, object padding and hit padding axes disagree.')
    with torch.autocast(device_type=logits.device.type, enabled=False):
        focal_terms, dice_terms, weight_terms = [], [], []
        for event in range(logits.shape[0]):
            hits = hit_valid[event]
            selected = object_valid[event] & hits.any()
            if not selected.any():
                continue
            queries = selected.nonzero().squeeze(-1)
            for start in range(0, len(queries), chunk):
                index = queries[start : start + chunk]
                hit_mask = hits[None].expand(len(index), -1)
                focal, dice = checkpoint(
                    _query_terms, logits[event, index], truth[event, index], hit_mask, null_weight, use_reentrant=False
                )
                focal_terms.append(focal)
                dice_terms.append(dice)
                weight_terms.append(row_weights[event, index].float().to(focal.device))
        if not focal_terms:
            zero = logits.float().sum() * 0
            return {'mask_dice': zero, 'mask_focal': zero}
        weights = torch.cat(weight_terms)
        norm = weights.sum().clamp_min(1e-12)
        return {
            'mask_dice': (torch.cat(dice_terms) * weights).sum() / norm,
            'mask_focal': (torch.cat(focal_terms) * weights).sum() / norm,
        }


def _weighted_task_loss(self, outputs, targets):
    """audited_losses.task_mask_loss with the per-target weights (null-mask term unchanged)."""
    values = weighted_mask_losses(
        outputs[self.output_object_hit + '_logit'],
        targets[self.target_object_hit + '_' + self.target_field],
        targets[self.target_object + '_valid'],
        targets[self.input_constituent + '_valid'],
        targets['particle_loss_weight'],
        self.null_weight,
        getattr(self, 'mask_loss_chunk', None) or 64,
    )
    if set(self.losses) - set(values):
        raise ValueError('Audited mask reductions support only Dice and focal.')
    result = {key: weight * values[key] for key, weight in self.losses.items()}
    if getattr(self, 'null_mask_weight', 0):
        logits = outputs[self.output_object_hit + '_logit']
        null = mask_losses(
            logits,
            torch.zeros_like(logits),
            ~targets[self.target_object + '_valid'],
            targets[self.input_constituent + '_valid'],
            chunk=getattr(self, 'mask_loss_chunk', None),
        )
        result['null_mask_focal'] = self.null_mask_weight * null['mask_focal']
    return result


def apply(model, switches):
    """Install the weighted mask loss on the mask task of a model built with repair.safe_reductions."""
    check_switches(switches)
    if not getattr(model, 'repair_options', {}).get('safe_reductions'):
        raise ValueError('Weighted mask losses extend the audited (safe_reductions) losses.')
    task = next(task for task in model.tasks if task.name == 'flow_sihit_assignment')
    task.loss = MethodType(_weighted_task_loss, task)
    return {'target_weights': dict(switches['target_weights'])}
