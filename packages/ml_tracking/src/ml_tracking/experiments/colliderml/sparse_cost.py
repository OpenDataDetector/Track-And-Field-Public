"""Sparse binary truth evaluation of the pinned focal matching cost.

This changes cost evaluation only. The upstream assignment algorithm, scalar
losses, intermediate supervision, and full query/target axes are preserved.
"""

import torch
from hepattn.models.loss import cost_fns, mask_dice_cost
from torch.nn import functional as F


@torch.no_grad()
def sparse_mask_costs(logits, targets, valid, chunk_queries=128, dice_cost_fn=mask_dice_cost):
    if targets.dtype != torch.bool or logits.shape[0] != 1 or targets.shape[0] != 1:
        raise ValueError("Sparse cost requires one event and binary truth masks.")
    if logits.shape[-1] != targets.shape[-1] or valid.shape != logits.shape[::2]:
        raise ValueError("Inconsistent hit axes in sparse matching cost.")
    if chunk_queries < 1:
        raise ValueError("Query chunk size must be positive.")
    rows, columns = torch.where(targets[0])
    counts = torch.bincount(rows, minlength=targets.shape[1])
    indptr = torch.cat([counts.new_zeros(1), counts.cumsum(0)])
    sparse = torch.sparse_csr_tensor(
        indptr,
        columns,
        torch.ones_like(columns, dtype=torch.float32),
        size=targets.shape[1:],
        device=logits.device,
    )
    # Retain upstream Dice exactly: its bf16 GEMM reduction differs from a
    # sparse sum even when operands and final rounding appear identical.
    # The expensive float32 focal pair products are the sparse optimization.
    dice = dice_cost_fn(logits.float(), targets.float(), input_pad_mask=valid)
    focal = torch.empty_like(dice)
    with torch.autocast(device_type=logits.device.type, enabled=False):
        for start in range(0, logits.shape[1], chunk_queries):
            stop = min(start + chunk_queries, logits.shape[1])
            values = logits[0, start:stop].float()
            probs = values.sigmoid()
            positive = (1 - probs).square() * F.binary_cross_entropy_with_logits(
                values, torch.ones_like(values), reduction="none"
            )
            negative = probs.square() * F.binary_cross_entropy_with_logits(
                values, torch.zeros_like(values), reduction="none"
            )
            positive *= valid[0]
            negative *= valid[0]
            # Sum over all negative hits plus the positive-truth correction.
            # The paper cost is a SUM over hits (the scalar loss is normalized).
            correction = torch.sparse.mm(sparse, (positive - negative).T).T
            focal[0, start:stop] = negative.sum(-1, keepdim=True) + correction
    return {"dice": dice, "focal": focal}


class SparseBinaryCostMixin:
    def cost(self, outputs, targets):
        if set(self.costs) - {"mask_dice", "mask_focal"}:
            return super().cost(outputs, targets)
        costs = sparse_mask_costs(
            outputs[self.output_object_hit + "_logit"].detach(),
            targets[self.target_object_hit + "_" + self.target_field],
            targets[self.input_constituent + "_valid"],
            dice_cost_fn=cost_fns["mask_dice"],
        )
        return {name: weight * costs[name.removeprefix("mask_")] for name, weight in self.costs.items()}
