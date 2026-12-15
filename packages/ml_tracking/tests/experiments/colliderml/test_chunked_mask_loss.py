"""The chunked mask loss matches the dense audited loss in value and gradient."""

import pytest
import torch
from ml_tracking.experiments.colliderml.audited_losses import mask_losses


def inputs(seed, events=2, queries=11, hits=37):
    generator = torch.Generator().manual_seed(seed)
    logits = torch.randn(events, queries, hits, generator=generator)
    truth = torch.rand(events, queries, hits, generator=generator) < 0.2
    object_valid = torch.rand(events, queries, generator=generator) < 0.6
    hit_valid = torch.rand(events, hits, generator=generator) < 0.8
    hit_valid[-1] = False  # an event without valid hits contributes nothing
    return logits, truth, object_valid, hit_valid


@pytest.mark.parametrize('chunk', [1, 3, 64])
@pytest.mark.parametrize('null_weight', [1.0, 5.0])
def test_chunked_matches_dense(chunk, null_weight):
    logits, truth, object_valid, hit_valid = inputs(0)
    dense_logits = logits.clone().requires_grad_()
    chunked_logits = logits.clone().requires_grad_()
    dense = mask_losses(dense_logits, truth, object_valid, hit_valid, null_weight)
    chunked = mask_losses(chunked_logits, truth, object_valid, hit_valid, null_weight, chunk=chunk)
    for key in ('mask_dice', 'mask_focal'):
        torch.testing.assert_close(chunked[key], dense[key])
    (dense['mask_dice'] + dense['mask_focal']).backward()
    (chunked['mask_dice'] + chunked['mask_focal']).backward()
    torch.testing.assert_close(chunked_logits.grad, dense_logits.grad)


def test_chunked_empty_selection_is_zero_with_gradient():
    logits, truth, object_valid, hit_valid = inputs(1)
    logits.requires_grad_()
    result = mask_losses(logits, truth, torch.zeros_like(object_valid), hit_valid, chunk=4)
    assert result['mask_focal'].item() == 0 and result['mask_dice'].item() == 0
    result['mask_focal'].backward()
    assert torch.count_nonzero(logits.grad) == 0
