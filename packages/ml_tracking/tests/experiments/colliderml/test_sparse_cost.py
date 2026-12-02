"""Validate sparse cost algebra against the untouched upstream implementation."""
import pytest
import torch
from hepattn.models.loss import mask_dice_cost, mask_focal_cost
from ml_tracking.experiments.colliderml.sparse_cost import sparse_mask_costs


@pytest.mark.parametrize("case", ["random", "empty", "extreme", "padded"])
@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_binary_cost_matches_source(case, device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("Requires a budgeted GPU allocation")
    generator = torch.Generator().manual_seed(873)
    logits = torch.randn(1, 7, 43, generator=generator).to(device)
    truth = (torch.rand(1, 9, 43, generator=generator) > .9).to(device)
    truth[:, -2:] = False
    valid = torch.ones(1, 43, dtype=torch.bool, device=device)
    if case == "empty":
        truth.zero_()
    elif case == "extreme":
        logits *= 60
    elif case == "padded":
        valid[:, 30:] = False
        # Include targets on padded hits: upstream Dice counts these only in
        # its denominator. Preserve even that nonstandard corner case.
    actual = sparse_mask_costs(logits, truth, valid, chunk_queries=3)
    expected = {"dice": mask_dice_cost(logits, truth.float(), input_pad_mask=valid),
                "focal": mask_focal_cost(logits, truth.float(), input_pad_mask=valid)}
    for name in actual:
        torch.testing.assert_close(actual[name], expected[name], rtol=2e-5, atol=2e-5)


def test_bf16_dice_rounding():
    if not torch.cuda.is_available():
        pytest.skip("Requires a budgeted GPU allocation")
    torch.manual_seed(765)
    logits = torch.randn(1, 16, 1001, device="cuda", dtype=torch.bfloat16)
    truth = torch.rand(1, 18, 1001, device="cuda") > .98
    valid = torch.ones(1, 1001, device="cuda", dtype=torch.bool)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        actual = sparse_mask_costs(logits, truth, valid)
        expected = {"dice": mask_dice_cost(logits.float(), truth.float(), input_pad_mask=valid),
                    "focal": mask_focal_cost(logits.float(), truth.float(), input_pad_mask=valid)}
    for name in actual:
        torch.testing.assert_close(actual[name], expected[name], rtol=2e-5, atol=2e-5)
