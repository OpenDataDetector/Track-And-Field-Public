import pytest
import torch
from hepattn.models.loss import mask_dice_loss, mask_focal_loss
from ml_tracking.experiments.colliderml.audited_losses import mask_losses, safe_filter_bce
from ml_tracking.experiments.colliderml.paper_model import build_model
from ml_tracking.experiments.colliderml.repair_model import configure_repair


@pytest.mark.parametrize('length', [12, 17])
def test_cpu_wrapped_window_uses_current_length(length):
    model = build_model(dim=32, num_queries=4, encoder_layers=1, decoder_layers=1, backend='torch', window_size=4)
    encoder = model.encoder
    for n in (length, length + 3):
        encoder(torch.randn(1, n, 32))
        q, k = torch.arange(n)[:, None], torch.arange(n)[None]
        distance = (q - k).abs()
        expected = torch.minimum(distance, n - distance) <= 2
        assert torch.equal(encoder.mask_mod(None, None, q, k), expected)
        assert expected.sum() == 5 * n


def test_safe_reductions_match_source_single_event_values_and_gradients():
    torch.manual_seed(45)
    a = torch.randn(1, 4, 12, requires_grad=True)
    b = a.detach().clone().requires_grad_()
    truth = torch.randint(0, 2, a.shape).float()
    valid = torch.tensor([[True, True, False, False]])
    hits = torch.tensor([[True] * 9 + [False] * 3])
    truth *= hits[:, None]
    source = mask_dice_loss(a, truth, object_valid_mask=valid, input_pad_mask=hits)
    source += mask_focal_loss(a, truth, object_valid_mask=valid, input_pad_mask=hits)
    repaired = sum(mask_losses(b, truth, valid, hits).values())
    torch.testing.assert_close(source, repaired)
    source.backward()
    repaired.backward()
    torch.testing.assert_close(a.grad, b.grad)


def test_batched_masks_equal_individual_objects_and_ignore_padding():
    torch.manual_seed(49)
    logits = torch.randn(2, 3, 8)
    truth = torch.randint(0, 2, logits.shape).float()
    objects = torch.tensor([[True, True, False], [True, False, False]])
    hits = torch.tensor([[True] * 8, [True] * 3 + [False] * 5])
    result = mask_losses(logits, truth, objects, hits)
    single = [mask_losses(logits[i : i + 1], truth[i : i + 1], objects[i : i + 1], hits[i : i + 1]) for i in range(2)]
    for key in result:
        torch.testing.assert_close(result[key], (2 * single[0][key] + single[1][key]) / 3)
    logits[1, :, 3:] = 1000
    truth[1, :, 3:] = 1000
    changed = mask_losses(logits, truth, objects, hits)
    for key in result:
        torch.testing.assert_close(result[key], changed[key])


def test_empty_masks_have_finite_zero_loss_and_gradient():
    logits = torch.randn(1, 4, 8, requires_grad=True)
    values = mask_losses(
        logits, torch.zeros_like(logits), torch.zeros(1, 4, dtype=torch.bool), torch.ones(1, 8, dtype=torch.bool)
    )
    sum(values.values()).backward()
    assert all(value == 0 for value in values.values())
    assert logits.grad.count_nonzero() == 0


def test_empty_signal_filter_still_learns_background():
    logits = torch.zeros(1, 8, requires_grad=True)
    loss = safe_filter_bce(logits, torch.zeros_like(logits), torch.ones_like(logits, dtype=torch.bool))
    loss.backward()
    assert loss.item() == pytest.approx(0.69314718)
    assert (logits.grad > 0).all()


def test_fp32_cost_is_not_silently_downcast_by_autocast():
    model = build_model(dim=32, num_queries=4, encoder_layers=1, decoder_layers=1, backend='torch', window_size=4)
    configure_repair(model, {'normalize_focal': True, 'safe_reductions': True})
    task = next(task for task in model.tasks if task.name == 'flow_sihit_assignment')
    logits = torch.full((1, 4, 1003), 30.0)
    targets = {
        'particle_sihit_valid': torch.ones_like(logits, dtype=torch.bool),
        'sihit_valid': torch.ones(1, 1003, dtype=torch.bool),
    }
    with torch.autocast('cpu', dtype=torch.bfloat16):
        values = task.cost({'flow_sihit_logit': logits}, targets)
    assert values['mask_dice'].count_nonzero() == 0


def test_audited_matching_rejects_nonprefix_truth():
    model = build_model(dim=32, num_queries=4, encoder_layers=1, decoder_layers=1, backend='torch', window_size=4)
    configure_repair(model, {'normalize_focal': True, 'safe_reductions': True})
    with pytest.raises(ValueError, match='valid targets first'):
        model.loss({}, {'particle_valid': torch.tensor([[True, False, True, False]])})
