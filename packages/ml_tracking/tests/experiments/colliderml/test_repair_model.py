import pytest
import torch
from lion_pytorch import Lion
from ml_tracking.experiments.colliderml.paper_model import build_model
from ml_tracking.experiments.colliderml.repair_model import (
    VARIANTS,
    TrackParameterTask,
    attach_sidecar,
    configure_repair,
    quality_targets,
    ranked_targets,
    set_repair_step,
    transfer_optimizer,
)


def small_model():
    torch.manual_seed(17)
    return build_model(
        num_queries=3,
        dim=32,
        encoder_layers=1,
        decoder_layers=1,
        backend='torch',
        window_size=8,
        checkpoint_encoder=False,
        checkpoint_decoder=False,
        checkpoint_losses=False,
    )


def fixture():
    inputs = {'sihit_' + field: torch.randn(1, 8) for field in ('x', 'y', 'z', 'r', 'eta', 'phi', 'u', 'v', 's')}
    inputs['sihit_valid'] = torch.ones(1, 8, dtype=torch.bool)
    inputs['sihit_original_hit_id'] = torch.arange(8).unsqueeze(0)
    targets = {
        'event_id': torch.tensor([5]),
        'sihit_valid': inputs['sihit_valid'],
        'particle_valid': torch.tensor([[True, True, False]]),
        'particle_id': torch.tensor([[12, 15, -1]]),
        'particle_pt': torch.tensor([[2.0, 9.0, 0.0]]),
        'particle_parameters': torch.zeros(1, 3, 4),
        'particle_sihit_valid': torch.tensor(
            [[[1, 1, 1, 0, 0, 0, 0, 0], [0, 0, 0, 1, 1, 1, 0, 0], [0] * 8]], dtype=torch.bool
        ),
    }
    return inputs, targets


def test_rank_moves_all_fields_and_leaves_inputs_unchanged():
    _, target = fixture()
    result = ranked_targets(target)
    assert result['particle_id'].tolist() == [[15, 12, -1]]
    assert torch.equal(result['particle_sihit_valid'][:, 0], target['particle_sihit_valid'][:, 1])
    assert target['particle_id'].tolist() == [[12, 15, -1]]


@pytest.mark.parametrize('variant', ['control', 'normalized', 'auxiliary', 'property_matching', 'quality', 'rank'])
def test_forward_backward_and_rank_bypasses_matching(variant):
    model = configure_repair(small_model(), VARIANTS[variant])
    inputs, targets = fixture()
    if variant == 'rank':

        def fail(*args):
            raise AssertionError('Fixed ranks must not construct costs or call Hungarian.')

        model.matcher.forward = fail
        for task in model.tasks:
            task.cost = fail
    set_repair_step(model, 1000)
    outputs = model(inputs)
    losses, _ = model.loss(outputs, targets)
    loss = sum(value for layer in losses.values() for task in layer.values() for value in task.values())
    assert torch.isfinite(loss)
    loss.backward()
    if 'auxiliary' in VARIANTS[variant]:
        task = next(task for task in model.tasks if isinstance(task, TrackParameterTask))
        assert task.net[0].weight.grad.abs().sum() > 0


def test_geometry_preserves_initial_function_and_optimizer_momentum():
    model = small_model()
    inputs, _ = fixture()
    before = model.input_nets[0](inputs).detach()
    optimizer = Lion(model.parameters())
    for parameter in model.parameters():
        parameter.grad = torch.ones_like(parameter)
    optimizer.step()
    before = model.input_nets[0](inputs).detach()
    names = [name for name, _ in model.named_parameters()]
    state = optimizer.state_dict()
    configure_repair(model, {'geometry': True})
    inputs['sihit_strip_geometry'] = torch.randn(1, 8, 6)
    assert torch.allclose(model.input_nets[0](inputs), before, atol=1e-6)
    new_optimizer = Lion(model.parameters())
    assert transfer_optimizer(new_optimizer, model, names, state) == len(names)
    first = model.input_nets[0].net.net[0].weight
    moment = new_optimizer.state[first]['exp_avg']
    assert moment[:, :9].abs().sum() > 0
    assert moment[:, 9:].count_nonzero() == 0


def test_sidecar_join_and_no_truth_input():
    inputs, targets = fixture()
    sidecar = {
        'event_id': 5,
        'particle_id': torch.tensor([12, 15]),
        'pt': torch.tensor([2.0, 9.0]),
        'parameters': torch.tensor([[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0]]),
        'hit_id': torch.arange(7, -1, -1),
        'geometry': torch.arange(48).reshape(8, 6).float(),
    }
    result_inputs, result_targets = attach_sidecar((inputs, targets), sidecar, {'auxiliary': True, 'geometry': True})
    assert set(result_inputs) - set(inputs) == {'sihit_strip_geometry'}
    assert torch.equal(result_inputs['sihit_strip_geometry'][0, 0], sidecar['geometry'][7])
    assert torch.equal(result_targets['particle_parameters'][0, :2], sidecar['parameters'])
    sidecar['particle_id'] = torch.tensor([11, 15])
    with pytest.raises(ValueError, match='particle-ID'):
        attach_sidecar((inputs, targets), sidecar, {'auxiliary': True})


def test_quality_is_detached_and_null_slots_do_not_supply_quality():
    _, targets = fixture()
    logits = torch.where(targets['particle_sihit_valid'], 3.0, -3.0).requires_grad_()
    quality = quality_targets(logits, targets)
    assert quality.tolist() == [[1.0, 1.0, 0.0]]
    assert not quality.requires_grad


def test_normalization_changes_only_focal_cost():
    model = small_model()
    inputs, targets = fixture()
    outputs = model(inputs)['final']['flow_sihit_assignment']
    task = next(task for task in model.tasks if task.name == 'flow_sihit_assignment')
    before = task.cost(outputs, targets)
    configure_repair(model, {'normalize_focal': True})
    after = task.cost(outputs, targets)
    assert any('focal' in key for key in before)
    for key in before:
        assert torch.allclose(after[key], before[key] / (8 if 'focal' in key else 1))


@pytest.mark.parametrize('variant', ['auxiliary', 'geometry', 'quality'])
def test_repair_checkpoint_strict_inference_roundtrip(variant):
    model = configure_repair(small_model(), VARIANTS[variant]).eval()
    restored = configure_repair(small_model(), VARIANTS[variant]).eval()
    restored.load_state_dict(model.state_dict(), strict=True)
    inputs, _ = fixture()
    if variant == 'geometry':
        inputs['sihit_strip_geometry'] = torch.randn(1, 8, 6)
    with torch.no_grad():
        expected = model.predict(model(inputs))['final']
        actual = restored.predict(restored(inputs))['final']
    for task in expected:
        for key in expected[task]:
            assert torch.equal(actual[task][key], expected[task][key])
