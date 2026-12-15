import pytest
import torch
from ml_tracking.experiments.colliderml.paper_model import build_model
from ml_tracking.experiments.colliderml.repair_model import configure_repair


@pytest.mark.parametrize('queries', [2, 4])
def test_null_mask_loss_has_gradients_and_matching_accounts_for_reassignment(queries):
    model = build_model(mode='hybrid', num_queries=queries, dim=32, encoder_layers=1, decoder_layers=1)
    configure_repair(model, {'normalize_focal': True, 'safe_reductions': True, 'null_mask_weight': 5.0})
    task = next(task for task in model.tasks if task.name == 'flow_sihit_assignment')
    logits = torch.tensor([[[1.0, -1.0, 2.0, -2.0], *([[3.0, 1.0, -2.0, -1.0]] * (queries - 1))]], requires_grad=True)
    targets = {
        'particle_valid': torch.tensor([[True] + [False] * (queries - 1)]),
        'sihit_valid': torch.ones(1, 4, dtype=torch.bool),
        'particle_sihit_valid': torch.tensor([[[1, 0, 1, 0], *([[0, 0, 0, 0]] * (queries - 1))]], dtype=torch.bool),
    }
    outputs = {'flow_sihit_logit': logits}
    values = task.loss(outputs, targets)
    values['null_mask_focal'].backward()
    assert logits.grad[0, 1].abs().sum() > 0
    assert logits.grad[0, 0].abs().sum() == 0
    costs = sum(task.cost(outputs, targets).values())
    first = sum(values.values())
    second = sum(task.loss({'flow_sihit_logit': logits[:, [1, 0, *range(2, queries)]]}, targets).values())
    torch.testing.assert_close(first - second, costs[0, 0, 0] - costs[0, 1, 0])


def test_architecture_is_set_before_training_and_initial_parameters_match():
    common = dict(num_queries=8, dim=32, encoder_layers=4, decoder_layers=2, backend='torch', window_size=4)
    states = []
    for mode, options in [
        ('vanilla', {}),
        ('hybrid', {}),
        ('hybrid', {'graph_window': {'graph_layers': 2, 'window_size': 4}}),
    ]:
        torch.manual_seed(42)
        model = build_model(mode=mode, **common)
        configure_repair(model, {'normalize_focal': True, 'safe_reductions': True, **options})
        states.append(model.state_dict())
    assert states[0].keys() == states[1].keys() == states[2].keys()
    for key in states[0]:
        assert torch.equal(states[0][key], states[1][key])
        assert torch.equal(states[0][key], states[2][key])
