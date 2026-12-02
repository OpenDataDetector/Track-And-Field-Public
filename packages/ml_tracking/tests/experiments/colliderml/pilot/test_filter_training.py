import pytest
import torch
from ml_tracking.experiments.colliderml.pilot.train.filter import train_step


class TinyFilter(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.logit = torch.nn.Parameter(torch.tensor(0.0))

    def forward(self, inputs):
        return self.logit.expand_as(inputs['x'])

    def loss(self, outputs, targets):
        loss = torch.nn.functional.binary_cross_entropy_with_logits(outputs, targets['y'])
        return {'final': {'filter': {'bce': loss}}}, targets


def test_filter_step_learns_and_nonfinite_does_not_update():
    model = TinyFilter()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    batch = ({'x': torch.ones(3)}, {'y': torch.ones(3)})
    loss, norm = train_step(model, batch, optimizer, 'cpu')
    assert loss == pytest.approx(0.693147, abs=1e-5)
    assert norm == pytest.approx(0.5)
    assert model.logit.item() > 0
    before = model.logit.detach().clone()
    with pytest.raises(RuntimeError, match='Nonfinite'):
        train_step(model, ({'x': torch.ones(3)}, {'y': torch.full((3,), float('nan'))}), optimizer, 'cpu')
    torch.testing.assert_close(model.logit, before)
