import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parents[1]))
from adapter.benchmark_gnn import AcornScores


def test_acorn_uses_graph_features_and_preserves_extra_coordinates():
    class GNN(torch.nn.Module):
        def forward(self, graph):
            a, b = graph['edge_index']
            return graph['hit_r'][a] + graph['hit_z'][b] + graph['hit_phi'][a]

    graph = {'hit_r': torch.tensor([1., 2.]), 'hit_z': torch.tensor([3., 4.]),
             'hit_phi': torch.tensor([.1, .2]), 'hit_x': torch.tensor([7., 8.]),
             'edge_index': torch.tensor([[0], [1]])}
    original = graph['hit_x'].clone()
    result = AcornScores(GNN())(graph)
    torch.testing.assert_close(result, torch.tensor([5.1]).sigmoid())
    assert torch.equal(original, graph['hit_x'])
