"""Fixed angular phi window for the encoder, alone or in union with the k-hop module-map graph.

The paper's window is +-256 hit ranks in phi order, so its angular width shrinks as pileup
grows (513 keys at any occupancy). This module allows a key iff its periodic phi distance to
the query is at most `half_width` radians, so the field grows with occupancy like the graph.

The mask is a dense boolean N x N tensor built once per event and applied in every layer with
a single masked softmax (the `UnionAttention` dense SDPA path). Memory is N*N bytes: 25 MB at
N=5k, 400 MB at 20k, 6.4 GB at 80k (PU50-scale). Events above `max_dense_hits` are refused; a
block-sparse angular window is needed beyond that.
"""

import math

import torch

from .graph_attention import GRAPH, GraphEncoder, UnionAttention, khop_edges

DEFAULT_MAX_DENSE_HITS = 40000


def angle_window_mask(phi, half_width, max_dense_hits=DEFAULT_MAX_DENSE_HITS, chunk=4096):
    """Boolean [N, N]: periodic |phi_i - phi_j| <= half_width radians. Self is always allowed.

    `phi` is a 1-D tensor in radians (any order; the paper hits are in [-pi, pi]). Rows are built
    in chunks so the float temporaries stay at chunk*N*4 bytes.
    """
    if phi.ndim != 1 or phi.shape[0] < 1:
        raise ValueError("Require a one-dimensional, non-empty phi tensor.")
    if not 0 < half_width <= math.pi:
        raise ValueError("Angular half width must lie in (0, pi] radians.")
    n = int(phi.shape[0])
    if n > max_dense_hits:
        raise ValueError(
            f"Angular window refused: {n} hits exceed max_dense_hits={max_dense_hits}. The dense N x N boolean "
            f"mask would take {n * n / 2**20:.0f} MB per event; a block-sparse angular window is needed beyond this."
        )
    phi = phi.detach().float()
    mask = torch.empty((n, n), device=phi.device, dtype=torch.bool)
    for start in range(0, n, chunk):
        stop = min(start + chunk, n)
        distance = (phi[start:stop, None] - phi[None, :]).abs()
        distance = torch.minimum(distance, 2 * math.pi - distance)
        mask[start:stop] = distance <= half_width
    mask.fill_diagonal_(True)
    return mask


def graph_angle_mask(edges, phi, half_width, hops=1, max_dense_hits=DEFAULT_MAX_DENSE_HITS):
    """Union of the k-hop symmetrised graph (with self-loops) and the angular window, as one boolean mask."""
    mask = angle_window_mask(phi, half_width, max_dense_hits)
    reach = khop_edges(edges, mask.shape[0], hops)
    mask[reach[0], reach[1]] = True
    return mask


def field_statistics(mask):
    """Allowed keys per query of a boolean mask: mean, min, max, plus the fraction of the dense N x N."""
    counts = mask.sum(1)
    n = mask.shape[0]
    return {
        "mean_keys": float(counts.float().mean()),
        "min_keys": int(counts.min()),
        "max_keys": int(counts.max()),
        "dense_fraction": float(counts.sum()) / (n * n),
        "hits": n,
    }


class AngleEncoder(GraphEncoder):
    """Every layer attends over a fixed angular window, optionally in union with the k-hop graph.

    Built from the same pinned encoder configuration as `GraphEncoder` (identical parameters and
    state-dict keys), with every layer's attention swapped for `UnionAttention` before the first
    update. With `use_graph=False` no event graph is required.
    """

    def __init__(self, *args, half_width, use_graph=False, hops=1, max_dense_hits=DEFAULT_MAX_DENSE_HITS, **kwargs):
        super().__init__(*args, hops=hops, **kwargs)
        if not 0 < half_width <= math.pi:
            raise ValueError("Angular half width must lie in (0, pi] radians.")
        self.half_width = float(half_width)
        self.use_graph = bool(use_graph)
        self.max_dense_hits = int(max_dense_hits)
        self.last_field = None
        # Mark the union schedule as fixed so a later `graph_window` repair is refused.
        self.union_start = 0
        for layer in self.layers:
            layer.attn.fn = UnionAttention.from_upstream(layer.attn.fn)

    def event_mask(self, phi_sorted, edges_sorted=None):
        if self.use_graph:
            if edges_sorted is None:
                raise ValueError("Graph/angle union called without an event graph.")
            return graph_angle_mask(edges_sorted, phi_sorted, self.half_width, self.hops, self.max_dense_hits)
        return angle_window_mask(phi_sorted, self.half_width, self.max_dense_hits)

    def forward(self, x, x_sort_value=None, kv_mask=None, **kwargs):
        if x.shape[0] != 1 or (kv_mask is not None and not bool(kv_mask.all())):
            raise ValueError("Angular window encoder requires one complete, unpadded event.")
        if x_sort_value is None:
            raise ValueError("Angular window requires the phi sort value.")
        permutation = x_sort_value[0].argsort()
        x = x[:, permutation]
        phi = x_sort_value[0][permutation]
        edges = None
        if self.use_graph:
            edges = GRAPH.get()
            if edges is None:
                raise ValueError("Graph/angle union called without an event graph.")
            edges = permutation.argsort()[edges]
        mask = self.event_mask(phi, edges)
        self.last_field = float(mask.sum()) / mask.shape[0]
        for layer in self.layers:
            x = layer(x, edge_index=None, initial_values=None, kv_mask=None, attn_mask=mask)
        return x[:, permutation.argsort()]
