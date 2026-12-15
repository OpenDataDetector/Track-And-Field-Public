"""Exact dot-product attention on candidate edges, using upstream projections."""

import math
from contextvars import ContextVar

import torch
import torch.nn.functional as F
from hepattn.models.attention import Attention
from hepattn.models.decoder import MaskFormerDecoderLayer
from hepattn.models.encoder import Encoder
from hepattn.models.maskformer import MaskFormer
from hepattn.models.task import ObjectHitMaskTask, ObjectValidTask
from torch import nn
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.utils.checkpoint import checkpoint

from .sparse_cost import SparseBinaryCostMixin

GRAPH = ContextVar("colliderml_attention_graph", default=None)
HIT_COORDINATES = ContextVar("colliderml_hit_coordinates", default=None)


def contiguous_mask_sdpa(q, k, v, attn_mask=None, **kwargs):
    """Preserve the mask values while allowing CUDA's fused SDPA kernels.

    The paper decoder transposes its learned mask for reverse cross-attention.
    A non-unit final mask stride disables every CUDA fused backend and forces
    a Q*H*N score allocation. Materialising the boolean layout avoids that
    fallback without changing any permitted attention connection.
    """
    if attn_mask is not None and attn_mask.stride(-1) != 1:
        attn_mask = attn_mask.contiguous()
    return F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, **kwargs)


def edge_uniform(edges):
    """Deterministic uniform [0, 1) per unordered hit pair (splitmix64-style mixing, int64 wraparound)."""
    a, b = torch.minimum(edges[0], edges[1]).long(), torch.maximum(edges[0], edges[1]).long()
    x = a * -7046029254386353131 + b  # 0x9E3779B97F4A7C15 as signed int64
    x = (x ^ (x >> 30)) * -4658895280553007687  # 0xBF58476D1CE4E5B9
    x = (x ^ (x >> 27)) * -7723592293110705685  # 0x94D049BB133111EB
    x = x ^ (x >> 31)
    return (x & 0xFFFFFF).double() / 2**24


def keep_edges(edges, fraction):
    """Keep module-map edges whose pair uniform is below `fraction`: both directions together, nested across
    fractions (edges kept at 0.1 are kept at 0.2), identical in training and inference (graph-efficiency study)."""
    if fraction >= 1:
        return edges
    return edges[:, edge_uniform(edges) < fraction]


def target_edge_truth(edges, indptr, indices, num_hits):
    """True where both hits of a module-map edge belong to the same selected (target) particle."""
    owner = torch.full((num_hits,), -1, dtype=torch.long, device=edges.device)
    counts = (indptr[1:] - indptr[:-1]).to(edges.device)
    owner[indices.to(edges.device)] = torch.repeat_interleave(torch.arange(len(counts), device=edges.device), counts)
    a, b = owner[edges[0]], owner[edges[1]]
    return (a >= 0) & (a == b)


COST_STANDIN = 1e6  # finite stand-in for non-finite matching costs; the update of such a step is skipped


def finite_costs(costs, object_valid, report):
    """Matching costs {layer: [1, queries, targets]} with non-finite entries among the valid targets replaced by
    finite stand-ins; the affected layer names are appended to report['nonfinite_cost_layers']."""
    count = int(object_valid[0].sum())
    result = {}
    for name, cost in costs.items():
        if not bool(torch.isfinite(cost[..., :count]).all()):
            report['nonfinite_cost_layers'].append(name)
            cost = torch.nan_to_num(cost.float(), nan=COST_STANDIN, posinf=COST_STANDIN, neginf=-COST_STANDIN)
        result[name] = cost
    return result


def oracle_edges(edges, truth, target_efficiency, other_fraction):
    """Keep target-true edges with probability target_efficiency and all other edges with other_fraction
    (deterministic and nested, as keep_edges): an oracle for purer graph construction or edge classification."""
    u = edge_uniform(edges)
    return edges[:, torch.where(truth, u < target_efficiency, u < other_fraction)]


def attention_edges(edges, num_nodes):
    nodes = torch.arange(num_nodes, device=edges.device)
    both = torch.cat([edges.long(), edges.flip(0).long(), torch.stack([nodes, nodes])], dim=1)
    keys = torch.unique(both[0] * num_nodes + both[1], sorted=True)
    return torch.stack([keys // num_nodes, keys % num_nodes])


def khop_edges(edges, num_nodes, hops=1):
    """Edges reachable within `hops` steps of the symmetrised graph with self-loops.

    hops=1 returns attention_edges unchanged. Larger hops take boolean sparse
    matrix powers of that adjacency; the result keeps the same sorted key layout.
    """
    if hops < 1:
        raise ValueError("Require at least one hop.")
    result = attention_edges(edges, num_nodes)
    if hops == 1:
        return result
    with torch.autocast(device_type=result.device.type, enabled=False):
        ones = torch.ones(result.shape[1], device=result.device, dtype=torch.float32)
        adjacency = torch.sparse_coo_tensor(result, ones, (num_nodes, num_nodes)).coalesce()
        reach = adjacency
        for _ in range(hops - 1):
            product = torch.sparse.mm(reach, adjacency).coalesce()
            reach = torch.sparse_coo_tensor(
                product.indices(), torch.ones_like(product.values()), product.shape
            ).coalesce()
        keys = torch.unique(reach.indices()[0] * num_nodes + reach.indices()[1], sorted=True)
    return torch.stack([keys // num_nodes, keys % num_nodes])


def edge_attention(q, k, v, edges):
    """q/k/v: [nodes, heads, head_dim]; edges: [query_node, key_node].

    Stores O(E*heads*head_dim), not O(N*N). Layer checkpointing bounds retained
    training activations. This first implementation prioritises exact semantics.
    """
    source, target = edges
    # Match fused SDPA's accumulation precision under bf16 autocast.
    scores = (q[source].float() * k[target].float()).sum(-1) / math.sqrt(q.shape[-1])
    index = source.unsqueeze(-1).expand_as(scores)
    maximum = torch.full((q.shape[0], q.shape[1]), -torch.inf, device=q.device, dtype=torch.float32)
    maximum.scatter_reduce_(0, index, scores.detach(), reduce="amax", include_self=True)
    weights = torch.exp(scores - maximum[source])
    denominator = torch.zeros_like(maximum).scatter_add_(0, index, weights)
    weights = weights / denominator[source].clamp_min(1e-20)
    result = torch.zeros(v.shape, device=v.device, dtype=torch.float32)
    result.index_add_(0, source, weights.unsqueeze(-1) * v[target].float())
    return result.to(v.dtype)


compiled_edge_attention = torch.compile(edge_attention, dynamic=True)


class EdgeAttention(Attention):
    @classmethod
    def from_upstream(cls, original):
        with torch.random.fork_rng(devices=[]):
            result = cls(
                original.dim,
                num_heads=original.num_heads,
                bias=original.bias,
                attn_type="torch",
                qkv_norm=original.qkv_norm,
                value_residual=original.value_residual,
                is_first_layer=original.is_first_layer,
            )
        result.load_state_dict(original.state_dict())
        return result

    def forward(self, q, kv=None, edge_index=None, initial_values=None, kv_mask=None, **kwargs):
        if kv is not None or q.shape[0] != 1 or kv_mask is not None:
            raise ValueError("Edge attention currently requires one unpadded self-attention event.")
        if edge_index is None:
            raise ValueError("Candidate edges are required.")
        q, k, v = self._prepare_qkv(q, None, initial_values)
        kernel = compiled_edge_attention if q.is_cuda else edge_attention
        result = kernel(q[0].transpose(0, 1), k[0].transpose(0, 1), v[0].transpose(0, 1), edge_index)
        result = result.transpose(0, 1).unsqueeze(0)
        return self.out_proj(self.recombine_heads(result))


def graph_window_mask(edges, num_nodes, window_size):
    """Union of a periodic rank window and graph edges, with each key represented once."""
    if window_size < 1 or num_nodes < 1:
        raise ValueError('Require positive window size and event length.')
    # Allocate only a boolean N*N mask. Fused SDPA does not store dense attention scores.
    mask = torch.zeros((num_nodes, num_nodes), device=edges.device, dtype=torch.bool)
    nodes = torch.arange(num_nodes, device=edges.device)
    offsets = torch.arange(-min(window_size // 2, num_nodes), min(window_size // 2, num_nodes) + 1, device=edges.device)
    neighbors = (nodes[:, None] + offsets[None]) % num_nodes
    mask[nodes[:, None], neighbors] = True
    mask[edges[0], edges[1]] = True
    return mask


class UnionAttention(EdgeAttention):
    """One softmax over the graph/window union, using the source QKV projections."""

    def forward(self, q, kv=None, edge_index=None, initial_values=None, kv_mask=None, attn_mask=None, **kwargs):
        if kv is not None or q.shape[0] != 1 or kv_mask is not None or attn_mask is None:
            raise ValueError('Union attention requires one unpadded event and an explicit union mask.')
        q, k, v = self._prepare_qkv(q, None, initial_values)
        if q.is_cuda:
            # Refuse a silent quadratic-score fallback on the large full-detector events.
            with sdpa_kernel(SDPBackend.EFFICIENT_ATTENTION):
                result = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
        else:
            result = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
        return self.out_proj(self.recombine_heads(result))


class CheckpointLayer(nn.Module):
    def __init__(self, layer):
        super().__init__()
        self.layer = layer

    def forward(self, x, **kwargs):
        if self.training and torch.is_grad_enabled():
            return checkpoint(self.layer, x, use_reentrant=False, **kwargs)
        return self.layer(x, **kwargs)


class CheckpointedDecoderLayer(MaskFormerDecoderLayer):
    def forward(self, x, *args, **kwargs):
        if self.training and torch.is_grad_enabled():
            return checkpoint(super().forward, x, *args, use_reentrant=False, **kwargs)
        return super().forward(x, *args, **kwargs)


class CheckpointedObjectValidTask(ObjectValidTask):
    def loss(self, outputs, targets):
        if self.training and torch.is_grad_enabled():
            return checkpoint(super().loss, outputs, targets, use_reentrant=False)
        return super().loss(outputs, targets)


class CheckpointedObjectHitMaskTask(ObjectHitMaskTask):
    def loss(self, outputs, targets):
        if self.training and torch.is_grad_enabled():
            return checkpoint(super().loss, outputs, targets, use_reentrant=False)
        return super().loss(outputs, targets)


class SingleInputMaskMixin:
    """Use merged keys for one hit stream while retaining the ColliderML output contract."""

    def forward(self, x):
        values = dict(x)
        values[self.input_constituent + "_embed"] = x["key_embed"]
        values[self.input_constituent + "_valid"] = x["key_valid"]
        return super().forward(values)

    def attn_mask(self, outputs, threshold=None):
        masks = super().attn_mask(outputs, threshold)
        return {"key": masks[self.input_constituent]} if masks else {}


class SingleInputObjectHitMaskTask(SingleInputMaskMixin, ObjectHitMaskTask):
    pass


class CheckpointedSingleInputObjectHitMaskTask(SingleInputMaskMixin, CheckpointedObjectHitMaskTask):
    pass


class SparseSingleInputObjectHitMaskTask(SparseBinaryCostMixin, SingleInputObjectHitMaskTask):
    pass


class SparseCheckpointedSingleInputObjectHitMaskTask(SparseBinaryCostMixin, CheckpointedSingleInputObjectHitMaskTask):
    pass


class GraphEncoder(Encoder):
    def __init__(self, *args, hops=1, **kwargs):
        if kwargs.get("value_residual") or kwargs.get("num_register_tokens") or kwargs.get("score_mod"):
            raise ValueError(
                "Graph encoder currently supports the paper configuration without registers, value residuals, or score modifiers."
            )
        if int(hops) != hops or hops < 1:
            raise ValueError("Graph hops must be a positive integer.")
        kwargs.update(attn_type="torch", window_size=None, window_wrap=False)
        super().__init__(*args, **kwargs)
        self.hops = int(hops)
        self.union_start = None
        self.union_window_size = None
        for layer in self.layers:
            layer.attn.fn = EdgeAttention.from_upstream(layer.attn.fn)

    def configure_window_union(self, graph_layers=6, window_size=512):
        if self.union_start is not None or not 0 <= graph_layers < len(self.layers) or window_size < 1:
            raise ValueError('Specify a new union schedule with at least one union-attention layer.')
        self.union_start, self.union_window_size = graph_layers, window_size
        for wrapped in self.layers[graph_layers:]:
            layer = wrapped.layer if isinstance(wrapped, CheckpointLayer) else wrapped
            layer.attn.fn = UnionAttention.from_upstream(layer.attn.fn)

    def forward(self, x, x_sort_value=None, kv_mask=None, **kwargs):
        if x.shape[0] != 1 or (kv_mask is not None and not bool(kv_mask.all())):
            raise ValueError("Graph encoder requires one complete, unpadded event.")
        edges = GRAPH.get()
        if edges is None:
            raise ValueError("Graph encoder called without an event graph.")
        permutation = None
        if x_sort_value is not None:
            permutation = x_sort_value[0].argsort()
            x = x[:, permutation]
            edges = permutation.argsort()[edges]
        edges = khop_edges(edges, x.shape[1], self.hops)
        union = None
        if self.union_start is not None:
            if x_sort_value is None:
                raise ValueError('Graph/window union requires phi sorting.')
            union = graph_window_mask(edges, x.shape[1], self.union_window_size)
        for index, layer in enumerate(self.layers):
            arguments = {'attn_mask': union} if union is not None and index >= self.union_start else {}
            x = layer(x, edge_index=edges, initial_values=None, kv_mask=None, **arguments)
        if permutation is not None:
            x = x[:, permutation.argsort()]
        return x


class GraphAwareMaskFormer(MaskFormer):
    def forward(self, inputs):
        edges = inputs.get("graph_edge_index")
        if edges is not None and getattr(self, 'graph_keep_fraction', 1.0) < 1:
            edges = keep_edges(edges, self.graph_keep_fraction)
        oracle = getattr(self, 'graph_oracle', None)
        if edges is not None and oracle is not None:
            if 'graph_edge_target' not in inputs:
                raise ValueError('graph_oracle needs graph_edge_target (attached by pilot.train.loop.move).')
            edges = oracle_edges(edges, inputs['graph_edge_target'], *oracle)
        token = GRAPH.set(edges)
        coordinates_token = None
        try:
            if getattr(self.encoder, 'relative_geometry', False):
                if self.sorter is not None:
                    raise ValueError('Relative geometry does not support a separate input sorter.')
                coordinates = torch.stack([inputs[f'sihit_{field}'] for field in ('r', 'phi', 'z')], dim=-1)
                coordinates_token = HIT_COORDINATES.set(coordinates)
            return super().forward(inputs)
        finally:
            if coordinates_token is not None:
                HIT_COORDINATES.reset(coordinates_token)
            GRAPH.reset(token)

    def loss(self, outputs, targets):
        """Upstream MaskFormer.loss; with parallel_matching set, all layers are matched at once in worker
        processes (parallel_matching.solve_layers) instead of one after another. Same costs, solver,
        permutation and losses.

        Non-finite costs never reach the solver: the layers with a non-finite cost among the valid targets are
        recorded in `self.matching_report` ('nonfinite_cost_layers') and their costs are replaced by finite
        stand-ins (finite_costs) so the step can complete; the trainer then skips that update on every rank
        (pilot.train.spike_guard). Native-solver results that are no permutation are solved again with SciPy
        ('solver_fallbacks')."""
        workers = getattr(self, 'parallel_matching', 0)
        if not workers or self.sorter is not None:
            return super().loss(outputs, targets)
        from .parallel_matching import solve_layers

        costs = {}
        for layer_name, layer_outputs in outputs.items():
            layer_costs = None
            for task in self.tasks:
                if task.name not in layer_outputs:
                    continue
                for cost in task.cost(layer_outputs[task.name], targets).values():
                    layer_costs = cost if layer_costs is None else layer_costs + cost
            if layer_costs is not None:
                costs[layer_name] = layer_costs.detach()
        valid = targets[f"{self.target_object}_valid"]
        batch_idxs = torch.arange(valid.shape[0]).unsqueeze(1)
        report = {'nonfinite_cost_layers': [], 'solver_fallbacks': 0}
        costs = finite_costs(costs, valid, report)
        solved = solve_layers(list(costs.values()), valid, self.matcher.solver, workers, report=report)
        self.matching_report = report
        for layer_name, pred_idxs in zip(costs, solved, strict=True):
            for task in self.tasks:
                if not task.permute_loss or task.name not in outputs[layer_name]:
                    continue
                for output_name in task.outputs:
                    outputs[layer_name][task.name][output_name] = outputs[layer_name][task.name][output_name][
                        batch_idxs, pred_idxs
                    ]
        losses = {}
        for layer_name in outputs:
            losses[layer_name] = {}
            for task in self.tasks:
                if task.name in outputs[layer_name]:
                    losses[layer_name][task.name] = task.loss(outputs[layer_name][task.name], targets)
        return losses, targets

    def predict(self, outputs):
        # The existing ColliderML writer consumes probabilities; the pinned paper
        # task API exposes only thresholded booleans. Add probabilities at the boundary.
        predictions = super().predict(outputs)
        for layer, tasks in outputs.items():
            for task, values in tasks.items():
                if not isinstance(values, dict):
                    continue
                for key, value in values.items():
                    if key.endswith("_logit"):
                        predictions[layer].setdefault(task, {})[key[:-6] + "_valid_prob"] = value.detach().sigmoid()
        return predictions
