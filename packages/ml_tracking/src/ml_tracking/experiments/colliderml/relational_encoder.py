"""One-hop edge-aware attention for the ColliderML MaskFormer encoder."""
import math
import os
from functools import partial

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from .graph_attention import GRAPH, HIT_COORDINATES, CheckpointLayer, GraphEncoder, attention_edges


def relative_edge_features(coordinates, edges):
    """Sender minus receiver: dr/1m, dz/3m, sin(dphi), 1-cos(dphi), deta."""
    if coordinates.ndim != 3 or coordinates.shape[0] != 1 or coordinates.shape[-1] != 3:
        raise ValueError('Expected coordinates [1, hits, (r, phi, z)].')
    with torch.autocast(device_type=coordinates.device.type, enabled=False):
        r, phi, z = coordinates[0].float().unbind(-1)
        eta = torch.asinh(z / r.clamp_min(1e-8))
        receiver, sender = edges
        delta = phi[sender] - phi[receiver]
        # The cache stores lengths as raw millimeters multiplied by 0.01.
        return torch.stack(((r[sender]-r[receiver])/10, (z[sender]-z[receiver])/30,
                            delta.sin(), 1-delta.cos(), eta[sender]-eta[receiver]), dim=-1)


# Edges per chunk for the per-edge work below. Chunks are checkpointed, so no [edges, dim] tensor is held
# for backward; at PU200 (about 4M directed edges with self loops) full-size fp32 messages are 4 GB each.
EDGE_CHUNK = int(os.environ.get('MLTR_EDGE_CHUNK', 1 << 22))
# Per-chunk checkpointing saves ~3 GB at PU200 but costs ~15% time once the edge ops are fused; off by default.
CHUNK_CHECKPOINT = os.environ.get('MLTR_EDGE_CHECKPOINT', '0') == '1'


# Gathers use x[index]: its sort-based backward beat index_select's bf16 atomic index_add (3.6 vs 1.7 s, PU200).
def _gather_sum(to_receiver, to_sender, state, norm_weight, norm_bias, weight, bias, receiver, sender, eps: float):
    edge_term = F.linear(F.layer_norm(state, state.shape[-1:], norm_weight, norm_bias, eps), weight, bias)
    return to_receiver[receiver] + to_sender[sender] + edge_term


def _edge_scores(q, k, bias, receiver, sender, head_dim: int):
    return (q[receiver].float() * k[sender].float()).sum(-1) / math.sqrt(head_dim) + bias.float()


def _weighted_scatter(messages_source, extra, weights, receiver, sender, nodes: int):
    messages = messages_source[sender]
    if extra is not None:
        messages = messages + extra
    weighted = messages.float() * weights.unsqueeze(-1)
    return weighted.new_zeros((nodes, *weighted.shape[1:])).index_add(0, receiver, weighted)


# torch.compile fuses each gather with its elementwise work and reduction, so no [edges, dim] tensor is
# written to memory; the unfused versions are kept for CPU and comparison. FUSED=False restores them.
FUSED = True
_compiled = {name: torch.compile(function, dynamic=True)
             for name, function in (('gather_sum', _gather_sum), ('edge_scores', _edge_scores),
                                    ('weighted_scatter', _weighted_scatter))}


def edge_op(name, *args):
    function = _compiled[name] if FUSED and args[0].is_cuda else globals()['_' + name]
    return function(*args)


def edge_chunks(edges):
    return [(start, min(start + EDGE_CHUNK, edges)) for start in range(0, edges, EDGE_CHUNK)]


def maybe_checkpoint(function, *args):
    if CHUNK_CHECKPOINT and torch.is_grad_enabled() and any(torch.is_tensor(a) and a.requires_grad for a in args):
        return checkpoint(function, *args, use_reentrant=False)
    return function(*args)


def receiver_softmax(logits, receivers, nodes):
    """Receiver-wise FP32 softmax weights over incoming edges (same reduction as aggregate_messages)."""
    scores = logits.float()
    index = receivers.reshape(-1, *([1] * (scores.ndim - 1))).expand_as(scores)
    maximum = scores.new_full((nodes, *scores.shape[1:]), -torch.inf)
    maximum.scatter_reduce_(0, index, scores.detach(), reduce='amax', include_self=True)
    weights = (scores - maximum[receivers]).exp()
    denominator = scores.new_zeros(maximum.shape).scatter_add_(0, index, weights)
    return weights / denominator[receivers].clamp_min(1e-20)


def aggregate_messages(messages, receivers, nodes, logits):
    """Receiver-wise FP32 softmax aggregation."""
    scores = logits.float()
    index = receivers.reshape(-1, *([1] * (scores.ndim - 1))).expand_as(scores)
    maximum = scores.new_full((nodes, *scores.shape[1:]), -torch.inf)
    maximum.scatter_reduce_(0, index, scores.detach(), reduce='amax', include_self=True)
    weights = (scores - maximum[receivers]).exp()
    denominator = scores.new_zeros(maximum.shape).scatter_add_(0, index, weights)
    weights = weights / denominator[receivers].clamp_min(1e-20)
    weighted = messages.float() * weights.unsqueeze(-1)
    out = weighted.new_zeros((nodes, *weighted.shape[1:]))
    return out.index_add(0, receivers, weighted).to(messages.dtype)


class EdgeUpdate(nn.Module):
    def __init__(self, dim, edge_dim):
        super().__init__()
        self.node_norm = nn.LayerNorm(dim)
        self.edge_norm = nn.LayerNorm(edge_dim)
        self.net = nn.Sequential(nn.Linear(2 * dim + edge_dim, edge_dim), nn.SiLU(),
                                 nn.Linear(edge_dim, edge_dim))

    def forward(self, x, edges, state):
        # net[0]([h_r, h_s, n(e)]) = W_r h_r + W_s h_s + W_e n(e) + b: project nodes once, then gather.
        h = self.node_norm(x[0])
        dim, first = h.shape[-1], self.net[0]
        to_receiver = F.linear(h, first.weight[:, :dim])
        to_sender = F.linear(h, first.weight[:, dim:2 * dim])
        receiver, sender = edges

        def update(to_receiver, to_sender, state, receiver, sender):
            hidden = edge_op('gather_sum', to_receiver, to_sender, state, self.edge_norm.weight, self.edge_norm.bias,
                             first.weight[:, 2 * dim:], first.bias, receiver, sender, self.edge_norm.eps)
            return state + self.net[2](self.net[1](hidden))

        return torch.cat([maybe_checkpoint(update, to_receiver, to_sender, state[a:b], receiver[a:b], sender[a:b])
                          for a, b in getattr(self, '_inference_chunks', edge_chunks)(state.shape[0])])


class RelationalMessages(nn.Module):
    def __init__(self, attention, edge_dim, edge_values=True):
        super().__init__()
        self.dim = attention.dim
        self.attention = attention
        self.edge_values = edge_values
        self.values = nn.Linear(edge_dim, self.dim, bias=False)
        self.bias = nn.Linear(edge_dim, attention.num_heads)

    def forward(self, x, edge_index, edge_state, **kwargs):
        receiver, sender = edge_index
        attention = self.attention
        q, k, v = attention._prepare_qkv(x, None, None)
        q, k, v = (t[0].transpose(0, 1) for t in (q, k, v))
        nodes, heads, head_dim = x.shape[1], attention.num_heads, attention.head_dim
        chunks = getattr(self, '_inference_chunks', edge_chunks)(edge_state.shape[0])

        def score(q, k, state, receiver, sender):
            return edge_op('edge_scores', q, k, self.bias(state), receiver, sender, head_dim)

        def message(v, state, weights, receiver, sender):
            extra = self.values(state).reshape(-1, heads, head_dim) if self.edge_values else None
            return edge_op('weighted_scatter', v, extra, weights, receiver, sender, nodes)

        scores = torch.cat([maybe_checkpoint(score, q, k, edge_state[a:b], receiver[a:b], sender[a:b])
                            for a, b in chunks])
        weights = receiver_softmax(scores, receiver, nodes)
        # Output dtype of the unchunked messages (bf16 under autocast), from a one-edge probe.
        dtype = (v[:1] + self.values(edge_state[:1]).reshape(-1, heads, head_dim)).dtype if self.edge_values else v.dtype
        output = None
        for a, b in chunks:
            partial_sum = maybe_checkpoint(message, v, edge_state[a:b], weights[a:b], receiver[a:b], sender[a:b])
            output = partial_sum if output is None else output + partial_sum
        return attention.out_proj(output.to(dtype).reshape(1, nodes, self.dim))


class RelationalEncoder(nn.Module):
    """Fixed one-hop topology; directed edge states reset for each event/forward."""
    def __init__(self, encoder, variant, edge_dim=32, checkpoint_layers=True, persistent_edge_state=True,
                 relative_geometry=False, edge_values=True, edge_mlp=True):
        """edge_values / edge_mlp (ablations, default on): edge-conditioned values in the messages, and the
        per-layer edge MLP. With edge_mlp=False the edge state is the (reset or carried) state plus the
        layer's geometry projection, so edge_mlp=False, edge_values=False, relative_geometry=True leaves
        only a per-layer, per-head bias linear in the relative geometry."""
        super().__init__()
        if not isinstance(encoder, GraphEncoder) or encoder.hops != 1 or encoder.union_start is not None:
            raise ValueError('Relational studies require a pure one-hop GraphEncoder.')
        if variant != 'edge' or isinstance(edge_dim, bool) or int(edge_dim) != edge_dim or edge_dim < 2:
            raise ValueError('Require variant=edge and integer edge_dim >= 2.')
        if not isinstance(persistent_edge_state, bool):
            raise ValueError('persistent_edge_state must be boolean.')
        if not isinstance(relative_geometry, bool):
            raise ValueError('relative_geometry must be boolean.')
        if not isinstance(edge_values, bool) or not isinstance(edge_mlp, bool):
            raise ValueError('edge_values and edge_mlp must be boolean.')
        self.edge_values, self.edge_mlp = edge_values, edge_mlp
        self.variant, self.edge_dim = variant, int(edge_dim)
        self.persistent_edge_state = persistent_edge_state
        self.relative_geometry = relative_geometry
        self.attn_type = 'torch'
        self.checkpoint_layers = checkpoint_layers
        self.layers = nn.ModuleList()
        self.updates = nn.ModuleList()
        for wrapped in encoder.layers:
            layer = wrapped.layer if isinstance(wrapped, CheckpointLayer) else wrapped
            self.updates.append(EdgeUpdate(layer.dim, self.edge_dim))
            layer.attn.fn = RelationalMessages(layer.attn.fn, self.edge_dim, edge_values=edge_values)
            self.layers.append(layer)
        if relative_geometry:
            with torch.random.fork_rng(devices=[]):
                self.geometry_projections = nn.ModuleList(nn.Linear(5, self.edge_dim, bias=False)
                                                         for _ in self.layers)
            for projection in self.geometry_projections:
                nn.init.zeros_(projection.weight)

    def block(self, index, x, state, edges, geometry=None):
        previous = torch.zeros_like(state) if not self.persistent_edge_state else state
        if self.relative_geometry:
            if geometry is None:
                raise ValueError('Relative geometry requires edge coordinates.')
            previous = previous + self.geometry_projections[index](geometry.to(previous.dtype))
        state = self.updates[index](x, edges, previous) if self.edge_mlp else previous
        return self.layers[index](x, edge_index=edges, edge_state=state), state

    def forward(self, x, x_sort_value=None, kv_mask=None, **kwargs):
        if x.shape[0] != 1 or (kv_mask is not None and not bool(kv_mask.all())):
            raise ValueError('Relational encoder requires one unpadded event.')
        edges = GRAPH.get()
        if edges is None:
            raise ValueError('Event graph is required.')
        edges = getattr(self, '_inference_topology', attention_edges)(edges, x.shape[1])
        geometry = None
        if self.relative_geometry:
            coordinates = HIT_COORDINATES.get()
            if coordinates is None or coordinates.shape[1] != x.shape[1]:
                raise ValueError('Relative geometry requires matching hit coordinates.')
            geometry = relative_edge_features(coordinates, edges)
        state = x.new_zeros((edges.shape[1], self.edge_dim))
        for index in range(len(self.layers)):
            block = partial(self.block, index, geometry=geometry)
            if self.checkpoint_layers and self.training and torch.is_grad_enabled():
                x, state = checkpoint(block, x, state, edges, use_reentrant=False)
            else:
                x, state = block(x, state, edges)
        return x
