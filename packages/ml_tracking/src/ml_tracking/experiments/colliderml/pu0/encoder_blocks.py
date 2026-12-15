"""Round-3 encoder attention-pattern blocks ported onto the post-lock tree (families F7E and F7F).

Opt-in keys inside the plan's `"blocks"` dict, dispatched by `building_blocks.apply` when present. With `"blocks"`
absent (the default EdgeGeo and FlexGeo plans) or with `"enabled": false`, no parameters are added, no RNG draw is
made, and the encoder forward path is identical to the default model's.

  dynamic_knn:  {"k": 16, "every": 2}
                EdgeGeo (`RelationalEncoder` with `relative_geometry=True` and `persistent_edge_state=False`):
                layers 0 .. every-1 attend on the module-map 1-hop graph; from layer `every` onward, every `every`
                layers the attention graph is the module-map graph united with each hit's `k` nearest other hits by
                cosine similarity of the current normalized hidden state (detached), with relative geometry recomputed
                and edge state starting from zero at every layer.

  flex_headwin: {"heads": 4, "phi_scale": 0.5, "eta_scale": 2.0}
                FlexGeo (`GeometricFlexEncoder`): the last `heads` attention heads use per-head angular cuts
                `(phi_scale * dphi, eta_scale * deta)` (same window area when `phi_scale * eta_scale == 1`), while the
                remaining heads keep `(dphi, deta)`. Active `BlockMask` KV blocks are computed from the union window
                `(max(phi_cut), max(eta_cut))` and `mask_mod` applies `phi_cut[h]`, `eta_cut[h]` per head.

Graph-free neighbourhoods:

  graph_free:   {"pattern": "full"} | {"pattern": "knn", "k": 16, "every": 2}
                EdgeGeo (same encoder checks as dynamic_knn); the encoder does not read the module-map graph.
                "full" (arm no_graph): every hit attends to every hit of the event and there are no edges, so no edge
                state: each relational layer runs as plain multi-head attention with its own q/k/v/out projections
                (scaled_dot_product_attention). This equals the relational layer on the complete graph with zero
                edge state (the per-head bias of a zero state is a constant that cancels in the softmax; the edge
                values of a zero state are zero). The edge MLPs, geometry projections and edge value/bias layers stay
                in the parameter set but receive no gradient. Requires maskformer.edge_features false.
                {"pattern": "full", "registers": n} (AlphaHits backbone): n learned register
                tokens (encoder.registers [n, dim], N(0, 0.02^2), drawn in a forked RNG seeded with the plan seed +
                REGISTER_SEED_OFFSET, so every other initial weight is unchanged) are prepended to the hit sequence
                before the first layer and removed after the last; absent or 0 = unchanged.
                "knn" (arm knn_only): dynamic_knn without the graph union. At layers 0, every, 2*every, ... the
                attention graph is each hit's k nearest other hits by cosine similarity of the current normalized
                hidden state (detached), symmetrised with self loops (attention_edges); at layer 0 the hidden state is
                the encoder input (the embedded 9 input features). Edge state from zero at every layer; relative
                geometry on those edges, or zero when maskformer.edge_features is false (as no_edge_features).

  flex_knn:     {"k": 16, "every": 2}
                FlexGeo (arm knn_fg): dynamic_knn adapted to the window encoder. Layers 0 .. every-1 use the default
                geometric window; from layer `every` on, every `every` layers the mask is the window united with the
                symmetric kNN adjacency (k nearest other hits by cosine of the normalized hidden state, detached).
                Active KV blocks = window blocks plus every block pair holding a kNN pair; mask_mod = window | kNN.
"""

import math
from functools import partial

import torch
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

KNOWN = {'dynamic_knn', 'flex_headwin', 'graph_free', 'flex_knn'}
REGISTER_SEED_OFFSET = 271829


def enabled(options, name):
    block = (options or {}).get(name)
    return block is not None and block.get('enabled', True)


def _wrapped(d):
    return torch.remainder(d + math.pi, 2 * math.pi) - math.pi


def _attention(layer):
    from ..graph_attention import CheckpointLayer

    layer = layer.layer if isinstance(layer, CheckpointLayer) else layer
    return layer.attn.fn


def _validate_dynamic_knn(model, block):
    from ..relational_encoder import RelationalEncoder

    encoder = model.encoder
    if not isinstance(encoder, RelationalEncoder) or encoder.persistent_edge_state or not encoder.relative_geometry:
        raise ValueError(
            'dynamic_knn needs the EdgeGeo relational encoder with relative geometry and no persistent edge state.'
        )
    k, every = int(block.get('k', 16)), int(block.get('every', 2))
    if k < 1 or every < 1:
        raise ValueError('dynamic_knn requires k >= 1 and every >= 1.')
    return encoder, k, every


def _patch_dynamic_knn(model, block):
    from ..graph_attention import GRAPH, HIT_COORDINATES, attention_edges
    from ..relational_encoder import relative_edge_features

    encoder, k, every = _validate_dynamic_knn(model, block)

    def forward(x, x_sort_value=None, kv_mask=None, **kwargs):
        if x.shape[0] != 1 or (kv_mask is not None and not bool(kv_mask.all())):
            raise ValueError('Relational encoder requires one unpadded event.')
        raw = GRAPH.get()
        if raw is None:
            raise ValueError('Event graph is required.')
        hits = x.shape[1]
        coordinates = HIT_COORDINATES.get()
        if coordinates is None or coordinates.shape[1] != hits:
            raise ValueError('Relative geometry requires matching hit coordinates.')
        topology = getattr(encoder, '_inference_topology', attention_edges)
        edges = topology(raw, hits)
        geometry = relative_edge_features(coordinates, edges)
        for index in range(len(encoder.layers)):
            if index and index % every == 0:
                with torch.no_grad():
                    hidden = F.normalize(x[0].float(), dim=-1)
                    nearest = (hidden @ hidden.T).topk(min(k + 1, hits), dim=-1).indices[:, 1:]
                    receivers = torch.arange(hits, device=x.device).repeat_interleave(nearest.shape[1])
                    knn = torch.stack([receivers, nearest.reshape(-1)])
                    edges = topology(torch.cat([raw.long(), knn], dim=1), hits)
                    geometry = relative_edge_features(coordinates, edges)
            state = x.new_zeros((edges.shape[1], encoder.edge_dim))
            block_fn = partial(encoder.block, index, geometry=geometry)
            if encoder.checkpoint_layers and encoder.training and torch.is_grad_enabled():
                x, _ = checkpoint(block_fn, x, state, edges, use_reentrant=False)
            else:
                x, _ = block_fn(x, state, edges)
        return x

    encoder.forward = forward


def head_window_block_mask(phi, eta, phi_cut, eta_cut):
    """geometric_flex.geometric_block_mask with per-head cuts [heads]; active blocks from the union window."""
    from torch.nn.attention.flex_attention import BlockMask

    from ..geometric_flex import BLOCK

    n = phi.shape[0]
    if n % BLOCK:
        raise ValueError('Pad the sequence to whole blocks.')
    blocks = n // BLOCK
    dphi, deta = float(phi_cut.max()), float(eta_cut.max())
    phi_b, eta_b = phi.view(blocks, BLOCK), eta.clamp(-10, 10).view(blocks, BLOCK)
    centre = torch.atan2(phi_b.sin().mean(1), phi_b.cos().mean(1))
    half = (torch.remainder(phi_b - centre[:, None] + math.pi, 2 * math.pi) - math.pi).abs().amax(1)
    eta_lo, eta_hi = eta_b.amin(1), eta_b.amax(1)
    dcentre = (torch.remainder(centre[:, None] - centre[None] + math.pi, 2 * math.pi) - math.pi).abs()
    active = (
        (dcentre <= half[:, None] + half[None] + dphi)
        & (eta_lo[:, None] <= eta_hi[None] + deta)
        & (eta_lo[None] <= eta_hi[:, None] + deta)
    )
    counts = active.sum(1).int()
    indices = torch.argsort((~active).int(), dim=1, stable=True).int()

    def mask_mod(b, h, q, k):
        d = (phi[q] - phi[k]).abs()
        d = torch.minimum(d, 2 * math.pi - d)
        return (d < phi_cut[h]) & ((eta[q] - eta[k]).abs() < eta_cut[h])

    return BlockMask.from_kv_blocks(
        counts[None, None], indices[None, None], BLOCK_SIZE=BLOCK, mask_mod=mask_mod, seq_lengths=(n, n)
    )


def _validate_flex_headwin(model, block):
    from ..geometric_flex import GeometricFlexEncoder

    encoder = model.encoder
    if not isinstance(encoder, GeometricFlexEncoder):
        raise ValueError('FlexGeo blocks need the geometric flex encoder (repair.geometric_flex).')
    heads = _attention(encoder.layers[0]).num_heads
    changed = int(block.get('heads', heads // 2))
    phi_scale, eta_scale = float(block.get('phi_scale', 0.5)), float(block.get('eta_scale', 2.0))
    if not 0 <= changed <= heads or min(phi_scale, eta_scale) <= 0:
        raise ValueError(f'flex_headwin needs 0 <= heads <= {heads} and positive scales.')
    return encoder, heads, changed, phi_scale, eta_scale


def _install_flex_headwin(model, block):
    encoder, heads, changed, phi_scale, eta_scale = _validate_flex_headwin(model, block)
    if getattr(encoder, '_inference_mask', None) is not None:
        raise ValueError('flex_headwin does not support an overridden inference mask.')

    def mask(phi, eta, dphi, deta):
        phi_cut = torch.full((heads,), dphi, device=phi.device)
        eta_cut = torch.full((heads,), deta, device=phi.device)
        phi_cut[heads - changed :] = dphi * phi_scale
        eta_cut[heads - changed :] = deta * eta_scale
        return head_window_block_mask(phi, eta, phi_cut, eta_cut)

    # GeometricFlexEncoder.forward builds its block mask with `_inference_mask` when set (the training code had the
    # same call through its own attribute).
    encoder._inference_mask = mask
    encoder._head_windows = True


def knn_neighbours(hidden, k):
    """[hits, k] indices of each row's k nearest other rows by cosine similarity (no gradient; self excluded as the
    top match, as in dynamic_knn)."""
    with torch.no_grad():
        unit = F.normalize(hidden.float(), dim=-1)
        return (unit @ unit.T).topk(min(k + 1, hidden.shape[0]), dim=-1).indices[:, 1:]


def _validate_graph_free(model, block):
    encoder, _, _ = _validate_dynamic_knn(model, {'k': block.get('k', 16), 'every': block.get('every', 2)})
    pattern = block.get('pattern')
    if pattern not in ('full', 'knn'):
        raise ValueError('graph_free.pattern must be "full" or "knn".')
    if pattern == 'full' and set(block) - {'pattern', 'enabled', 'registers'}:
        raise ValueError('graph_free "full" takes no k / every.')
    if pattern != 'full' and block.get('registers'):
        raise ValueError('graph_free registers need the "full" pattern.')
    return encoder, pattern, int(block.get('k', 16)), int(block.get('every', 2))


def _dense_messages(messages):
    """RelationalMessages.forward on the complete graph with zero edge state, as dense attention."""

    def forward(x, edge_index=None, edge_state=None, **kwargs):
        if edge_index is not None or edge_state is not None:
            raise ValueError('graph_free "full" has no edges.')
        attention = messages.attention
        q, k, v = attention._prepare_qkv(x, None, None)  # [1, heads, hits, head_dim]
        out = F.scaled_dot_product_attention(q, k, v)
        return attention.out_proj(out.transpose(1, 2).reshape(1, x.shape[1], messages.dim))

    return forward


def _patch_graph_free(model, block):
    from ..graph_attention import HIT_COORDINATES, attention_edges
    from ..relational_encoder import relative_edge_features

    encoder, pattern, k, every = _validate_graph_free(model, block)

    def checks(x, kv_mask):
        if x.shape[0] != 1 or (kv_mask is not None and not bool(kv_mask.all())):
            raise ValueError('Relational encoder requires one unpadded event.')

    if pattern == 'full':
        for layer in encoder.layers:
            layer.attn.fn.forward = _dense_messages(layer.attn.fn)
        registers = int(block.get('registers', 0) or 0)
        if registers:
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(int(model.block_seed) + REGISTER_SEED_OFFSET)
                encoder.registers = torch.nn.Parameter(0.02 * torch.randn(registers, model.decoder.dim))

        def forward(x, x_sort_value=None, kv_mask=None, **kwargs):
            checks(x, kv_mask)
            if getattr(encoder, 'edge_features', True):
                raise ValueError('graph_free "full" needs maskformer.edge_features false (there are no edges).')
            if registers:
                x = torch.cat([encoder.registers.to(x.dtype)[None], x], dim=1)
            for layer in encoder.layers:
                if encoder.checkpoint_layers and encoder.training and torch.is_grad_enabled():
                    x = checkpoint(layer, x, use_reentrant=False)
                else:
                    x = layer(x)
            return x[:, registers:] if registers else x
    else:

        def forward(x, x_sort_value=None, kv_mask=None, **kwargs):
            checks(x, kv_mask)
            hits = x.shape[1]
            coordinates = HIT_COORDINATES.get()
            if coordinates is None or coordinates.shape[1] != hits:
                raise ValueError('Relative geometry requires matching hit coordinates.')
            topology = getattr(encoder, '_inference_topology', attention_edges)
            for index in range(len(encoder.layers)):
                if index % every == 0:
                    with torch.no_grad():
                        nearest = knn_neighbours(x[0], k)
                        receivers = torch.arange(hits, device=x.device).repeat_interleave(nearest.shape[1])
                        edges = topology(torch.stack([receivers, nearest.reshape(-1)]), hits)
                        geometry = (
                            relative_edge_features(coordinates, edges)
                            if getattr(encoder, 'edge_features', True)
                            else x.new_zeros((edges.shape[1], 5), dtype=torch.float32)
                        )
                state = x.new_zeros((edges.shape[1], encoder.edge_dim))
                block_fn = partial(encoder.block, index, geometry=geometry)
                if encoder.checkpoint_layers and encoder.training and torch.is_grad_enabled():
                    x, _ = checkpoint(block_fn, x, state, edges, use_reentrant=False)
                else:
                    x, _ = block_fn(x, state, edges)
            return x

    encoder.forward = forward


def knn_union_block_mask(phi, eta, dphi, deta, nearest):
    """geometric_flex.geometric_block_mask united with the symmetric kNN adjacency of `nearest` ([real, k] indices
    into the first `real` sorted positions)."""
    from torch.nn.attention.flex_attention import BlockMask

    from ..geometric_flex import BLOCK

    n = phi.shape[0]
    if n % BLOCK:
        raise ValueError('Pad the sequence to whole blocks.')
    blocks = n // BLOCK
    adjacency = torch.zeros((n, n), dtype=torch.bool, device=phi.device)
    rows = torch.arange(nearest.shape[0], device=phi.device).repeat_interleave(nearest.shape[1])
    cols = nearest.reshape(-1)
    adjacency[rows, cols] = True
    adjacency[cols, rows] = True
    phi_b, eta_b = phi.view(blocks, BLOCK), eta.clamp(-10, 10).view(blocks, BLOCK)
    centre = torch.atan2(phi_b.sin().mean(1), phi_b.cos().mean(1))
    half = (torch.remainder(phi_b - centre[:, None] + math.pi, 2 * math.pi) - math.pi).abs().amax(1)
    eta_lo, eta_hi = eta_b.amin(1), eta_b.amax(1)
    dcentre = (torch.remainder(centre[:, None] - centre[None] + math.pi, 2 * math.pi) - math.pi).abs()
    active = (
        (dcentre <= half[:, None] + half[None] + dphi)
        & (eta_lo[:, None] <= eta_hi[None] + deta)
        & (eta_lo[None] <= eta_hi[:, None] + deta)
    )
    active = active | adjacency.view(blocks, BLOCK, blocks, BLOCK).any(3).any(1)
    counts = active.sum(1).int()
    indices = torch.argsort((~active).int(), dim=1, stable=True).int()

    def mask_mod(b, h, q, k):
        d = (phi[q] - phi[k]).abs()
        d = torch.minimum(d, 2 * math.pi - d)
        return ((d < dphi) & ((eta[q] - eta[k]).abs() < deta)) | adjacency[q, k]

    return BlockMask.from_kv_blocks(
        counts[None, None], indices[None, None], BLOCK_SIZE=BLOCK, mask_mod=mask_mod, seq_lengths=(n, n)
    )


def _validate_flex_knn(model, block):
    from ..geometric_flex import GeometricFlexEncoder

    encoder = model.encoder
    if not isinstance(encoder, GeometricFlexEncoder):
        raise ValueError('FlexGeo blocks need the geometric flex encoder (repair.geometric_flex).')
    k, every = int(block.get('k', 16)), int(block.get('every', 2))
    if k < 1 or every < 1:
        raise ValueError('flex_knn requires k >= 1 and every >= 1.')
    return encoder, k, every


def _patch_flex_knn(model, block):
    """GeometricFlexEncoder.forward with the mask rebuilt as window | kNN every `every` layers from layer `every`."""
    from ..geometric_flex import PAD_ETA, geometric_block_mask, geometric_order, padded_length
    from ..graph_attention import HIT_COORDINATES
    from ..rotary_window import rotary_angles

    encoder, k, every = _validate_flex_knn(model, block)
    # Two mask_mod kinds (window, window | kNN) per padded length double the compiled flex_attention variants; the
    # 1,000-update smoke hit geometric_flex's limit of 64 and fell back to eager flex_attention. Raised for this arm only.
    torch._dynamo.config.cache_size_limit = max(torch._dynamo.config.cache_size_limit, 256)
    torch._dynamo.config.accumulated_cache_size_limit = max(torch._dynamo.config.accumulated_cache_size_limit, 1024)

    def forward(x, x_sort_value=None, kv_mask=None, **kwargs):
        coordinates = HIT_COORDINATES.get()
        if (
            x.shape[0] != 1
            or coordinates is None
            or coordinates.shape[1] != x.shape[1]
            or (kv_mask is not None and not bool(kv_mask.all()))
        ):
            raise ValueError('Geometric flex attention requires one unpadded event with hit coordinates.')
        if getattr(encoder, '_inference_mask', None) is not None or getattr(encoder, '_head_windows', False):
            raise ValueError('flex_knn does not support an overridden inference mask or flex_headwin.')
        r, phi, z = coordinates[0].float().unbind(-1)
        eta = torch.asinh(z / r.clamp_min(1e-8))
        order = getattr(encoder, '_inference_order', geometric_order)(phi, eta, encoder.bands)
        hits = x.shape[1]
        pad = getattr(encoder, '_inference_length', padded_length)(hits) - hits
        phi_s = torch.cat([phi[order], phi.new_zeros(pad)]).contiguous()
        eta_s = torch.cat([eta[order], eta.new_full((pad,), PAD_ETA)]).contiguous()
        mask = geometric_block_mask(phi_s, eta_s, encoder.dphi, encoder.deta)
        rotary = None
        if encoder.rotary:
            angles = rotary_angles(coordinates[:, order])
            angles = torch.cat([angles, angles.new_zeros(pad, angles.shape[1])])
            rotary = (angles.cos(), angles.sin())
        h = torch.cat([x[:, order], x.new_zeros(1, pad, x.shape[2])], dim=1)
        for index, layer in enumerate(encoder.layers):
            if index and index % every == 0:
                mask = knn_union_block_mask(phi_s, eta_s, encoder.dphi, encoder.deta, knn_neighbours(h[0, :hits], k))
            h = layer(h, block_mask=mask, rotary=rotary)
        return h[:, :hits][:, torch.argsort(order)]

    encoder.forward = forward


def apply(model, options):
    """Attach round-3 encoder attention-pattern blocks in `options` to `model` (in place)."""
    options = dict(options or {})
    unknown = set(options) - KNOWN
    if unknown:
        raise ValueError(f'Unknown encoder building blocks: {sorted(unknown)}')
    model.encoder_block_options = options
    if not options:
        return []
    if 'dynamic_knn' in options and 'flex_headwin' in options:
        raise ValueError('dynamic_knn (EdgeGeo) and flex_headwin (FlexGeo) target different encoders.')
    if (
        len(set(options) & {'graph_free', 'dynamic_knn'}) > 1
        or len(set(options) & {'flex_knn', 'flex_headwin'}) > 1
        or len(set(options) & {'graph_free', 'flex_knn'}) > 1
    ):
        raise ValueError('graph_free, dynamic_knn, flex_knn and flex_headwin are separate arms; use one per encoder.')
    if 'dynamic_knn' in options:
        _validate_dynamic_knn(model, options['dynamic_knn'])
    if 'flex_headwin' in options:
        _validate_flex_headwin(model, options['flex_headwin'])
    if 'graph_free' in options:
        _validate_graph_free(model, options['graph_free'])
    if 'flex_knn' in options:
        _validate_flex_knn(model, options['flex_knn'])
    changed = []
    if enabled(options, 'dynamic_knn'):
        _patch_dynamic_knn(model, options['dynamic_knn'])
        changed.append('dynamic kNN neighbourhood')
    if enabled(options, 'flex_headwin'):
        _install_flex_headwin(model, options['flex_headwin'])
        changed.append('flex_headwin')
    if enabled(options, 'graph_free'):
        _patch_graph_free(model, options['graph_free'])
        changed.append(f"graph-free encoder neighbourhood ({options['graph_free']['pattern']})")
    if enabled(options, 'flex_knn'):
        _patch_flex_knn(model, options['flex_knn'])
        changed.append('flex window united with dynamic kNN')
    return changed
