"""Encoder attention-pattern blocks selected by the plan's `"blocks"` dict.

The only block is `dynamic_knn`, the encoder attention of the GraphMF-kNN PU200 tracker
(checkpoint.maskformer.pl_eg_pu200_dynknn_ft63k84k; ported from the code that trained it). With `"blocks"`
absent, empty, or with `"enabled": false`, no parameter is added, no RNG draw is made and the encoder forward is the
default one. Any other key in `"blocks"` raises, so a plan or checkpoint config is never silently run without it.

  dynamic_knn:  {"k": 16, "every": 2}
                EdgeGeo only (`RelationalEncoder` with `relative_geometry=True` and `persistent_edge_state=False`).
                Layers 0 .. every-1 attend on the module-map 1-hop graph. Before layer i, for every i > 0 with
                i % every == 0, the attention graph is recomputed as the module-map graph united with each hit's `k`
                nearest other hits by cosine similarity of the current hidden state (fp32, normalised, no gradient):
                `topk(k + 1)` of the similarity row with the first entry dropped (the hit itself when it is the unique
                maximum; ties follow torch.topk), as receiver -> neighbour edges. The union goes through the same
                topology function as the module-map graph (`attention_edges`: both directions, self loops,
                duplicates removed), the relative geometry is recomputed on it, and the edge state starts from zero
                at every layer. Layers between refreshes keep the last graph.
"""
from functools import partial
from types import MethodType

import torch
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

KNOWN = {'dynamic_knn'}
DYNAMIC_KNN_KEYS = {'k', 'every', 'enabled'}


def enabled(options, name):
    """True if the plan's `blocks` dict has block `name` and does not set it `"enabled": false`."""
    block = (options or {}).get(name)
    return block is not None and block.get('enabled', True)


def _validate_dynamic_knn(model, block):
    from .relational_encoder import RelationalEncoder
    if not isinstance(block, dict):
        raise ValueError(f'blocks.dynamic_knn must be a dict, got {type(block).__name__}.')
    unknown = set(block) - DYNAMIC_KNN_KEYS
    if unknown:
        raise ValueError(f'Unknown blocks.dynamic_knn keys {sorted(unknown)}; known keys: {sorted(DYNAMIC_KNN_KEYS)}.')
    encoder = model.encoder
    if not isinstance(encoder, RelationalEncoder) or encoder.persistent_edge_state or not encoder.relative_geometry:
        raise ValueError('dynamic_knn needs the EdgeGeo relational encoder with relative geometry and no persistent '
                         'edge state.')
    k, every = int(block.get('k', 16)), int(block.get('every', 2))
    if k < 1 or every < 1:
        raise ValueError('dynamic_knn requires k >= 1 and every >= 1.')
    return encoder, k, every


def _patch_dynamic_knn(model, block):
    from .graph_attention import GRAPH, HIT_COORDINATES, attention_edges
    from .relational_encoder import relative_edge_features
    encoder, k, every = _validate_dynamic_knn(model, block)

    def forward(encoder, x, x_sort_value=None, kv_mask=None, **kwargs):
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

    encoder.forward = MethodType(forward, encoder)


def apply(model, options):
    """Attach the encoder blocks in the plan's `blocks` dict to `model` (in place) after configure_repair.

    Raises ValueError on any key outside KNOWN. Returns the list of what changed ([] for absent or empty `blocks`)."""
    if options is None:
        return []
    if not isinstance(options, dict):
        raise ValueError(f'blocks must be a dict, got {type(options).__name__}.')
    unknown = set(options) - KNOWN
    if unknown:
        raise ValueError(f'Unknown blocks keys {sorted(unknown)}; known keys: {sorted(KNOWN)}.')
    if not options:
        return []
    model.encoder_block_options = dict(options)
    changed = []
    if 'dynamic_knn' in options:
        _validate_dynamic_knn(model, options['dynamic_knn'])
        if enabled(options, 'dynamic_knn'):
            _patch_dynamic_knn(model, options['dynamic_knn'])
            changed.append('dynamic kNN neighbourhood')
    return changed
