"""Opt-in, model-local boundaries for partial inference compilation."""
from functools import partial

import torch


def symbolic_edge_chunks(edges, chunk):
    count = (edges + chunk - 1) // chunk
    if not count:
        return []
    return [(index * chunk, (index + 1) * chunk) for index in range(count - 1)] + [
        ((count - 1) * chunk, edges)
    ]


def mark_edge_shapes(function):
    @torch.compiler.disable
    def wrapped(*args, **kwargs):
        edges = function(*args, **kwargs)
        if edges.ndim != 2 or edges.shape[0] != 2:
            raise ValueError('Expected topology with shape [2, edges].')
        torch._dynamo.mark_dynamic(edges, 1)
        return edges
    return wrapped


def opaque_compiled_call(function):
    """Break outer tracing while retaining the inner function's own compilation."""
    @torch.compiler.disable(recursive=False)
    def wrapped(*args, **kwargs):
        return function(*args, **kwargs)
    return wrapped


def prepare_compilation(model, *, dynamic_edges=True, symbolic_chunks=True, opaque_flex=True,
                        eager_topology=False):
    """Configure an eval model before torch.compile; weights and precision remain unchanged."""
    from . import geometric_flex as geo
    from . import relational_encoder as rel

    if any(module.training for module in model.modules()):
        raise ValueError('Compilation preparation requires all modules in eval mode.')
    for module in model.modules():
        if isinstance(module, rel.RelationalEncoder):
            if dynamic_edges:
                module._inference_topology = mark_edge_shapes(rel.attention_edges)
            elif eager_topology:
                module._inference_topology = torch.compiler.disable(rel.attention_edges)
        if symbolic_chunks and isinstance(module, (rel.EdgeUpdate, rel.RelationalMessages)):
            module._inference_chunks = partial(symbolic_edge_chunks, chunk=rel.EDGE_CHUNK)
        if isinstance(module, geo.GeometricFlexEncoder):
            if eager_topology:
                module._inference_order = torch.compiler.disable(geo.geometric_order)
                # A PU0 head-window encoder (pu0.encoder_blocks flex_headwin) keeps its own per-head mask.
                mask = module._inference_mask if getattr(module, '_head_windows', False) else geo.geometric_block_mask
                module._inference_mask = torch.compiler.disable(mask)
            if opaque_flex:
                module._inference_length = torch.compiler.disable(geo.padded_length)
        if opaque_flex and isinstance(module, geo.GeometricFlexAttention):
            module._inference_flex = opaque_compiled_call(geo.compiled_flex)
    return model
