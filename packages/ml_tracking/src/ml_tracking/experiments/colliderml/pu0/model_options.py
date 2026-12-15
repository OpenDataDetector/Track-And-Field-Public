"""The two MaskFormer options of the PU0 study that the PU200 code does not have (plan key `maskformer`).

  edge_features: false   no_edge_features (GraphMF): the relational encoder gets zero relative edge geometry (the
                         5-D input of its per-layer geometry projections) on the same graph, with the same
                         attention pattern and the same parameters.
  mask_attention: false  no_mask_attention: decoder cross-attention is not restricted to the previous layer's
                         predicted mask (queries attend to every hit); parameters and losses unchanged.

The other `maskformer` options (bidirectional_ca, loss_weights) stay with maskformer_options.apply. In the training
code both options lived in maskformer_options.py and relational_encoder.py; here they are set on the built model
(a RelationalEncoder subclass assigned to the encoder instance, and the decoder's own mask_attention attribute), so
those two files stay those of the PU200 trackers. Neither option draws random numbers or adds parameters.
"""

from functools import partial

import torch
from torch.utils.checkpoint import checkpoint

from ..graph_attention import GRAPH, HIT_COORDINATES, attention_edges
from ..relational_encoder import RelationalEncoder, relative_edge_features

KNOWN = frozenset({'edge_features', 'mask_attention'})


class ZeroGeometryRelationalEncoder(RelationalEncoder):
    """RelationalEncoder whose relative edge geometry is zero (edge_features false); forward otherwise unchanged."""

    edge_features = False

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
            geometry = (
                relative_edge_features(coordinates, edges)
                if self.edge_features
                else x.new_zeros((edges.shape[1], 5), dtype=torch.float32)
            )
        state = x.new_zeros((edges.shape[1], self.edge_dim))

        for index in range(len(self.layers)):
            block = partial(self.block, index, geometry=geometry)
            if self.checkpoint_layers and self.training and torch.is_grad_enabled():
                x, state = checkpoint(block, x, state, edges, use_reentrant=False)
            else:
                x, state = block(x, state, edges)
        return x


def split(options):
    """(options for maskformer_options.apply, options for this module)."""
    options = dict(options or {})
    return {k: v for k, v in options.items() if k not in KNOWN}, {k: v for k, v in options.items() if k in KNOWN}


def apply(model, options):
    """Set the options in `options` (keys of KNOWN) on `model`; returns a list of what changed."""
    changed = []
    if 'edge_features' in options:
        if not isinstance(options['edge_features'], bool):
            raise ValueError('maskformer.edge_features must be boolean.')
        encoder = getattr(model, 'encoder', None)
        if not isinstance(encoder, RelationalEncoder) or not encoder.relative_geometry:
            raise ValueError('maskformer.edge_features requires a RelationalEncoder with relative_geometry=True.')
        if not options['edge_features']:
            encoder.__class__ = ZeroGeometryRelationalEncoder
            changed.append('relational encoder without relative edge geometry features')
    if 'mask_attention' in options:
        if not isinstance(options['mask_attention'], bool):
            raise ValueError('maskformer.mask_attention must be boolean.')
        decoder = getattr(model, 'decoder', None)
        if decoder is None or not hasattr(decoder, 'mask_attention') or getattr(decoder, 'local_strided_attn', False):
            raise ValueError('maskformer.mask_attention requires a MaskFormerDecoder without local_strided_attn.')
        decoder.mask_attention = options['mask_attention']
        if not options['mask_attention']:
            changed.append('decoder cross-attention without predicted attention masks')
    return changed
