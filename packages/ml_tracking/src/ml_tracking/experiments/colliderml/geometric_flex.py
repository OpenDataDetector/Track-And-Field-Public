"""Block-sparse geometric-neighbourhood attention (FlexAttention) with rotary relative geometry.

Replaces the phi-rank window: every hit attends to hits with |dphi| < dphi and |deta| < deta, a field of
fixed angular size whatever the occupancy. Hits are sorted by (eta band, phi) and padded to whole
128-token blocks; a block pair is active when its (phi, eta) bounding boxes are within the cut, and
mask_mod applies the element-level cut. q and k carry phi/eta rotary encodings (rotary_window), which
supplied most of the edge-aware encoder's gain in the PU10 ablation. No per-pair tensors are stored.
"""
import math

import torch
from hepattn.models.attention import Attention
from torch import nn
from torch.nn.attention.flex_attention import BlockMask, flex_attention

from .graph_attention import HIT_COORDINATES, CheckpointLayer
from .rotary_window import ETA_FREQUENCIES, PHI_FREQUENCIES, rotary_angles

BLOCK = 128
PAD_ETA = 1e3  # padding tokens: never inside any eta cut
# dynamic=True fails to lower with a BlockMask here (torch 2.9, "unbacked_bindings"), so compile static shapes
# and pad each event to a bucketed length (about 12.5% steps): a pileup level then needs a few compiles.
compiled_flex = torch.compile(flex_attention, dynamic=False)
torch._dynamo.config.cache_size_limit = max(torch._dynamo.config.cache_size_limit, 64)


def padded_length(hits):
    """Next multiple of max(BLOCK, 2**(floor(log2(hits)) - 3)) at or above hits."""
    step = max(BLOCK, 2 ** max(int(math.log2(max(hits, 1))) - 3, 0))
    return -(-hits // step) * step


def geometric_order(phi, eta, bands):
    band = ((eta + 4.0) / 8.0 * bands).clamp(0, bands - 1).long()
    return torch.argsort(band * 16.0 + (phi + math.pi) / (2 * math.pi) * 8.0)


def geometric_block_mask(phi, eta, dphi, deta):
    """phi, eta in sorted order, padded to whole blocks (padding eta = PAD_ETA); phi is periodic."""
    n = phi.shape[0]
    if n % BLOCK:
        raise ValueError('Pad the sequence to whole blocks.')
    blocks = n // BLOCK
    phi_b, eta_b = phi.view(blocks, BLOCK), eta.clamp(-10, 10).view(blocks, BLOCK)
    centre = torch.atan2(phi_b.sin().mean(1), phi_b.cos().mean(1))
    half = (torch.remainder(phi_b - centre[:, None] + math.pi, 2 * math.pi) - math.pi).abs().amax(1)
    eta_lo, eta_hi = eta_b.amin(1), eta_b.amax(1)
    dcentre = (torch.remainder(centre[:, None] - centre[None] + math.pi, 2 * math.pi) - math.pi).abs()
    active = (dcentre <= half[:, None] + half[None] + dphi) \
        & (eta_lo[:, None] <= eta_hi[None] + deta) & (eta_lo[None] <= eta_hi[:, None] + deta)
    counts = active.sum(1).int()
    indices = torch.argsort((~active).int(), dim=1, stable=True).int()

    def mask_mod(b, h, q, k):
        d = (phi[q] - phi[k]).abs()
        d = torch.minimum(d, 2 * math.pi - d)
        return (d < dphi) & ((eta[q] - eta[k]).abs() < deta)

    return BlockMask.from_kv_blocks(counts[None, None], indices[None, None], BLOCK_SIZE=BLOCK, mask_mod=mask_mod,
                                    seq_lengths=(n, n))


def rotate_heads_first(x, cos, sin):
    """Rotary rotation for [batch, heads, seq, head_dim]; cos/sin [seq, head_dim/2]."""
    x1, x2 = x.float()[..., 0::2], x.float()[..., 1::2]
    cos, sin = cos[None, None], sin[None, None]
    return torch.stack((x1 * cos - x2 * sin, x1 * sin + x2 * cos), dim=-1).flatten(-2).to(x.dtype)


class GeometricFlexAttention(Attention):
    @classmethod
    def from_upstream(cls, original):
        """Same object and parameters; only forward changes (the upstream window/backend is unused)."""
        original.__class__ = cls
        return original

    def forward(self, q, kv=None, block_mask=None, rotary=None, initial_values=None, kv_mask=None, **kwargs):
        if kv is not None or kv_mask is not None or block_mask is None:
            raise ValueError('Geometric flex attention is unmasked self-attention with a block mask.')
        q, k, v = self._prepare_qkv(q, None, initial_values)
        if self.attn_type in ('flash', 'flash-varlen'):  # B S H D -> B H S D
            q, k, v = (t.transpose(1, 2) for t in (q, k, v))
        if rotary is not None:
            q, k = rotate_heads_first(q, *rotary), rotate_heads_first(k, *rotary)
        out = getattr(self, '_inference_flex', compiled_flex)(q, k, v, block_mask=block_mask)
        return self.out_proj(out.transpose(1, 2).flatten(-2))


class GeometricFlexEncoder(nn.Module):
    """Runs an upstream Encoder's layers over the geometric neighbourhood instead of its phi window."""
    relative_geometry = True  # the model forward provides HIT_COORDINATES

    def __init__(self, encoder, dphi=0.05, deta=0.1, bands=32, rotary=True):
        super().__init__()
        if min(dphi, deta) <= 0 or int(bands) != bands or bands < 1:
            raise ValueError('Require positive cuts and a positive integer number of eta bands.')
        self.layers, self.attn_type = encoder.layers, 'flex'
        self.dphi, self.deta, self.bands, self.rotary = float(dphi), float(deta), int(bands), bool(rotary)
        for wrapped in self.layers:
            layer = wrapped.layer if isinstance(wrapped, CheckpointLayer) else wrapped
            if rotary and layer.attn.fn.head_dim != 2 * (len(PHI_FREQUENCIES) + len(ETA_FREQUENCIES)):
                raise ValueError('Head width must equal twice the number of rotary frequencies.')
            layer.attn.fn = GeometricFlexAttention.from_upstream(layer.attn.fn)

    def forward(self, x, x_sort_value=None, kv_mask=None, **kwargs):
        coordinates = HIT_COORDINATES.get()
        if x.shape[0] != 1 or coordinates is None or coordinates.shape[1] != x.shape[1] or \
                (kv_mask is not None and not bool(kv_mask.all())):
            raise ValueError('Geometric flex attention requires one unpadded event with hit coordinates.')
        r, phi, z = coordinates[0].float().unbind(-1)
        eta = torch.asinh(z / r.clamp_min(1e-8))
        order = getattr(self, '_inference_order', geometric_order)(phi, eta, self.bands)
        hits = x.shape[1]
        pad = getattr(self, '_inference_length', padded_length)(hits) - hits
        phi_s = torch.cat([phi[order], phi.new_zeros(pad)]).contiguous()
        eta_s = torch.cat([eta[order], eta.new_full((pad,), PAD_ETA)]).contiguous()
        mask = getattr(self, '_inference_mask', geometric_block_mask)(phi_s, eta_s, self.dphi, self.deta)
        rotary = None
        if self.rotary:
            angles = rotary_angles(coordinates[:, order])
            angles = torch.cat([angles, angles.new_zeros(pad, angles.shape[1])])
            rotary = (angles.cos(), angles.sin())
        h = torch.cat([x[:, order], x.new_zeros(1, pad, x.shape[2])], dim=1)
        for layer in self.layers:
            h = layer(h, block_mask=mask, rotary=rotary)
        return h[:, :hits][:, torch.argsort(order)]
