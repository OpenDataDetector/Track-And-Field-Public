"""Relative-geometry rotary encodings inside the fused phi-window flash encoder.

Queries and keys of every encoder layer are rotated by angles proportional to each hit's phi and eta
(fixed frequencies; half of each head's pairs per coordinate), so q.k depends on the relative
geometry through cos/sin(f dphi) and cos/sin(f deta) inside the unchanged FlashAttention sliding-window
kernel. No per-pair tensors are stored. This is the cheapest approximation of the edge-aware encoder's
geometry score bias; it has no edge-conditioned values or edge state.
"""
import math

import torch
from hepattn.models.attention import Attention
from torch import nn

from .graph_attention import HIT_COORDINATES, CheckpointLayer

# Integer phi harmonics keep the encoding periodic in phi; eta frequencies span its range to hit spacing.
PHI_FREQUENCIES = (1, 3, 8, 22, 60, 160, 440, 1200)
ETA_FREQUENCIES = tuple(round(10 ** (i * math.log10(300) / 7), 3) for i in range(8))


def rotary_angles(coordinates):
    """Per-hit rotation angles [hits, pairs] from cached (r, phi, z) (half phi, half eta pairs)."""
    r, phi, z = coordinates[0].float().unbind(-1)
    eta = torch.asinh(z / r.clamp_min(1e-8))
    phi_part = phi[:, None] * phi.new_tensor(PHI_FREQUENCIES)
    eta_part = eta[:, None] * eta.new_tensor(ETA_FREQUENCIES)
    return torch.cat([phi_part, eta_part], dim=-1)


def rotate(x, cos, sin):
    """Rotate adjacent pairs of the last axis; x [batch, seq, heads, head_dim], cos/sin [seq, head_dim/2]."""
    x1, x2 = x.float()[..., 0::2], x.float()[..., 1::2]
    cos, sin = cos[None, :, None], sin[None, :, None]
    return torch.stack((x1 * cos - x2 * sin, x1 * sin + x2 * cos), dim=-1).flatten(-2).to(x.dtype)


class RotaryFlashAttention(Attention):
    @classmethod
    def from_upstream(cls, original):
        """Same object, parameters, backend and window; only forward changes."""
        original.__class__ = cls
        return original

    def forward(self, q, kv=None, rotary=None, initial_values=None, kv_mask=None, attn_mask=None, **kwargs):
        if self.attn_type != 'flash' or kv is not None or kv_mask is not None or attn_mask is not None:
            raise ValueError('Rotary geometry supports unmasked flash self-attention only.')
        if rotary is None:
            raise ValueError('Rotary geometry requires per-token angles.')
        q, k, v = self._prepare_qkv(q, None, initial_values)
        cos, sin = rotary
        if cos.shape[-1] * 2 != q.shape[-1] or cos.shape[0] != q.shape[1]:
            raise ValueError('Rotary angles do not match the head width or sequence.')
        out = self.attn(rotate(q, cos, sin), rotate(k, cos, sin), v, window_size=self.window_size)
        return self.out_proj(self.recombine_heads(out))


class RotaryWindowEncoder(nn.Module):
    """Wraps the paper's phi-window flash Encoder; supplies angles in its sorted, wrapped token order."""
    relative_geometry = True  # GraphAwareMaskFormer / GraphAwareHitFilter then provide HIT_COORDINATES

    def __init__(self, encoder):
        super().__init__()
        if encoder.attn_type != 'flash' or not encoder.window_size:
            raise ValueError('Rotary geometry wraps the flash sliding-window encoder.')
        self.encoder = encoder
        self.attn_type = encoder.attn_type
        for wrapped in encoder.layers:
            layer = wrapped.layer if isinstance(wrapped, CheckpointLayer) else wrapped
            if layer.attn.fn.head_dim != 2 * (len(PHI_FREQUENCIES) + len(ETA_FREQUENCIES)):
                raise ValueError('Head width must equal twice the number of rotary frequencies.')
            layer.attn.fn = RotaryFlashAttention.from_upstream(layer.attn.fn)

    def forward(self, x, x_sort_value=None, kv_mask=None, **kwargs):
        coordinates = HIT_COORDINATES.get()
        if coordinates is None or coordinates.shape[1] != x.shape[1] or x.shape[0] != 1:
            raise ValueError('Rotary geometry requires one event with matching hit coordinates.')
        angles = rotary_angles(coordinates)
        if x_sort_value is not None:  # the Encoder sorts tokens by this value before its layers
            angles = angles[torch.argsort(x_sort_value[0])]
        if self.encoder.window_wrap:  # and replicates window/2 tokens at each end
            half = self.encoder.window_size // 2
            angles = torch.cat([angles[-half:], angles, angles[:half]])
        rotary = (angles.cos(), angles.sin())
        return self.encoder(x, x_sort_value=x_sort_value, kv_mask=kv_mask, rotary=rotary, **kwargs)
