"""LSH attention block of the HEPTv2-inspired PU0 emulation with LSH attention (row `lsh`, runs lsh_a_s1001 to s1005).

Ported from the private tree that trained the released checkpoints: the tree of code.maskformer.pu0.wave3 plus the
LSH block in its encoder_blocks.py (runs/ablation-appendix/code-lsh, pre-registered as DEVIATIONS entry 26). The
functions below are that code; only the imports and the guard against the flex_headwin mask (`_head_windows` here)
are adapted to this package. No code record of that tree is in the model release.

  lsh:          {"block": 1024, "or_hashes": 3, "num_regions": 100, "region_length": 10240}
                FlexGeo: the geometric box is replaced by HEPTv2's OR-AND E2LSH serialisation in (eta, phi), ported
                from HEPTv2 (commit 4ba3157c) heptv2/model/attention.py HEPTAttention.forward,
                heptv2/utils/hash_utils.py (E2LSH, get_regions) and heptv2/data/preprocess.py
                (_quantile_partition_from_sorted_with_total, match_fixed_region_bins). Per layer, per OR table c and
                per head h: o_i = alpha[h, :, c] . (eta_i, phi_i) (alpha ~ N(0, 1), fixed at build as upstream's
                requires_grad=False E2LSH parameters) shifted by the AND part, the hit's quantile region in eta and
                in phi (region sizes ceil(region_length / R_eta), ceil(region_length / R_phi); R_eta * R_phi =
                num_regions with a random aspect per (c, h), get_regions; one draw per model, as upstream). Hits
                are sorted by o (pads last), cut into contiguous blocks of `block`, attend within their block
                (flex_attention with return_lse), unsorted, and the OR tables combine by softmax over the per-table
                log-sum-exp (upstream qkv_res / combine). phi enters linearly in [-pi, pi) as upstream: no wrap.
                The draws use their own generator seeded from the model's block seed, so the global RNG, the
                parameters and their initial values equal the FlexGeo model's; alpha and regions are buffers
                (encoder.lsh_alpha, encoder.lsh_regions, saved in checkpoints), so inference is deterministic. The
                rotary (phi, eta) q/k encodings stay.

The block does not combine with the other encoder attention-pattern blocks (pu0.encoder_blocks).
"""

import torch

from .encoder_blocks import _attention, enabled

KNOWN = {'lsh'}
LSH_SEED_OFFSET = 20261127  # the hash generator's seed = block seed + this; the global RNG is not touched
LSH_DEFAULTS = {'block': 1024, 'or_hashes': 3, 'num_regions': 100, 'region_length': 10240}


def lsh_regions(num_regions, or_hashes, heads, generator, and_hashes=2):
    """upstream hash_utils.get_regions with an explicit generator: [or_hashes, and_hashes, heads] region counts
    (product num_regions per (c, h), random aspect, rounded to thirds)."""
    lb = 2.0
    ub = 2 * num_regions ** (1 / and_hashes) - lb
    regions = torch.rand(or_hashes * heads, and_hashes, generator=generator) * (ub - lb) + lb
    regions = (num_regions / regions.prod(dim=1, keepdim=True)) ** (1 / and_hashes) * regions
    regions = torch.round(regions * 3) / 3
    return regions.view(heads, or_hashes, and_hashes).permute(1, 2, 0).contiguous()  # "(h c) a -> c a h"


def lsh_order(eta, phi, alpha, regions, region_length):
    """Per (OR table, head) sort order of the hits [or_hashes, heads, hits] (upstream HEPTAttention.forward with
    get_geo_shift_single and match_fixed_region_bins). alpha [heads, 2, or_hashes], regions [or_hashes, 2, heads]."""
    coords = torch.stack([eta, phi], dim=-1).float()
    hashed = torch.einsum('nd,hdc->chn', coords, alpha.float())
    shift = hashed.amax(-1, keepdim=True) - hashed.amin(-1, keepdim=True)
    rank_eta = torch.argsort(torch.argsort(eta, stable=True), stable=True).float()
    rank_phi = torch.argsort(torch.argsort(phi, stable=True), stable=True).float()
    r_eta, r_phi = regions[:, 0].float(), regions[:, 1].float()  # [or_hashes, heads]
    region_eta = torch.div(rank_eta, torch.ceil(region_length / r_eta)[..., None], rounding_mode='floor') + 1
    region_phi = torch.div(rank_phi, torch.ceil(region_length / r_phi)[..., None], rounding_mode='floor') + 1
    key = hashed + region_eta * shift + region_phi * shift * (torch.ceil(r_eta)[..., None] + 1)
    return torch.argsort(key, dim=-1)


class LSHBlocks:
    """One layer's serialisation: perm [or_hashes, heads, hits] (sorted position -> hit), padded length, BlockMask."""

    def __init__(self, perm, block, length, mask):
        self.perm, self.block, self.length, self.mask = perm, int(block), int(length), mask

    def attend(self, q, k, v):
        """q, k, v [1, heads, hits, dim] (original hit order) -> [1, heads, hits, dim]."""
        from .. import geometric_flex

        c, h, n = self.perm.shape
        d, pad = q.shape[-1], self.length - n
        tail = torch.arange(n, self.length, device=q.device).expand(c, h, pad)
        index = torch.cat([self.perm, tail], dim=-1)[..., None].expand(c, h, self.length, d)

        def blocks(t):
            t = torch.cat([t[0], t.new_zeros(h, pad, d)], dim=1)
            return t[None].expand(c, h, self.length, d).gather(2, index).reshape(c * h, -1, self.block, d)

        out, lse = geometric_flex.compiled_flex(blocks(q), blocks(k), blocks(v), block_mask=self.mask, return_lse=True)
        out, lse = out.reshape(c, h, self.length, d), lse.reshape(c, h, self.length)
        inverse = torch.argsort(self.perm, dim=-1)
        out = out.gather(2, inverse[..., None].expand(c, h, n, d))
        weights = torch.softmax(lse.gather(2, inverse).float(), dim=0)
        return (out.float() * weights[..., None]).sum(0).to(q.dtype)[None]


def lsh_block_mask(hits, block, length, device):
    """Within-block attention over [or_hashes * heads, blocks, block, block]: keys at sorted positions >= hits (pads)
    are masked except a pad's own position, so a whole pad block stays finite."""
    from torch.nn.attention.flex_attention import create_block_mask

    real = torch.tensor(hits, device=device)

    def mask_mod(b, h, q, k):
        return (h * block + k < real) | (q == k)

    return create_block_mask(mask_mod, B=None, H=length // block, Q_LEN=block, KV_LEN=block, device=device)


def _validate_lsh(model, block):
    from ..geometric_flex import BLOCK, GeometricFlexEncoder

    encoder = model.encoder
    if not isinstance(encoder, GeometricFlexEncoder):
        raise ValueError('lsh needs the geometric flex encoder (repair.geometric_flex).')
    unknown = set(block) - set(LSH_DEFAULTS) - {'enabled'}
    if unknown:
        raise ValueError(f'Unknown lsh keys: {sorted(unknown)}')
    options = {**LSH_DEFAULTS, **{k: v for k, v in block.items() if k != 'enabled'}}
    size, tables = int(options['block']), int(options['or_hashes'])
    if (
        size < BLOCK
        or size % BLOCK
        or tables < 1
        or float(options['num_regions']) < 1
        or int(options['region_length']) < 1
    ):
        raise ValueError(
            f'lsh needs block a positive multiple of {BLOCK}, or_hashes >= 1, num_regions >= 1 and region_length >= 1.'
        )
    return encoder, options


def _lsh_attention(attention):
    from ..geometric_flex import rotate_heads_first

    def forward(q, kv=None, block_mask=None, rotary=None, initial_values=None, kv_mask=None, **kwargs):
        if kv is not None or kv_mask is not None or not isinstance(block_mask, LSHBlocks):
            raise ValueError('LSH attention is unmasked self-attention with an LSH serialisation.')
        q, k, v = attention._prepare_qkv(q, None, initial_values)
        if attention.attn_type in ('flash', 'flash-varlen'):  # B S H D -> B H S D
            q, k, v = (t.transpose(1, 2) for t in (q, k, v))
        if rotary is not None:
            q, k = rotate_heads_first(q, *rotary), rotate_heads_first(k, *rotary)
        out = block_mask.attend(q, k, v)
        return attention.out_proj(out.transpose(1, 2).flatten(-2))

    return forward


def _patch_lsh(model, block):
    """GeometricFlexEncoder.forward in hit order with a per-layer, per-head LSH block serialisation."""
    from ..geometric_flex import padded_length
    from ..graph_attention import HIT_COORDINATES
    from ..rotary_window import rotary_angles

    encoder, options = _validate_lsh(model, block)
    size, tables = int(options['block']), int(options['or_hashes'])
    num_regions, region_length = float(options['num_regions']), int(options['region_length'])
    heads = _attention(encoder.layers[0]).num_heads
    generator = torch.Generator().manual_seed(int(getattr(model, 'block_seed', 0)) + LSH_SEED_OFFSET)
    alpha = torch.stack([torch.randn(heads, 2, tables, generator=generator) for _ in encoder.layers])
    encoder.register_buffer('lsh_alpha', alpha)
    encoder.register_buffer('lsh_regions', lsh_regions(num_regions, tables, heads, generator))
    for layer in encoder.layers:
        fn = _attention(layer)
        fn.forward = _lsh_attention(fn)
    # one compiled flex_attention variant per number of blocks; raised as for flex_knn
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
            raise ValueError('LSH attention requires one unpadded event with hit coordinates.')
        if getattr(encoder, '_inference_mask', None) is not None or getattr(encoder, '_head_windows', False):
            raise ValueError('lsh does not support an overridden inference mask or flex_headwin.')
        r, phi, z = coordinates[0].float().unbind(-1)
        eta = torch.asinh(z / r.clamp_min(1e-8))
        hits = x.shape[1]
        length = -(-padded_length(hits) // size) * size
        mask = lsh_block_mask(hits, size, length, x.device)
        rotary = None
        if encoder.rotary:
            angles = rotary_angles(coordinates)
            rotary = (angles.cos(), angles.sin())
        with torch.no_grad():
            orders = [
                lsh_order(eta, phi, encoder.lsh_alpha[index], encoder.lsh_regions, region_length)
                for index in range(len(encoder.layers))
            ]
        h = x
        for layer, order in zip(encoder.layers, orders, strict=True):
            h = layer(h, block_mask=LSHBlocks(order, size, length, mask), rotary=rotary)
        return h

    encoder.forward = forward
    return options


def apply(model, options, other_encoder_blocks=()):
    """Attach the lsh block of `options` to `model` (in place); `other_encoder_blocks` are the plan's keys of
    pu0.encoder_blocks, which lsh does not combine with."""
    options = dict(options or {})
    unknown = set(options) - KNOWN
    if unknown:
        raise ValueError(f'Unknown LSH building blocks: {sorted(unknown)}')
    if not options:
        return []
    if other_encoder_blocks:
        raise ValueError('lsh replaces the FlexGeo neighbourhood; it does not combine with other encoder blocks.')
    _validate_lsh(model, options['lsh'])
    if not enabled(options, 'lsh'):
        return []
    settings = _patch_lsh(model, options['lsh'])
    return [f'LSH block neighbourhood ({settings})']
