"""Kernel-level cost of a block-sparse geometric neighbourhood (FlexAttention) vs the flash phi window.

Hits of one cached event are sorted by (eta band, phi). Blocks of 128 sorted hits get a bounding box in
(phi, eta); a key block is active for a query block when the boxes are within (dphi, deta), with the
element-level cut |dphi| < dphi, |deta| < deta applied by mask_mod. Reports forward+backward time of one
attention call (8 heads x 32, bf16) and the mean number of attended keys per query.

Usage: python -m ml_tracking.experiments.colliderml.pilot.diagnostics.flex_bench --cache <cache.json> --out <json>
"""
import argparse
import json
import math
import time
from pathlib import Path

import torch
from torch.nn.attention.flex_attention import BlockMask, flex_attention

BLOCK = 128


def geometric_order(phi, eta, bands):
    band = ((eta + 4.0) / 8.0 * bands).clamp(0, bands - 1).long()
    return torch.argsort(band * 16.0 + (phi + math.pi) / (2 * math.pi) * 8.0)


def geometric_block_mask(phi, eta, dphi, deta):
    """phi, eta already in sorted order and padded to whole blocks (padding eta = 1e3 never matches)."""
    n = phi.shape[0]
    if n % BLOCK:
        raise ValueError('Pad the sequence to whole blocks.')
    blocks = n // BLOCK
    phi_b, eta_b = phi.view(blocks, BLOCK), eta.clamp(-10, 10).view(blocks, BLOCK)
    # Block phi extent as a centre and half-width on the circle (blocks are narrow in phi after sorting).
    centre = torch.atan2(phi_b.sin().mean(1), phi_b.cos().mean(1))
    half = (torch.remainder(phi_b - centre[:, None] + math.pi, 2 * math.pi) - math.pi).abs().amax(1)
    eta_lo, eta_hi = eta_b.amin(1), eta_b.amax(1)
    dcentre = (torch.remainder(centre[:, None] - centre[None] + math.pi, 2 * math.pi) - math.pi).abs()
    near_phi = dcentre <= half[:, None] + half[None] + dphi
    near_eta = (eta_lo[:, None] <= eta_hi[None] + deta) & (eta_lo[None] <= eta_hi[:, None] + deta)
    active = near_phi & near_eta
    counts = active.sum(1).int()
    indices = torch.argsort((~active).int(), dim=1, stable=True).int()

    def mask_mod(b, h, q, k):
        d = (phi[q] - phi[k]).abs()
        d = torch.minimum(d, 2 * math.pi - d)  # periodic phi distance
        return (d < dphi) & ((eta[q] - eta[k]).abs() < deta)

    mask = BlockMask.from_kv_blocks(counts[None, None], indices[None, None], BLOCK_SIZE=BLOCK, mask_mod=mask_mod,
                                    seq_lengths=(n, n))
    keys = float(active.sum()) * BLOCK / blocks
    return mask, keys


def timed(function, repeats=3):
    function()
    torch.cuda.synchronize()
    best = float('inf')
    for _ in range(repeats):
        tick = time.monotonic()
        function()
        torch.cuda.synchronize()
        best = min(best, time.monotonic() - tick)
    return round(best, 4)


def main():
    from flash_attn import flash_attn_func
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache', type=Path, nargs='+', required=True)
    parser.add_argument('--dphi', type=float, nargs='+', default=[0.05, 0.15])
    parser.add_argument('--deta', type=float, default=0.1)
    parser.add_argument('--bands', type=int, default=32)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    compiled = torch.compile(flex_attention, dynamic=False)
    rows = []
    for cache in args.cache:
        entry = json.loads(cache.read_text())['splits']['validation'][0]
        inputs, _ = torch.load(entry['path'], weights_only=True, mmap=True)
        r, phi, z = (inputs[f'sihit_{f}'][0].float().cuda() for f in ('r', 'phi', 'z'))
        eta = torch.asinh(z / r.clamp_min(1e-8))
        order = geometric_order(phi, eta, args.bands)
        hits = phi.shape[0]
        pad = -hits % BLOCK
        phi = torch.cat([phi[order], phi.new_zeros(pad)]).contiguous()
        eta = torch.cat([eta[order], eta.new_full((pad,), 1e3)]).contiguous()
        n = phi.shape[0]
        q, k, v = (torch.randn(1, 8, n, 32, device='cuda', dtype=torch.bfloat16, requires_grad=True) for _ in range(3))
        row = {'cache': str(cache), 'hits': hits, 'padded': n}

        def flash(q=q, k=k, v=v):
            out = flash_attn_func(*(t.transpose(1, 2) for t in (q, k, v)), window_size=(256, 256))
            out.float().sum().backward()
        row['flash_window512'] = {'fwd_bwd_seconds': timed(flash), 'keys_per_query': 513}
        for dphi in args.dphi:
            tick = time.monotonic()
            mask, keys = geometric_block_mask(phi, eta, dphi, args.deta)
            torch.cuda.synchronize()
            build = time.monotonic() - tick

            def flex(mask=mask, q=q, k=k, v=v):
                compiled(q, k, v, block_mask=mask).float().sum().backward()
            row[f'flex_dphi{dphi}_deta{args.deta}'] = {'fwd_bwd_seconds': timed(flex), 'block_keys_per_query': round(keys),
                                                         'mask_build_seconds': round(build, 3)}
        print(json.dumps(row), flush=True)
        rows.append(row)
    args.out.write_text(json.dumps({'device': torch.cuda.get_device_name(), 'rows': rows}, indent=2) + '\n')


if __name__ == '__main__':
    main()
