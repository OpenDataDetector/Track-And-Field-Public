"""Block-sparse geometric attention equals dense attention under the same (dphi, deta) cut."""
import math

import pytest
import torch
from ml_tracking.experiments.colliderml import geometric_flex
from ml_tracking.experiments.colliderml.geometric_flex import (
    BLOCK,
    PAD_ETA,
    GeometricFlexEncoder,
    geometric_block_mask,
    geometric_order,
)
from ml_tracking.experiments.colliderml.graph_attention import HIT_COORDINATES
from torch.nn.attention.flex_attention import flex_attention


@pytest.fixture(autouse=True)
def eager_flex(monkeypatch):
    monkeypatch.setattr(geometric_flex, 'compiled_flex', flex_attention)


def hits(n, seed):
    generator = torch.Generator().manual_seed(seed)
    phi = (torch.rand(n, generator=generator) * 2 - 1) * math.pi
    eta = torch.randn(n, generator=generator) * 1.5
    return phi, eta


def dense_cut(phi, eta, dphi, deta):
    d = (phi[:, None] - phi[None]).abs()
    return (torch.minimum(d, 2 * math.pi - d) < dphi) & ((eta[:, None] - eta[None]).abs() < deta)


def test_block_sparse_matches_dense_mask_including_phi_wrap():
    n, dphi, deta = 3 * BLOCK, 0.4, 0.5
    phi, eta = hits(n - 5, 0)
    phi[0], phi[1], eta[1] = math.pi - 0.01, -math.pi + 0.01, eta[0]  # neighbours across the wrap
    order = geometric_order(phi, eta, 8)
    phi = torch.cat([phi[order], phi.new_zeros(5)])
    eta = torch.cat([eta[order], eta.new_full((5,), PAD_ETA)])
    generator = torch.Generator().manual_seed(1)
    q, k, v = (torch.randn(1, 2, n, 8, generator=generator) for _ in range(3))
    sparse = flex_attention(q, k, v, block_mask=geometric_block_mask(phi, eta, dphi, deta))
    mask = dense_cut(phi, eta, dphi, deta)
    real = slice(0, n - 5)
    dense = torch.nn.functional.scaled_dot_product_attention(q[:, :, real], k[:, :, real], v[:, :, real],
                                                             attn_mask=mask[real, real])
    torch.testing.assert_close(sparse[:, :, real], dense, atol=1e-5, rtol=1e-5)
    assert mask[:n - 5, n - 5:].sum() == 0  # padding keys are never inside a cut


class Identity(torch.nn.Module):
    def forward(self, x, **kwargs):
        return x


def test_encoder_sort_and_unsort_round_trip():
    encoder = GeometricFlexEncoder(type('E', (), {'layers': torch.nn.ModuleList()})(), rotary=False)
    phi, eta = hits(200, 2)
    coordinates = torch.stack([torch.ones(200), phi, torch.sinh(eta)], dim=-1)[None]
    x = torch.randn(1, 200, 16)
    token = HIT_COORDINATES.set(coordinates)
    try:
        torch.testing.assert_close(encoder(x), x, atol=0, rtol=0)
    finally:
        HIT_COORDINATES.reset(token)
