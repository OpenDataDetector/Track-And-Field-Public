"""CPU tests of blocks.lsh: HEPTv2's OR-AND E2LSH block neighbourhood on the FlexGeo encoder (pu0.lsh_blocks).

Ported from the unit tests of the private tree that trained the LSH runs (test_lsh_hept.py of code-lsh); only the
imports changed.
"""

import math

import pytest
import torch
from ml_tracking.experiments.colliderml.pilot.train.lightning_fresh import build_tracker
from ml_tracking.experiments.colliderml.pu0 import building_blocks, lsh_blocks
from test_pu0_building_blocks import event, total  # same directory (pytest prepend import mode)
from test_pu0_encoder_blocks_r3 import eager_flex, edgegeo_config, flexgeo_config  # noqa: F401

LSH = {'lsh': {'block': 128, 'or_hashes': 3}}
INFONCE = {'infonce': {'dim': 32, 'negatives': 256, 'form': 'paper', 'tau': 0.07, 'weight': 3.17}}


def logits(outputs):
    return outputs['final']['flow_sihit_assignment']['flow_sihit_logit']


def hits(n, seed):
    generator = torch.Generator().manual_seed(seed)
    phi = (torch.rand(n, generator=generator) * 2 - 1) * math.pi
    eta = torch.randn(n, generator=generator) * 1.5
    return eta, phi


def serialisation(n, block, tables, heads=2, seed=0, region_length=1024, num_regions=100):
    generator = torch.Generator().manual_seed(seed)
    eta, phi = hits(n, seed)
    alpha = torch.randn(heads, 2, tables, generator=generator)
    regions = lsh_blocks.lsh_regions(num_regions, tables, heads, generator)
    perm = lsh_blocks.lsh_order(eta, phi, alpha, regions, region_length)
    length = -(-n // block) * block
    return eta, phi, lsh_blocks.LSHBlocks(perm, block, length, lsh_blocks.lsh_block_mask(n, block, length, 'cpu'))


def reference(q, k, v, perm, block):
    """Loop form of HEPT's within-bucket attention and OR combination (real hits only, pads never attended)."""
    tables, heads, n = perm.shape
    out = torch.zeros_like(q[0])
    for h in range(heads):
        outs, lses = [], []
        for c in range(tables):
            o, lse = torch.zeros(n, q.shape[-1]), torch.zeros(n)
            for start in range(0, n, block):
                members = perm[c, h, start : start + block]
                s = q[0, h, members] @ k[0, h, members].T / math.sqrt(q.shape[-1])
                o[members] = torch.softmax(s, -1) @ v[0, h, members]
                lse[members] = torch.logsumexp(s, -1)
            outs.append(o)
            lses.append(lse)
        weights = torch.softmax(torch.stack(lses), 0)
        out[h] = (torch.stack(outs) * weights[..., None]).sum(0)
    return out[None]


def test_regions_match_upstream_form():
    regions = lsh_blocks.lsh_regions(100, 3, 8, torch.Generator().manual_seed(1))
    assert regions.shape == (3, 2, 8)
    assert torch.allclose(regions * 3, torch.round(regions * 3))  # thirds, as upstream
    assert ((regions.prod(1) - 100).abs() < 8).all()  # product num_regions up to the rounding


def test_permutations_are_permutations_and_inverse():
    _, _, blocks = serialisation(1000, 128, 3)
    perm = blocks.perm
    assert perm.shape == (3, 2, 1000)
    assert torch.equal(perm.sort(-1).values, torch.arange(1000).expand(3, 2, 1000))
    inverse = torch.argsort(perm, -1)
    assert torch.equal(perm.gather(-1, inverse), torch.arange(1000).expand(3, 2, 1000))
    # independent orders per head and per OR table
    assert not torch.equal(perm[0, 0], perm[0, 1]) and not torch.equal(perm[0, 0], perm[1, 0])


def test_hash_locality():
    eta, phi, blocks = serialisation(4000, 128, 3, region_length=4096)
    perm = blocks.perm[:, :, :3968].reshape(3, 2, -1, 128)
    e, p = eta[perm], phi[perm]
    within = ((e[..., :, None] - e[..., None, :]) ** 2 + (p[..., :, None] - p[..., None, :]) ** 2).sqrt().mean()
    overall = ((eta[:, None] - eta[None]) ** 2 + (phi[:, None] - phi[None]) ** 2).sqrt().mean()
    assert within < 0.5 * overall, (float(within), float(overall))
    # AND part: the sorted order is lexicographic in (phi region, eta region), then by the projection
    generator = torch.Generator().manual_seed(0)
    alpha = torch.randn(2, 2, 3, generator=generator)
    regions = lsh_blocks.lsh_regions(100, 3, 2, generator)
    for c in range(3):
        for h in range(2):
            size_eta = math.ceil(4096 / float(regions[c, 0, h]))
            size_phi = math.ceil(4096 / float(regions[c, 1, h]))
            region_eta = torch.argsort(torch.argsort(eta, stable=True)) // size_eta
            region_phi = torch.argsort(torch.argsort(phi, stable=True)) // size_phi
            order = blocks.perm[c, h]
            cell = (region_phi * 1000 + region_eta)[order]
            assert bool((cell[1:] >= cell[:-1]).all())
            projection = (alpha[h, 0, c] * eta + alpha[h, 1, c] * phi)[order]
            same = cell[1:] == cell[:-1]
            # fp32 keys of size ~S * cells: ties within about 1e-3 may swap (as upstream)
            assert bool((projection[1:][same] >= projection[:-1][same] - 1e-3).all())


@pytest.mark.parametrize('n,block,tables', [(300, 128, 1), (300, 128, 3), (1000, 256, 3), (1000, 128, 2)])
def test_attend_equals_loop_reference(n, block, tables):
    _, _, blocks = serialisation(n, block, tables)
    generator = torch.Generator().manual_seed(3)
    q, k, v = (torch.randn(1, 2, n, 8, generator=generator) for _ in range(3))
    torch.testing.assert_close(blocks.attend(q, k, v), reference(q, k, v, blocks.perm, block), atol=2e-5, rtol=2e-5)


@pytest.mark.parametrize('tables', [1, 3])
def test_block_at_least_hits_equals_dense_attention(tables):
    n = 500
    _, _, blocks = serialisation(n, 512, tables)
    generator = torch.Generator().manual_seed(4)
    q, k, v = (torch.randn(1, 2, n, 8, generator=generator) for _ in range(3))
    dense = torch.nn.functional.scaled_dot_product_attention(q, k, v)
    torch.testing.assert_close(blocks.attend(q, k, v), dense, atol=2e-5, rtol=2e-5)


def test_absent_key_leaves_flexgeo_unchanged():
    control = build_tracker(flexgeo_config(blocks=INFONCE)).eval()
    assert 'forward' not in control.encoder.__dict__ and not hasattr(control.encoder, 'lsh_alpha')
    assert not any('lsh' in name for name in control.state_dict())


def test_lsh_forward_backward_parameters_rng_and_determinism():
    inputs, targets = event(0)
    torch.manual_seed(5)
    control = build_tracker(flexgeo_config(blocks=INFONCE))
    after_control = torch.rand(1)
    torch.manual_seed(5)
    arm = build_tracker(flexgeo_config(blocks={**INFONCE, **LSH}))
    after_arm = torch.rand(1)
    assert torch.equal(after_control, after_arm)  # hashes drawn from their own generator
    assert building_blocks.shared_parameter_sha256(arm) == building_blocks.shared_parameter_sha256(control)
    assert set(arm.state_dict()) - set(control.state_dict()) == {'encoder.lsh_alpha', 'encoder.lsh_regions'}
    assert arm.encoder.lsh_alpha.shape == (2, 8, 2, 3) and arm.encoder.lsh_regions.shape == (3, 2, 8)
    assert not any(p is arm.encoder.lsh_alpha for p in arm.parameters())
    arm.train()
    outputs = arm(inputs)
    loss = total(arm.loss(outputs, targets)[0])
    assert torch.isfinite(loss) and torch.isfinite(logits(outputs)).all()
    control.train()
    assert not torch.equal(logits(outputs), logits(control(inputs)))
    loss.backward()
    for prefix in ('encoder.layers.0.', 'encoder.layers.1.', 'decoder.'):
        grads = [p.grad for n, p in arm.named_parameters() if n.startswith(prefix)]
        assert grads and all(g is not None and torch.isfinite(g).all() for g in grads), prefix
    # eval is deterministic, and the hashes travel with the state dict (another seed's model reproduces it)
    arm.eval()
    with torch.no_grad():
        first, second = logits(arm(inputs)), logits(arm(inputs))
    assert torch.equal(first, second)
    other = build_tracker({**flexgeo_config(blocks={**INFONCE, **LSH}), 'seed': 7}).eval()
    assert not torch.equal(other.encoder.lsh_alpha, arm.encoder.lsh_alpha)
    other.load_state_dict(arm.state_dict(), strict=True)
    with torch.no_grad():
        torch.testing.assert_close(logits(other(inputs)), first, rtol=0, atol=0)


def test_lsh_with_block_at_least_hits_is_dense_flexgeo_attention():
    """One block holding every hit: each layer is dense attention with the rotary encodings, whatever the hashes."""
    inputs, _ = event(1)
    a = build_tracker(flexgeo_config(blocks={'lsh': {'block': 1024, 'or_hashes': 3}})).eval()
    b = build_tracker({**flexgeo_config(blocks={'lsh': {'block': 1024, 'or_hashes': 1}}), 'seed': 9}).eval()
    b.load_state_dict(
        {**a.state_dict(), 'encoder.lsh_alpha': b.encoder.lsh_alpha, 'encoder.lsh_regions': b.encoder.lsh_regions}
    )
    assert inputs['sihit_x'].shape[1] <= 1024
    with torch.no_grad():
        torch.testing.assert_close(logits(a(inputs)), logits(b(inputs)), atol=1e-4, rtol=1e-4)


def test_lsh_validation():
    with pytest.raises(ValueError, match='geometric flex encoder'):
        build_tracker(edgegeo_config(blocks=LSH))
    with pytest.raises(ValueError, match='positive multiple'):
        build_tracker(flexgeo_config(blocks={'lsh': {'block': 100}}))
    with pytest.raises(ValueError, match='Unknown lsh keys'):
        build_tracker(flexgeo_config(blocks={'lsh': {'block': 128, 'and_hashes': 3}}))
    with pytest.raises(ValueError, match='does not combine'):
        build_tracker(flexgeo_config(blocks={**LSH, 'flex_knn': {'k': 4, 'every': 2}}))
