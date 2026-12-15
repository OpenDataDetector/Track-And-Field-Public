import pytest
import torch
from ml_tracking.experiments.colliderml.native_attention import chunked_native_sdpa
from torch.nn.functional import scaled_dot_product_attention


def test_strided_mask_chunking_preserves_forward_and_all_input_gradients():
    torch.manual_seed(47)
    q = torch.randn(1, 2, 21, 4, dtype=torch.float64, requires_grad=True)
    k = torch.randn(1, 2, 7, 4, dtype=torch.float64, requires_grad=True)
    v = torch.randn(1, 2, 7, 4, dtype=torch.float64, requires_grad=True)
    mask = (torch.rand(1, 1, 7, 21) > 0.3).transpose(-1, -2)
    mask[..., 3, :] = False
    expected = scaled_dot_product_attention(q, k, v, attn_mask=mask)
    actual = chunked_native_sdpa(q, k, v, attn_mask=mask, chunk_rows=5)
    torch.testing.assert_close(actual, expected, atol=1e-12, rtol=1e-10)
    weights = torch.randn_like(actual)
    reference_grads = torch.autograd.grad((expected * weights).sum(), (q, k, v))
    actual_grads = torch.autograd.grad((actual * weights).sum(), (q, k, v))
    for left, right in zip(reference_grads, actual_grads, strict=True):
        torch.testing.assert_close(left, right, atol=1e-12, rtol=1e-10)


def test_contiguous_path_stays_native_and_unsupported_chunking_fails():
    q = torch.randn(1, 2, 9, 4)
    k = v = torch.randn(1, 2, 5, 4)
    mask = torch.ones(1, 1, 5, 9, dtype=torch.bool).transpose(-1, -2)
    contiguous = mask.contiguous()
    torch.testing.assert_close(
        chunked_native_sdpa(q, k, v, contiguous, chunk_rows=2),
        scaled_dot_product_attention(q, k, v, contiguous),
        rtol=0,
        atol=0,
    )
    with pytest.raises(ValueError, match="zero-dropout"):
        chunked_native_sdpa(q, k, v, mask, chunk_rows=2, dropout_p=0.1)
