"""Bound transposed-mask attention memory without materializing a new mask layout."""

import torch
from torch.nn.functional import scaled_dot_product_attention
from torch.utils.checkpoint import checkpoint


def chunked_native_sdpa(q, k, v, attn_mask=None, *, chunk_rows=1024, **kwargs):
    if chunk_rows < 1:
        raise ValueError("Chunk rows must be positive.")
    # Preserve the original dispatcher for all ordinary attention paths. Only
    # the strided reverse mask needs the memory-bound query-row implementation.
    if attn_mask is None or attn_mask.stride(-1) == 1 or q.shape[-2] <= chunk_rows:
        return scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, **kwargs)
    if kwargs.get("is_causal", False) or kwargs.get("dropout_p", 0) != 0:
        raise ValueError("Chunking is restricted to the paper's noncausal, zero-dropout decoder.")
    if attn_mask.shape[-2] not in (1, q.shape[-2]):
        raise ValueError("Attention mask query axis does not broadcast correctly.")

    def attend(query, key, value, mask):
        return scaled_dot_product_attention(query, key, value, attn_mask=mask, **kwargs)

    pieces = []
    for start in range(0, q.shape[-2], chunk_rows):
        query = q[..., start : start + chunk_rows, :]
        mask = attn_mask if attn_mask.shape[-2] == 1 else attn_mask[..., start : start + chunk_rows, :]
        if torch.is_grad_enabled() and any(value.requires_grad for value in (q, k, v)):
            piece = checkpoint(attend, query, k, v, mask, use_reentrant=False)
        else:
            piece = attend(query, k, v, mask)
        pieces.append(piece)
    return torch.cat(pieces, dim=-2)
