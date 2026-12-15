"""Correct sequence length for the bounded CPU wrapped-attention reference."""

import torch
from hepattn.flex.sliding_window import sliding_window_mask_wrapped
from hepattn.models.encoder import Encoder


class WrappedTorchEncoder(Encoder):
    def forward(self, x, *args, **kwargs):
        if self.attn_type == 'torch' and self.window_size and self.window_wrap:
            # The pinned torch path creates this tensor with length one and
            # only refreshes it for flex attention. That admits all pairs.
            self.seq_len = torch.tensor([x.shape[-2]], device=x.device)
            self.mask_mod = sliding_window_mask_wrapped(self.window_size, self.seq_len)
        return super().forward(x, *args, **kwargs)
