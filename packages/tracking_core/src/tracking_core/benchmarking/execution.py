"""Explicit, temporary inference settings shared by timing and numerical checks."""

from contextlib import contextmanager

import torch


@contextmanager
def inference_models(models, device, allow_tf32):
    states = [(module, module.training) for model in models for module in model.modules()]
    flags = torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32
    try:
        if allow_tf32 is not None:
            if not isinstance(allow_tf32, bool):
                raise ValueError('allow_tf32 must be boolean or None.')
            torch.backends.cuda.matmul.allow_tf32 = allow_tf32
            torch.backends.cudnn.allow_tf32 = allow_tf32
        for model in models:
            model.to(device).eval()
        with torch.no_grad():
            yield
    finally:
        for module, training in states:
            module.training = training
        torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = flags


def forward(model, event, device, dtype):
    with torch.autocast(device.type, enabled=dtype is not None, dtype=dtype):
        return model(event)


def precision_config(dtype):
    if dtype not in (None, torch.float16, torch.bfloat16):
        raise ValueError('autocast_dtype must be None, torch.float16 or torch.bfloat16.')
    return {
        'autocast_dtype': str(dtype) if dtype is not None else None,
        'matmul_allow_tf32': torch.backends.cuda.matmul.allow_tf32,
        'cudnn_allow_tf32': torch.backends.cudnn.allow_tf32,
    }
