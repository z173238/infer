"""Compatibility helpers for PyTorch automatic mixed precision."""

import torch


def custom_fwd_fp32(function):
    """Run a custom forward in FP32 under CUDA/ROCm autocast."""
    amp_namespace = getattr(torch, "amp", None)
    modern_custom_fwd = getattr(amp_namespace, "custom_fwd", None)
    if modern_custom_fwd is not None:
        return modern_custom_fwd(
            device_type="cuda",
            cast_inputs=torch.float32,
        )(function)

    return torch.cuda.amp.custom_fwd(
        cast_inputs=torch.float32,
    )(function)
