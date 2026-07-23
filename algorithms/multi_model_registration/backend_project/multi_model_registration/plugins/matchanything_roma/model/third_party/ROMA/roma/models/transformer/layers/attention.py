# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

# References:
#   https://github.com/facebookresearch/dino/blob/master/vision_transformer.py
#   https://github.com/rwightman/pytorch-image-models/tree/master/timm/models/vision_transformer.py

import logging

import torch
from torch import Tensor
from torch import nn
from torch.nn import functional as F


logger = logging.getLogger("dinov2")


try:
    from xformers.ops import memory_efficient_attention, unbind, fmha

    XFORMERS_AVAILABLE = True
except ImportError:
    logger.warning("xFormers not available")
    XFORMERS_AVAILABLE = False


class Attention(nn.Module):
    def __init__(
        self,
        dim: int,
        num_heads: int = 8,
        qkv_bias: bool = False,
        proj_bias: bool = True,
        attn_drop: float = 0.0,
        proj_drop: float = 0.0,
    ) -> None:
        super().__init__()
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = head_dim**-0.5

        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim, bias=proj_bias)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x: Tensor) -> Tensor:
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)

        q, k, v = qkv[0] * self.scale, qkv[1], qkv[2]
        attn = q @ k.transpose(-2, -1)

        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)

        x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x


def _torch_scaled_dot_product_attention(q: Tensor, k: Tensor, v: Tensor, attn_bias=None) -> Tensor:
    """Fallback for CPU / ROCm / xFormers-unsupported cases.

    xFormers receives q/k/v as [B, N, H, D].
    PyTorch SDPA expects [B, H, N, D].
    """
    if attn_bias is not None and not isinstance(attn_bias, torch.Tensor):
        raise NotImplementedError(
            "Non-tensor attn_bias requires xFormers. "
            "CPU fallback only supports attn_bias=None or tensor masks."
        )

    q = q.permute(0, 2, 1, 3).contiguous()
    k = k.permute(0, 2, 1, 3).contiguous()
    v = v.permute(0, 2, 1, 3).contiguous()

    out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_bias, dropout_p=0.0)
    return out.permute(0, 2, 1, 3).contiguous()


class MemEffAttention(Attention):
    _warned_fallback = False

    def forward(self, x: Tensor, attn_bias=None) -> Tensor:
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, C // self.num_heads)

        if XFORMERS_AVAILABLE:
            q, k, v = unbind(qkv, 2)
        else:
            q, k, v = qkv.unbind(2)

        if XFORMERS_AVAILABLE and q.is_cuda:
            try:
                x = memory_efficient_attention(q, k, v, attn_bias=attn_bias)
            except (NotImplementedError, RuntimeError) as exc:
                if not MemEffAttention._warned_fallback:
                    logger.warning(
                        "xFormers memory_efficient_attention is unavailable for this device/build. "
                        "Falling back to torch.nn.functional.scaled_dot_product_attention. "
                        "Original error: %s",
                        exc,
                    )
                    MemEffAttention._warned_fallback = True
                x = _torch_scaled_dot_product_attention(q, k, v, attn_bias=attn_bias)
        else:
            x = _torch_scaled_dot_product_attention(q, k, v, attn_bias=attn_bias)

        x = x.reshape([B, N, C])

        x = self.proj(x)
        x = self.proj_drop(x)
        return x
