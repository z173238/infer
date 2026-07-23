# -*- coding: utf-8 -*-
"""
Linear / full / xformer-compatible attention modules used by LoFTR.

Compatibility change:
XAttention now uses real xformers when available, otherwise PyTorch SDPA as a
pseudo-xformers backend, otherwise the original eager implementation.

The default model config is not changed. If XFORMER=False, behavior remains
LinearAttention/FullAttention as before.
"""

import torch
from torch.nn import Module, Dropout
import torch.nn.functional as F
from einops.einops import rearrange

from ..utils.position_encoding import RoPEPositionEncodingSine
from .amp_compat import custom_fwd_fp32
from .xformer_compat import memory_efficient_attention_nlhd


FLASH_AVAILABLE = hasattr(F, "scaled_dot_product_attention")


def elu_feature_map(x):
    return torch.nn.functional.elu(x) + 1


class LinearAttention(Module):
    def __init__(self, eps=1e-6):
        super().__init__()
        self.feature_map = elu_feature_map
        self.eps = eps

    @custom_fwd_fp32
    def forward(self, queries, keys, values, q_mask=None, kv_mask=None):
        """Multi-head linear attention. Inputs/outputs: [N, L/S, H, D]."""
        Q = self.feature_map(queries)
        K = self.feature_map(keys)

        if q_mask is not None:
            Q = Q * q_mask[:, :, None, None]
        if kv_mask is not None:
            K = K * kv_mask[:, :, None, None]
            values = values * kv_mask[:, :, None, None]

        v_length = values.size(1)
        values = values / v_length
        KV = torch.einsum("nshd,nshv->nhdv", K, values)
        Z = 1 / (torch.einsum("nlhd,nhd->nlh", Q, K.sum(dim=1)) + self.eps)
        queried_values = torch.einsum("nlhd,nhdv,nlh->nlhv", Q, KV, Z) * v_length
        return queried_values.contiguous()


class RoPELinearAttention(Module):
    def __init__(self, eps=1e-6):
        super().__init__()
        self.feature_map = elu_feature_map
        self.eps = eps
        self.RoPE = RoPEPositionEncodingSine(256, max_shape=(256, 256))

    @custom_fwd_fp32
    def forward(self, queries, keys, values, q_mask=None, kv_mask=None, H=None, W=None):
        Q = self.feature_map(queries)
        K = self.feature_map(keys)
        nhead, d = Q.size(2), Q.size(3)

        if q_mask is not None:
            Q = Q * q_mask[:, :, None, None]
        if kv_mask is not None:
            K = K * kv_mask[:, :, None, None]
            values = values * kv_mask[:, :, None, None]

        v_length = values.size(1)
        values = values / v_length
        Z = 1 / (torch.einsum("nlhd,nhd->nlh", Q, K.sum(dim=1)) + self.eps)

        Q = rearrange(Q, "n (h w) nhead d -> n h w (nhead d)", h=H, w=W)
        K = rearrange(K, "n (h w) nhead d -> n h w (nhead d)", h=H, w=W)
        Q, K = self.RoPE(Q), self.RoPE(K)
        Q = rearrange(Q, "n h w (nhead d) -> n (h w) nhead d", nhead=nhead, d=d)
        K = rearrange(K, "n h w (nhead d) -> n (h w) nhead d", nhead=nhead, d=d)

        KV = torch.einsum("nshd,nshv->nhdv", K, values)
        queried_values = torch.einsum("nlhd,nhdv,nlh->nlhv", Q, KV, Z) * v_length
        return queried_values.contiguous()


class FullAttention(Module):
    def __init__(self, use_dropout=False, attention_dropout=0.1):
        super().__init__()
        self.use_dropout = use_dropout
        self.dropout = Dropout(attention_dropout)

    def forward(self, queries, keys, values, q_mask=None, kv_mask=None):
        """Original eager full attention. Kept unchanged by default."""
        QK = torch.einsum("nlhd,nshd->nlsh", queries, keys)
        if kv_mask is not None:
            QK.masked_fill_(~(q_mask[:, :, None, None] * kv_mask[:, None, :, None]), -1e5)

        softmax_temp = 1.0 / (queries.size(3) ** 0.5)
        A = torch.softmax(softmax_temp * QK, dim=2)
        if self.use_dropout:
            A = self.dropout(A)

        queried_values = torch.einsum("nlsh,nshd->nlhd", A, values)
        return queried_values.contiguous()


class XAttention(Module):
    def __init__(self, use_dropout=False, attention_dropout=0.1):
        super().__init__()
        self.use_dropout = use_dropout
        self.dropout_p = float(attention_dropout)

    def forward(self, queries, keys, values, q_mask=None, kv_mask=None):
        """xformers-compatible full attention for [N, L, H, D] tensors."""
        dropout_p = self.dropout_p if self.use_dropout else 0.0
        return memory_efficient_attention_nlhd(
            queries, keys, values,
            q_mask=q_mask,
            kv_mask=kv_mask,
            dropout_p=dropout_p,
            training=self.training,
        )
