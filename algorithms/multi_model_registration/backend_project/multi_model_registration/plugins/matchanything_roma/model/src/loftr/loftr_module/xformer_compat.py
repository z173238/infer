# -*- coding: utf-8 -*-
"""
Platform-safe xformers compatibility layer.

This module keeps the existing XAttention interface usable on Windows by using
PyTorch scaled_dot_product_attention (SDPA) when real xformers is unavailable.

Input/output layout is [N, L, H, D], matching existing LoFTR call sites.
"""
from __future__ import annotations

import importlib
import platform
import warnings
from typing import Optional

import torch
import torch.nn.functional as F


_BACKEND_CACHE = {
    "xops": None,
    "xops_checked": False,
    "xops_error": None,
    "reported": False,
}


def _get_user_config(name: str, default):
    try:
        cfg = importlib.import_module("config")
        return getattr(cfg, name, default)
    except Exception:
        return default


def _as_bool(value, default: bool = False) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    text = str(value).strip().lower()
    if text in ("1", "true", "yes", "y", "on", "enable", "enabled"):
        return True
    if text in ("0", "false", "no", "n", "off", "disable", "disabled"):
        return False
    return default


def _backend_preference() -> str:
    return str(_get_user_config("XFORMER_COMPAT_BACKEND", "AUTO")).strip().upper()


def _verbose() -> bool:
    return _as_bool(_get_user_config("XFORMER_COMPAT_VERBOSE", True), True)


def _allow_real_xformers() -> bool:
    return _as_bool(_get_user_config("XFORMER_COMPAT_ALLOW_REAL_XFORMERS", True), True)


def _allow_sdpa() -> bool:
    return _as_bool(_get_user_config("XFORMER_COMPAT_ALLOW_TORCH_SDPA", True), True)


def _report_once(msg: str):
    if _verbose() and not _BACKEND_CACHE.get("reported", False):
        print(msg)
        _BACKEND_CACHE["reported"] = True


def _try_get_xformers_ops():
    if not _allow_real_xformers():
        return None

    if not _BACKEND_CACHE["xops_checked"]:
        _BACKEND_CACHE["xops_checked"] = True
        try:
            import xformers.ops as xops  # type: ignore
            _BACKEND_CACHE["xops"] = xops
        except Exception as exc:
            _BACKEND_CACHE["xops_error"] = repr(exc)
            _BACKEND_CACHE["xops"] = None

    return _BACKEND_CACHE["xops"]


def _sdpa_available() -> bool:
    return _allow_sdpa() and hasattr(F, "scaled_dot_product_attention")


def get_xformer_backend_name() -> str:
    pref = _backend_preference()
    if pref in ("EAGER", "PYTORCH_EAGER", "NONE", "OFF"):
        return "eager"

    if pref in ("AUTO", "REAL", "REAL_XFORMERS", "XFORMERS"):
        if _try_get_xformers_ops() is not None:
            return "xformers"

    if pref in ("AUTO", "SDPA", "TORCH_SDPA", "PYTORCH_SDPA"):
        if _sdpa_available():
            return "torch_sdpa"

    return "eager"


def _build_sdpa_mask(q_mask: Optional[torch.Tensor],
                     kv_mask: Optional[torch.Tensor],
                     query: torch.Tensor,
                     key: torch.Tensor) -> Optional[torch.Tensor]:
    """Return bool mask broadcastable to [N, H, L, S], True = valid."""
    if q_mask is None and kv_mask is None:
        return None

    n, l = query.shape[0], query.shape[1]
    s = key.shape[1]

    if q_mask is None:
        q_mask = torch.ones((n, l), dtype=torch.bool, device=query.device)
    else:
        q_mask = q_mask.to(device=query.device, dtype=torch.bool)

    if kv_mask is None:
        kv_mask = torch.ones((n, s), dtype=torch.bool, device=query.device)
    else:
        kv_mask = kv_mask.to(device=query.device, dtype=torch.bool)

    return q_mask[:, None, :, None] & kv_mask[:, None, None, :]


def _eager_attention_nlhd(queries, keys, values, q_mask=None, kv_mask=None,
                          dropout_p: float = 0.0, training: bool = False):
    qk = torch.einsum("nlhd,nshd->nlsh", queries, keys)
    if q_mask is not None or kv_mask is not None:
        mask = _build_sdpa_mask(q_mask, kv_mask, queries, keys)
        mask = mask.permute(0, 2, 3, 1)  # [N, L, S, 1]
        qk = qk.masked_fill(~mask, -1e5)

    softmax_temp = 1.0 / (queries.size(3) ** 0.5)
    attn = torch.softmax(softmax_temp * qk, dim=2)
    if dropout_p > 0.0 and training:
        attn = F.dropout(attn, p=dropout_p, training=True)

    out = torch.einsum("nlsh,nshd->nlhd", attn, values)
    return out.contiguous()


def _sdpa_attention_nlhd(queries, keys, values, q_mask=None, kv_mask=None,
                         dropout_p: float = 0.0, training: bool = False):
    # SDPA layout: [N, H, L, D]
    q = queries.permute(0, 2, 1, 3).contiguous()
    k = keys.permute(0, 2, 1, 3).contiguous()
    v = values.permute(0, 2, 1, 3).contiguous()
    attn_mask = _build_sdpa_mask(q_mask, kv_mask, queries, keys)
    p = dropout_p if training else 0.0
    out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask,
                                         dropout_p=p, is_causal=False)
    return out.permute(0, 2, 1, 3).contiguous()


def _xformers_attention_nlhd(queries, keys, values, q_mask=None, kv_mask=None,
                             dropout_p: float = 0.0, training: bool = False):
    xops = _try_get_xformers_ops()
    if xops is None:
        raise RuntimeError("xformers.ops is not available")

    # xformers attention-bias API varies by version; masks use robust SDPA/eager.
    if q_mask is not None or kv_mask is not None:
        if _sdpa_available():
            return _sdpa_attention_nlhd(queries, keys, values, q_mask, kv_mask, dropout_p, training)
        return _eager_attention_nlhd(queries, keys, values, q_mask, kv_mask, dropout_p, training)

    p = dropout_p if training else 0.0
    return xops.memory_efficient_attention(
        queries.contiguous(), keys.contiguous(), values.contiguous(), p=p
    ).contiguous()


def memory_efficient_attention_nlhd(queries, keys, values, q_mask=None, kv_mask=None,
                                    dropout_p: float = 0.0, training: bool = False):
    """xformers-like attention wrapper for [N, L, H, D] tensors."""
    if queries.ndim != 4 or keys.ndim != 4 or values.ndim != 4:
        raise ValueError("Expected queries/keys/values with shape [N, L/S, H, D]")

    backend = get_xformer_backend_name()
    if backend == "xformers":
        try:
            _report_once("[XFormerCompat] backend=xformers.ops.memory_efficient_attention")
            return _xformers_attention_nlhd(queries, keys, values, q_mask, kv_mask, dropout_p, training)
        except Exception as exc:
            warnings.warn(
                f"[XFormerCompat] real xformers failed ({exc}); falling back to SDPA/eager.",
                RuntimeWarning,
            )

    if backend in ("torch_sdpa", "xformers") and _sdpa_available():
        try:
            _report_once(
                f"[XFormerCompat] backend=torch.scaled_dot_product_attention "
                f"(platform={platform.system()}, cuda={torch.cuda.is_available()})"
            )
            return _sdpa_attention_nlhd(queries, keys, values, q_mask, kv_mask, dropout_p, training)
        except Exception as exc:
            warnings.warn(
                f"[XFormerCompat] torch SDPA failed ({exc}); falling back to eager attention.",
                RuntimeWarning,
            )

    _report_once("[XFormerCompat] backend=eager einsum attention")
    return _eager_attention_nlhd(queries, keys, values, q_mask, kv_mask, dropout_p, training)
