from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F


class ConvNeXtBlock(nn.Module):
    def __init__(self, channels: int, expansion: int = 4, drop: float = 0.0):
        super().__init__()
        hidden = channels * expansion
        self.depthwise = nn.Conv2d(channels, channels, 7, padding=3, groups=channels)
        self.norm = nn.GroupNorm(1, channels)
        self.pointwise1 = nn.Conv2d(channels, hidden, 1)
        self.pointwise2 = nn.Conv2d(hidden, channels, 1)
        self.drop = nn.Dropout2d(drop) if drop > 0 else nn.Identity()
        self.scale = nn.Parameter(torch.ones(channels) * 1e-6)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        x = self.depthwise(x)
        x = self.norm(x)
        x = self.pointwise2(F.gelu(self.pointwise1(x)))
        x = self.drop(x)
        return residual + self.scale.view(1, -1, 1, 1) * x


class SymmetricCrossBlock(nn.Module):
    def __init__(self, dim: int, heads: int, dropout: float = 0.0):
        super().__init__()
        self.norm0 = nn.LayerNorm(dim)
        self.norm1 = nn.LayerNorm(dim)
        self.self0 = nn.MultiheadAttention(dim, heads, dropout=dropout, batch_first=True)
        self.self1 = nn.MultiheadAttention(dim, heads, dropout=dropout, batch_first=True)
        self.cross0 = nn.MultiheadAttention(dim, heads, dropout=dropout, batch_first=True)
        self.cross1 = nn.MultiheadAttention(dim, heads, dropout=dropout, batch_first=True)
        self.ffn0 = nn.Sequential(
            nn.LayerNorm(dim), nn.Linear(dim, dim * 4), nn.GELU(), nn.Linear(dim * 4, dim)
        )
        self.ffn1 = nn.Sequential(
            nn.LayerNorm(dim), nn.Linear(dim, dim * 4), nn.GELU(), nn.Linear(dim * 4, dim)
        )

    def forward(self, x0: torch.Tensor, x1: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        q0, q1 = self.norm0(x0), self.norm1(x1)
        x0 = x0 + self.self0(q0, q0, q0, need_weights=False)[0]
        x1 = x1 + self.self1(q1, q1, q1, need_weights=False)[0]
        q0, q1 = self.norm0(x0), self.norm1(x1)
        cross0 = self.cross0(q0, q1, q1, need_weights=False)[0]
        cross1 = self.cross1(q1, q0, q0, need_weights=False)[0]
        x0 = x0 + cross0 + self.ffn0(x0)
        x1 = x1 + cross1 + self.ffn1(x1)
        return x0, x1


def build_context_block(context_type: str, channels: int, depth: int = 2) -> nn.Module:
    name = str(context_type).lower()
    if name == "identity":
        return nn.Identity()
    if name == "convnext":
        return nn.Sequential(*[ConvNeXtBlock(channels) for _ in range(depth)])
    if name == "mambavision":
        try:
            from mambavision.models.mamba_vision import MambaVisionLayer
        except ImportError as exc:
            raise RuntimeError(
                "context_type=mambavision requires the optional mambavision package"
            ) from exc
        return MambaVisionLayer(dim=channels, depth=depth)
    raise ValueError("context_type must be convnext, mambavision, or identity")
