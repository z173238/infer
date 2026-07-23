from __future__ import annotations

import math
import torch
from torch import nn
import torch.nn.functional as F

from .context_blocks import SymmetricCrossBlock


def _grid(height: int, width: int, device, dtype) -> torch.Tensor:
    yy, xx = torch.meshgrid(
        torch.arange(height, device=device, dtype=dtype),
        torch.arange(width, device=device, dtype=dtype), indexing="ij"
    )
    return torch.stack((xx, yy), -1).reshape(1, height * width, 2)


def rope_2d(tokens: torch.Tensor, height: int, width: int) -> torch.Tensor:
    if tokens.shape[-1] % 4:
        raise ValueError("2D RoPE dimension must be divisible by four")
    half = tokens.shape[-1] // 2
    coordinates = _grid(height, width, tokens.device, tokens.dtype)[0]
    frequency = torch.exp(
        -math.log(10000.0)
        * torch.arange(0, half, 2, device=tokens.device, dtype=tokens.dtype)
        / max(half, 1)
    )
    halves = []
    for value, coordinate in zip(
        tokens.split(tokens.shape[-1] // 2, dim=-1),
        (coordinates[:, 0], coordinates[:, 1]),
    ):
        first, second = value[..., 0::2], value[..., 1::2]
        angle = coordinate[:, None] * frequency[None]
        cosine, sine = angle.cos()[None], angle.sin()[None]
        rotated = torch.stack(
            (first * cosine - second * sine, first * sine + second * cosine), -1
        ).flatten(-2)
        halves.append(rotated)
    return torch.cat(halves, -1)


class CoarseDenseMatcher(nn.Module):
    def __init__(self, dim=256, heads=8, blocks=4, dropout=0.0):
        super().__init__()
        self.blocks = nn.ModuleList([SymmetricCrossBlock(dim, heads, dropout) for _ in range(blocks)])
        self.temperature = nn.Parameter(torch.tensor(math.log(10.0)))
        self.dustbin = nn.Parameter(torch.tensor(0.0))

    @staticmethod
    def _direction(probability, source_matchability, target_matchability, height, width):
        batch, _, _ = probability.shape
        target_count = height * width
        coordinates = _grid(height, width, probability.device, probability.dtype)
        matched = probability[..., :target_count]
        conditional = matched / matched.sum(-1, keepdim=True).clamp_min(1e-8)
        target = conditional @ coordinates.expand(batch, -1, -1)
        source = coordinates.expand(batch, -1, -1)
        flow = (target - source).reshape(batch, height, width, 2).permute(0, 3, 1, 2)
        unmatched = (1.0 - matched.sum(-1)).clamp(0.0, 1.0)
        matchability = (
            matched.sum(-1)
            * source_matchability.sigmoid().reshape(batch, -1)
            * (conditional @ target_matchability.sigmoid().reshape(batch, -1, 1)).squeeze(-1)
        )
        entropy = -(conditional * conditional.clamp_min(1e-8).log()).sum(-1)
        return (
            flow,
            matchability.reshape(batch, 1, height, width),
            unmatched.reshape(batch, 1, height, width),
            entropy.reshape(batch, 1, height, width),
        )

    def forward(self, descriptor0, descriptor1, matchability0, matchability1):
        if descriptor0.shape[-2:] != descriptor1.shape[-2:]:
            raise ValueError("coarse descriptors must share the same grid")
        batch, _, height, width = descriptor0.shape
        tokens0 = descriptor0.flatten(2).transpose(1, 2)
        tokens1 = descriptor1.flatten(2).transpose(1, 2)
        tokens0, tokens1 = rope_2d(tokens0, height, width), rope_2d(tokens1, height, width)
        for block in self.blocks:
            tokens0, tokens1 = block(tokens0, tokens1)
        tokens0, tokens1 = F.normalize(tokens0, dim=-1), F.normalize(tokens1, dim=-1)
        logits = torch.einsum("bid,bjd->bij", tokens0, tokens1) * self.temperature.exp().clamp(1, 100)
        logits = logits + matchability0.flatten(2).transpose(1, 2) + matchability1.flatten(2)
        rows = torch.cat((logits, self.dustbin.expand(batch, logits.shape[1], 1)), -1)
        columns = torch.cat((logits, self.dustbin.expand(batch, 1, logits.shape[2])), 1)
        dual = rows.softmax(-1)[..., :-1] * columns.softmax(1)[:, :-1]
        probability01 = torch.cat((dual, rows.softmax(-1)[..., -1:]), -1)
        probability10 = torch.cat((dual.transpose(1, 2), columns.softmax(1)[:, -1:].transpose(1, 2)), -1)
        flow01, match01, unmatched01, uncertainty01 = self._direction(
            probability01, matchability0, matchability1, height, width
        )
        flow10, match10, unmatched10, uncertainty10 = self._direction(
            probability10, matchability1, matchability0, height, width
        )
        return {
            "coarse_flow_01": flow01, "coarse_flow_10": flow10,
            "coarse_matchability_01": match01, "coarse_matchability_10": match10,
            "coarse_unmatched_01": unmatched01, "coarse_unmatched_10": unmatched10,
            "coarse_probability": dual,
            "coarse_probability_with_dustbin_01": probability01,
            "coarse_probability_with_dustbin_10": probability10,
            "coarse_uncertainty_01": uncertainty01,
            "coarse_uncertainty_10": uncertainty10,
            "coarse_uncertainty": 0.5 * (uncertainty01 + uncertainty10),
        }
