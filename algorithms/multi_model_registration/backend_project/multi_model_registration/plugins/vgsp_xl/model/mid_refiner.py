from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F

from .local_correlation import correlation_expectation, feature_grid, local_correlation


class MidRefiner(nn.Module):
    def __init__(self, radius: int = 4, chunk_size: int = 2048):
        super().__init__()
        self.radius = int(radius)
        self.chunk_size = int(chunk_size)
        self.temperature = nn.Parameter(torch.tensor(10.0))

    def _one(self, source, target, coarse_flow):
        batch, _, height, width = source.shape
        flow = F.interpolate(coarse_flow, (height, width), mode="bilinear", align_corners=True)
        flow[:, 0] *= width / coarse_flow.shape[-1]
        flow[:, 1] *= height / coarse_flow.shape[-2]
        centers = feature_grid(batch, height, width, source.device, source.dtype) + flow.permute(0, 2, 3, 1)
        correlation, valid, offsets = local_correlation(
            source, target, centers, radius=self.radius, chunk_size=self.chunk_size
        )
        residual, confidence, uncertainty = correlation_expectation(
            correlation * self.temperature.clamp(1, 100), valid, offsets
        )
        refined = flow + residual
        final = feature_grid(batch, height, width, source.device, source.dtype) + refined.permute(0, 2, 3, 1)
        final_valid = (
            (final[..., 0] >= 0) & (final[..., 0] <= width - 1)
            & (final[..., 1] >= 0) & (final[..., 1] <= height - 1)
        ).unsqueeze(1)
        points0 = feature_grid(batch, height, width, source.device, source.dtype)
        points1 = points0 + refined.permute(0, 2, 3, 1)
        return refined, confidence, uncertainty, final_valid, correlation, points0, points1

    def forward(self, descriptor0, descriptor1, coarse01, coarse10):
        flow01, confidence01, uncertainty01, valid01, corr01, points0, points1 = self._one(
            descriptor0, descriptor1, coarse01
        )
        flow10, confidence10, uncertainty10, valid10, corr10, reverse1, reverse0 = self._one(
            descriptor1, descriptor0, coarse10
        )
        return {
            "mid_flow_01": flow01, "mid_flow_10": flow10,
            "mid_confidence_01": confidence01, "mid_confidence_10": confidence10,
            "mid_confidence": torch.sqrt(confidence01 * confidence10),
            "mid_uncertainty_01": uncertainty01, "mid_uncertainty_10": uncertainty10,
            "mid_uncertainty": 0.5 * (uncertainty01 + uncertainty10),
            "mid_valid_01": valid01, "mid_valid_10": valid10,
            "mid_valid": valid01 & valid10,
            "mid_correlation_01": corr01, "mid_correlation_10": corr10,
            "mid_points0": points0, "mid_points1": points1,
            "mid_points1_reverse": reverse1, "mid_points0_reverse": reverse0,
        }
