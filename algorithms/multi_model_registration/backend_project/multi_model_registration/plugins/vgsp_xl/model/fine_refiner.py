from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F

from .local_correlation import correlation_expectation, feature_grid, local_correlation
from .sfoc_local_refiner import SFOCLocalRefiner


class FineRefiner(nn.Module):
    def __init__(self, radius: int = 2, sfoc_radius: int = 2, chunk_size: int = 2048):
        super().__init__()
        self.radius = int(radius)
        self.chunk_size = int(chunk_size)
        self.temperature = nn.Parameter(torch.tensor(10.0))
        self.sfoc = SFOCLocalRefiner(sfoc_radius, chunk_size)
        self.head = nn.Sequential(
            nn.Conv2d(7, 32, 3, padding=1), nn.GELU(), nn.Conv2d(32, 8, 1)
        )

    @staticmethod
    def _sample_flow(flow: torch.Tensor, points: torch.Tensor) -> torch.Tensor:
        height, width = flow.shape[-2:]
        grid = points.clone()
        grid[..., 0] = 2 * grid[..., 0] / max(width - 1, 1) - 1
        grid[..., 1] = 2 * grid[..., 1] / max(height - 1, 1) - 1
        return F.grid_sample(flow, grid, align_corners=True, padding_mode="zeros").permute(0, 2, 3, 1)

    def forward(self, descriptor0, descriptor1, sfoc0, sfoc1, mid_flow01, mid_flow10):
        batch, _, height, width = descriptor0.shape
        flow = F.interpolate(mid_flow01, (height, width), mode="bilinear", align_corners=True)
        flow[:, 0] *= width / mid_flow01.shape[-1]
        flow[:, 1] *= height / mid_flow01.shape[-2]
        grid = feature_grid(batch, height, width, descriptor0.device, descriptor0.dtype)
        centers = grid + flow.permute(0, 2, 3, 1)
        correlation, valid, offsets = local_correlation(
            descriptor0, descriptor1, centers, radius=self.radius, chunk_size=self.chunk_size
        )
        residual, learned_peak, learned_entropy = correlation_expectation(
            correlation * self.temperature.clamp(1, 100), valid, offsets
        )
        learned_flow = flow + residual
        sfoc = self.sfoc(sfoc0, sfoc1, learned_flow)
        sfoc_residual = F.interpolate(
            sfoc["sfoc_residual"], (height, width), mode="bilinear", align_corners=True
        )
        sfoc_residual[:, 0] *= width / sfoc["sfoc_residual"].shape[-1]
        sfoc_residual[:, 1] *= height / sfoc["sfoc_residual"].shape[-2]
        sfoc_peak = F.interpolate(sfoc["sfoc_peak"], (height, width), mode="bilinear", align_corners=True)
        sfoc_margin = F.interpolate(sfoc["sfoc_margin"], (height, width), mode="bilinear", align_corners=True)
        sfoc_entropy = F.interpolate(sfoc["sfoc_entropy"], (height, width), mode="bilinear", align_corners=True)
        target = grid + (learned_flow + sfoc_residual).permute(0, 2, 3, 1)
        backward = F.interpolate(mid_flow10, (height, width), mode="bilinear", align_corners=True)
        backward[:, 0] *= width / mid_flow10.shape[-1]
        backward[:, 1] *= height / mid_flow10.shape[-2]
        sampled_backward = self._sample_flow(backward, target)
        cycle = torch.linalg.vector_norm(
            learned_flow.permute(0, 2, 3, 1) + sampled_backward, dim=-1
        ).unsqueeze(1)
        forward_at_reverse = self._sample_flow(learned_flow, grid + backward.permute(0, 2, 3, 1))
        reverse_cycle = torch.linalg.vector_norm(
            backward.permute(0, 2, 3, 1) + forward_at_reverse, dim=-1
        ).unsqueeze(1)
        head_input = torch.cat((
            learned_peak, learned_entropy, sfoc_peak, sfoc_margin, sfoc_entropy,
            cycle, valid.any(1, keepdim=True).float(),
        ), 1)
        head = self.head(head_input)
        delta0 = 0.5 * torch.tanh(head[:, 0:2])
        delta1 = 0.5 * torch.tanh(head[:, 2:4]) + sfoc_residual
        log_sigma0 = head[:, 4:5].clamp(-6, 4)
        log_sigma1 = head[:, 5:6].clamp(-6, 4)
        confidence_delta = head[:, 6:7]
        matchability_logit = head[:, 7:8]
        return {
            "fine_flow_01": learned_flow + delta1,
            "fine_delta0": delta0, "fine_delta1": delta1,
            "fine_log_sigma0": log_sigma0, "fine_log_sigma1": log_sigma1,
            "fine_confidence_delta": confidence_delta,
            "fine_matchability_logit": matchability_logit,
            "fine_peak_probability": learned_peak,
            "fine_uncertainty": learned_entropy,
            "fine_cycle_error": cycle,
            "fine_cycle_error_10": reverse_cycle,
            **sfoc,
        }
