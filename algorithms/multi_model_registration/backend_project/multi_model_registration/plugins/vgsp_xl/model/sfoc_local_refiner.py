from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F

from .local_correlation import correlation_expectation, feature_grid, local_correlation


class SFOCLocalRefiner(nn.Module):
    def __init__(self, radius: int = 2, chunk_size: int = 2048):
        super().__init__()
        self.radius = int(radius)
        self.chunk_size = int(chunk_size)
        self.temperature = nn.Parameter(torch.tensor(8.0))

    def forward(self, sfoc0: torch.Tensor, sfoc1: torch.Tensor, predicted_flow: torch.Tensor):
        sfoc0, sfoc1 = F.normalize(sfoc0.float(), dim=1), F.normalize(sfoc1.float(), dim=1)
        batch, _, height, width = sfoc0.shape
        flow = F.interpolate(predicted_flow.float(), (height, width), mode="bilinear", align_corners=True)
        flow[:, 0] *= width / predicted_flow.shape[-1]
        flow[:, 1] *= height / predicted_flow.shape[-2]
        centers = feature_grid(batch, height, width, sfoc0.device, sfoc0.dtype) + flow.permute(0, 2, 3, 1)
        correlation, valid, offsets = local_correlation(
            sfoc0, sfoc1, centers, radius=self.radius, chunk_size=self.chunk_size
        )
        residual, peak, entropy = correlation_expectation(
            correlation * self.temperature.clamp(1, 100), valid, offsets
        )
        top2 = correlation.masked_fill(~valid, -1e4).topk(min(2, correlation.shape[1]), dim=1).values
        margin = top2[:, :1] - top2[:, 1:2] if top2.shape[1] > 1 else top2[:, :1]
        return {
            "sfoc_residual": residual, "sfoc_peak": peak, "sfoc_entropy": entropy,
            "sfoc_margin": margin, "sfoc_valid": valid.any(1, keepdim=True),
        }


def _sample_patches(descriptor: torch.Tensor, centers: torch.Tensor, patch_offsets: torch.Tensor):
    height, width = descriptor.shape[-2:]
    grid = centers[:, None, :] + patch_offsets[None, :, :]
    grid = grid.clone()
    grid[..., 0] = 2.0 * grid[..., 0] / max(width - 1, 1) - 1.0
    grid[..., 1] = 2.0 * grid[..., 1] / max(height - 1, 1) - 1.0
    sampled = F.grid_sample(
        descriptor, grid.unsqueeze(0), mode="bilinear", padding_mode="zeros", align_corners=True
    )[0].permute(1, 0, 2)
    sampled = sampled - sampled.mean(dim=(1, 2), keepdim=True)
    return sampled / sampled.square().sum(dim=(1, 2), keepdim=True).sqrt().clamp_min(1e-6)


def full_resolution_sfoc_ncc(
    descriptor0, descriptor1, points0, points1,
    *, template_size: int = 9, search_radius: int = 4, chunk_size: int = 128,
):
    if template_size <= 0 or template_size % 2 == 0:
        raise ValueError("full-resolution SFOC template size must be positive and odd")
    if len(points0) != len(points1):
        raise ValueError("full-resolution SFOC point counts differ")
    axis = torch.arange(
        -(template_size // 2), template_size // 2 + 1,
        device=points0.device, dtype=points0.dtype,
    )
    py, px = torch.meshgrid(axis, axis, indexing="ij")
    patch_offsets = torch.stack((px, py), -1).reshape(-1, 2)
    search_axis = torch.arange(
        -search_radius, search_radius + 1,
        device=points0.device, dtype=points0.dtype,
    )
    sy, sx = torch.meshgrid(search_axis, search_axis, indexing="ij")
    search_offsets = torch.stack((sx, sy), -1).reshape(-1, 2)
    peaks, margins, refined = [], [], []
    for start in range(0, len(points0), chunk_size):
        end = min(len(points0), start + chunk_size)
        source = _sample_patches(descriptor0, points0[start:end], patch_offsets)
        target_centers = points1[start:end, None, :] + search_offsets[None, :, :]
        flat_target = _sample_patches(
            descriptor1, target_centers.reshape(-1, 2), patch_offsets
        ).reshape(end - start, len(search_offsets), descriptor1.shape[1], -1)
        score = torch.einsum("ncp,nkcp->nk", source, flat_target)
        probability = (score * 10.0).softmax(-1)
        offset = probability @ search_offsets
        top2 = score.topk(min(2, score.shape[-1]), -1).values
        peaks.append(top2[:, 0])
        margins.append(top2[:, 0] - top2[:, 1] if top2.shape[1] > 1 else top2[:, 0])
        refined.append(offset)
    empty = points0.new_empty((0,))
    return {
        "peak": torch.cat(peaks) if peaks else empty,
        "margin": torch.cat(margins) if margins else empty,
        "offset": torch.cat(refined) if refined else points0.new_empty((0, 2)),
    }
