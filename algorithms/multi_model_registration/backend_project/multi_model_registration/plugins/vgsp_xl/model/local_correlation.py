from __future__ import annotations

import torch
import torch.nn.functional as F


def feature_grid(batch: int, height: int, width: int, device, dtype) -> torch.Tensor:
    yy, xx = torch.meshgrid(
        torch.arange(height, device=device, dtype=dtype),
        torch.arange(width, device=device, dtype=dtype), indexing="ij"
    )
    return torch.stack((xx, yy), -1).unsqueeze(0).expand(batch, -1, -1, -1)


def local_correlation(source, target, centers, *, radius: int, chunk_size: int = 2048):
    if source.shape != target.shape or centers.shape != (source.shape[0], *source.shape[-2:], 2):
        raise ValueError("local correlation shape contract violated")
    batch, _, height, width = source.shape
    axis = torch.arange(-radius, radius + 1, device=source.device, dtype=source.dtype)
    oy, ox = torch.meshgrid(axis, axis, indexing="ij")
    offsets = torch.stack((ox, oy), -1).reshape(-1, 2)
    source_flat = source.flatten(2).transpose(1, 2)
    center_flat = centers.reshape(batch, -1, 2)
    correlations, valid_masks = [], []
    for start in range(0, height * width, chunk_size):
        end = min(height * width, start + chunk_size)
        candidate = center_flat[:, start:end, None, :] + offsets.view(1, 1, -1, 2)
        valid = (
            (candidate[..., 0] >= 0) & (candidate[..., 0] <= width - 1)
            & (candidate[..., 1] >= 0) & (candidate[..., 1] <= height - 1)
        )
        grid = candidate.clone()
        grid[..., 0] = 2 * grid[..., 0] / max(width - 1, 1) - 1
        grid[..., 1] = 2 * grid[..., 1] / max(height - 1, 1) - 1
        sampled = F.grid_sample(
            target, grid, mode="bilinear", padding_mode="zeros", align_corners=True
        ).permute(0, 2, 3, 1)
        corr = torch.einsum("bnc,bnkc->bnk", source_flat[:, start:end], sampled)
        correlations.append(corr)
        valid_masks.append(valid)
    correlation = torch.cat(correlations, 1).transpose(1, 2).reshape(batch, -1, height, width)
    valid = torch.cat(valid_masks, 1).transpose(1, 2).reshape(batch, -1, height, width)
    return correlation, valid, offsets


def correlation_expectation(correlation, valid, offsets):
    logits = correlation.masked_fill(~valid, torch.finfo(correlation.dtype).min)
    probability = logits.softmax(1)
    probability = torch.where(valid, probability, torch.zeros_like(probability))
    probability = probability / probability.sum(1, keepdim=True).clamp_min(1e-8)
    residual = torch.einsum("bkhw,kd->bdhw", probability, offsets)
    confidence = probability.amax(1, keepdim=True)
    uncertainty = -(probability * probability.clamp_min(1e-8).log()).sum(1, keepdim=True)
    return residual, confidence, uncertainty
