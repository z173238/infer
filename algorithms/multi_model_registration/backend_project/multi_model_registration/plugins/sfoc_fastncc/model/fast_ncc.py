"""Batched FFT + integral-image normalized cross-correlation for SFOC."""

from __future__ import annotations

import torch
import torch.nn.functional as F


def _next_power_of_two(value: int) -> int:
    value = max(1, int(value))
    return 1 << (value - 1).bit_length()


def _window_sum_2d(values: torch.Tensor, window: int) -> torch.Tensor:
    """Sliding window sums for [N,H,W] using an integral image."""

    integral = values.cumsum(dim=-2).cumsum(dim=-1)
    integral = F.pad(integral, (1, 0, 1, 0))
    return (
        integral[:, window:, window:]
        - integral[:, :-window, window:]
        - integral[:, window:, :-window]
        + integral[:, :-window, :-window]
    )


def fast_ncc_sfoc_fft(
    search: torch.Tensor,
    template: torch.Tensor,
    *,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Compute valid paired NCC maps.

    Args:
        search:   [N,C,M,N]
        template: [N,C,m,n]
    Returns:
        [N,M-m+1,N-n+1] NCC maps.
    """

    if search.ndim != 4 or template.ndim != 4:
        raise ValueError("search and template must be 4D tensors")
    if search.shape[0] != template.shape[0] or search.shape[1] != template.shape[1]:
        raise ValueError("search/template batch and channel dimensions must match")
    if template.shape[-2] != template.shape[-1] or search.shape[-2] != search.shape[-1]:
        raise ValueError("current SFOC matcher expects square windows")
    if search.shape[-1] < template.shape[-1]:
        raise ValueError("search window must not be smaller than template")

    search = search.to(torch.float32)
    template = template.to(torch.float32)
    search_size = int(search.shape[-1])
    template_size = int(template.shape[-1])
    full_size = search_size + template_size - 1
    fft_size = _next_power_of_two(full_size)

    # Spatial convolution with a flipped template is equivalent to cross-correlation.
    search_fft = torch.fft.rfft2(search, s=(fft_size, fft_size))
    template_fft = torch.fft.rfft2(
        template.flip((-2, -1)), s=(fft_size, fft_size)
    )
    full_corr = torch.fft.irfft2(
        (search_fft * template_fft).sum(dim=1), s=(fft_size, fft_size)
    )
    corr = full_corr[
        :,
        template_size - 1:search_size,
        template_size - 1:search_size,
    ]

    search_channel_sum = search.sum(dim=1)
    search_square_sum = search.square().sum(dim=1)
    sum_s = _window_sum_2d(search_channel_sum, template_size)
    sum_ss = _window_sum_2d(search_square_sum, template_size)
    sum_t = template.sum(dim=(1, 2, 3)).view(-1, 1, 1)
    sum_tt = template.square().sum(dim=(1, 2, 3)).view(-1, 1, 1)

    count = float(template.shape[1] * template_size * template_size)
    numerator = corr - (sum_s * sum_t / count)
    variance_s = (sum_ss - sum_s.square() / count).clamp_min(0.0)
    variance_t = (sum_tt - sum_t.square() / count).clamp_min(0.0)
    denominator = (variance_s * variance_t).clamp_min(float(eps)).sqrt()
    ncc = numerator / denominator
    finite = torch.isfinite(ncc)
    return torch.where(finite, ncc.clamp(-1.0, 1.0), torch.full_like(ncc, -1.0))


def extract_square_patches(
    feature: torch.Tensor,
    points_xy: torch.Tensor,
    size: int,
    *,
    extra_radius: int = 0,
) -> torch.Tensor:
    """Extract square patches around integer points from one [C,H,W] feature map."""

    if feature.ndim != 3:
        raise ValueError("feature must have shape [C,H,W]")
    if points_xy.ndim != 2 or points_xy.shape[1] != 2:
        raise ValueError("points_xy must have shape [N,2]")
    size = int(size)
    extra_radius = int(extra_radius)
    patch_size = size + 2 * extra_radius
    if size <= 0 or patch_size <= 0:
        raise ValueError("invalid patch size")
    if points_xy.numel() == 0:
        return feature.new_empty((0, feature.shape[0], patch_size, patch_size))

    half = size // 2
    top_x = points_xy[:, 0].long() - half - extra_radius
    top_y = points_xy[:, 1].long() - half - extra_radius
    offsets = torch.arange(patch_size, device=feature.device, dtype=torch.long)
    xx = top_x[:, None] + offsets[None, :]
    yy = top_y[:, None] + offsets[None, :]
    # Result of advanced indexing is [C,N,H,W].
    patches = feature[:, yy[:, :, None], xx[:, None, :]].permute(1, 0, 2, 3)
    return patches.contiguous()
