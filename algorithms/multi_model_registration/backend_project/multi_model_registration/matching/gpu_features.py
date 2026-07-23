"""GPU 侧影像结构评分与关键点采样。

这里只保留 batch 生命周期内的临时特征图；进入结果队列的是逐匹配点分数和像素值，
不会把完整的 ``[B, C, H, W]`` tile 带回 CPU。
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


_SOBEL_X = (
    (-1.0, 0.0, 1.0),
    (-2.0, 0.0, 2.0),
    (-1.0, 0.0, 1.0),
)


def _as_gray_bchw(images: torch.Tensor) -> torch.Tensor:
    if images.ndim == 3:
        images = images.unsqueeze(1)
    if images.ndim != 4:
        raise ValueError(f"expected BCHW matcher images, got {tuple(images.shape)}")
    if images.shape[1] == 1:
        return images
    return images.mean(dim=1, keepdim=True)


def _sobel_components(images: torch.Tensor):
    images = _as_gray_bchw(images)
    kernel_x = images.new_tensor(_SOBEL_X).view(1, 1, 3, 3)
    kernel_y = kernel_x.transpose(-1, -2)
    padded = F.pad(images, (1, 1, 1, 1), mode="reflect")
    return F.conv2d(padded, kernel_x), F.conv2d(padded, kernel_y)


def _per_tile_quantile(values: torch.Tensor, q: float) -> torch.Tensor:
    flat = values.flatten(1)
    return torch.quantile(flat, q, dim=1).view(-1, 1, 1, 1)


def sobel_confidence_maps(images: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """计算每张 tile 独立归一化到 [0, 1] 的 Sobel 幅值。"""

    gx, gy = _sobel_components(images)
    magnitude = torch.sqrt(gx.square() + gy.square())
    low = _per_tile_quantile(magnitude, 0.0)
    high = _per_tile_quantile(magnitude, 0.95)
    denom = high - low
    normalized = torch.where(
        denom > eps,
        (magnitude - low) / denom.clamp_min(eps),
        torch.zeros_like(magnitude),
    )
    return normalized.clamp_(0.0, 1.0)


def _gaussian_kernel(size: int, reference: torch.Tensor) -> torch.Tensor:
    size = max(1, int(size))
    if size % 2 == 0:
        size += 1
    # 与 OpenCV sigmaX=0 的经验公式保持一致。
    sigma = 0.3 * ((size - 1) * 0.5 - 1.0) + 0.8
    coords = torch.arange(size, device=reference.device, dtype=reference.dtype)
    coords = coords - (size - 1) * 0.5
    kernel_1d = torch.exp(-(coords.square()) / (2.0 * sigma * sigma))
    kernel_1d = kernel_1d / kernel_1d.sum().clamp_min(torch.finfo(reference.dtype).eps)
    return torch.outer(kernel_1d, kernel_1d).view(1, 1, size, size)


def _gaussian_blur(images: torch.Tensor, size: int) -> torch.Tensor:
    if int(size) <= 1:
        return images
    if int(size) % 2 == 0:
        size = int(size) + 1
    kernel = _gaussian_kernel(int(size), images)
    radius = int(size) // 2
    return F.conv2d(F.pad(images, (radius, radius, radius, radius), mode="reflect"), kernel)


def structure_confidence_maps(
    images: torch.Tensor,
    blur_ksize: int = 5,
    eps: float = 1e-6,
) -> torch.Tensor:
    """计算结构张量最小特征值，并按 tile 的 95% 分位归一化。"""

    gx, gy = _sobel_components(images)
    ixx = _gaussian_blur(gx.square(), blur_ksize)
    iyy = _gaussian_blur(gy.square(), blur_ksize)
    ixy = _gaussian_blur(gx * gy, blur_ksize)
    trace = ixx + iyy
    diff = ixx - iyy
    lambda_min = 0.5 * (
        trace - torch.sqrt(diff.square() + 4.0 * ixy.square() + float(eps))
    )
    lambda_min = lambda_min.clamp_min_(0.0)
    p95 = _per_tile_quantile(lambda_min, 0.95)
    normalized = torch.where(
        p95 > eps,
        lambda_min / (p95 + float(eps)),
        torch.zeros_like(lambda_min),
    )
    return normalized.clamp_(0.0, 1.0)


def sample_maps_at_matches(
    maps: torch.Tensor,
    keypoints: torch.Tensor,
    batch_indexes: torch.Tensor,
) -> torch.Tensor:
    """按与 NumPy ``round + clip`` 相同的规则采样逐匹配点数值。"""

    maps = _as_gray_bchw(maps)
    if keypoints.numel() == 0:
        return maps.new_empty((0,))
    batch_indexes = batch_indexes.reshape(-1).to(device=maps.device, dtype=torch.long)
    points = keypoints.to(device=maps.device)
    x = torch.round(points[:, 0]).to(torch.long).clamp_(0, maps.shape[-1] - 1)
    y = torch.round(points[:, 1]).to(torch.long).clamp_(0, maps.shape[-2] - 1)
    if batch_indexes.numel() != x.numel():
        raise RuntimeError("batch_indexes and keypoints must have the same length")
    if batch_indexes.numel() and (
        int(batch_indexes.min()) < 0 or int(batch_indexes.max()) >= maps.shape[0]
    ):
        raise RuntimeError("matcher returned a batch index outside the current batch")
    return maps[batch_indexes, 0, y, x]


def sample_image_values(
    images: torch.Tensor,
    keypoints: torch.Tensor,
    batch_indexes: torch.Tensor,
) -> torch.Tensor:
    return sample_maps_at_matches(_as_gray_bchw(images), keypoints, batch_indexes)


def _sample_bounded_feature_maps(
    images,
    keypoints,
    batch_indexes,
    map_builder,
    chunk_size,
):
    """分块构建临时特征图，避免大 batch 同时保留全部结构张量中间量。"""

    batch_indexes = batch_indexes.reshape(-1).to(device=images.device, dtype=torch.long)
    if batch_indexes.numel() and (
        int(batch_indexes.min()) < 0
        or int(batch_indexes.max()) >= int(images.shape[0])
    ):
        raise RuntimeError("matcher returned a batch index outside the current batch")
    output = images.new_empty((batch_indexes.numel(),))
    chunk_size = max(1, int(chunk_size))
    for start in range(0, int(images.shape[0]), chunk_size):
        end = min(int(images.shape[0]), start + chunk_size)
        selected = (batch_indexes >= start) & (batch_indexes < end)
        if not bool(selected.any()):
            continue
        maps = map_builder(images[start:end])
        output[selected] = sample_maps_at_matches(
            maps,
            keypoints[selected],
            batch_indexes[selected] - start,
        )
        del maps
    return output


def compute_sampled_framework_confidence(
    image0: torch.Tensor,
    image1: torch.Tensor,
    kpts0: torch.Tensor,
    kpts1: torch.Tensor,
    batch_indexes: torch.Tensor,
    policy: str,
    structure_blur: int,
    feature_chunk_size: int = 4,
) -> torch.Tensor:
    """在设备上计算并采样 Profile 指定的单侧/双侧框架置信度。"""

    policy = str(policy).lower()
    if "structure" in policy:
        builder = lambda images: structure_confidence_maps(
            images, blur_ksize=structure_blur
        )
        score0 = _sample_bounded_feature_maps(
            image0, kpts0, batch_indexes, builder, feature_chunk_size
        )
        if policy == "structure":
            return score0
        score1 = _sample_bounded_feature_maps(
            image1, kpts1, batch_indexes, builder, feature_chunk_size
        )
    elif "sobel" in policy:
        score0 = _sample_bounded_feature_maps(
            image0, kpts0, batch_indexes, sobel_confidence_maps, feature_chunk_size
        )
        if policy == "sobel":
            return score0
        score1 = _sample_bounded_feature_maps(
            image1, kpts1, batch_indexes, sobel_confidence_maps, feature_chunk_size
        )
    else:
        raise ValueError(f"unknown framework confidence policy: {policy}")

    return torch.sqrt(score0.clamp(0.0, 1.0) * score1.clamp(0.0, 1.0))


__all__ = [
    "compute_sampled_framework_confidence",
    "sample_image_values",
    "sobel_confidence_maps",
    "structure_confidence_maps",
]
