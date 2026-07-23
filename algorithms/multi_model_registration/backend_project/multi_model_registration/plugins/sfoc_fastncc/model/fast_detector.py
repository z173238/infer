"""Pure PyTorch block-based FAST-9 detector used by the SFOC matcher."""

from __future__ import annotations

import math
from typing import List

import torch
import torch.nn.functional as F


_FAST16 = (
    (0, -3), (1, -3), (2, -2), (3, -1),
    (3, 0), (3, 1), (2, 2), (1, 3),
    (0, 3), (-1, 3), (-2, 2), (-3, 1),
    (-3, 0), (-3, -1), (-2, -2), (-1, -3),
)


def fast9_score(gray: torch.Tensor, threshold: float = 0.03, nms_size: int = 3) -> torch.Tensor:
    """Return a FAST-9 corner score map for BCHW grayscale images.

    The score is the strongest minimum contrast over every circular run of nine
    contiguous pixels, considering both brighter and darker arcs.
    """

    if gray.ndim != 4 or gray.shape[1] != 1:
        raise ValueError("fast9_score expects [B,1,H,W]")
    if nms_size <= 0 or nms_size % 2 == 0:
        raise ValueError("nms_size must be a positive odd integer")
    padded = F.pad(gray, (3, 3, 3, 3), mode="reflect")
    h, w = gray.shape[-2:]
    center = gray[:, 0]
    ring = []
    for dx, dy in _FAST16:
        y0 = 3 + dy
        x0 = 3 + dx
        ring.append(padded[:, 0, y0:y0 + h, x0:x0 + w])
    diff = torch.stack(ring, dim=1) - center.unsqueeze(1)
    extended = torch.cat((diff, diff[:, :8]), dim=1)
    arcs = extended.unfold(1, 9, 1)  # [B,16,H,W,9]
    bright = arcs.amin(dim=-1).amax(dim=1)
    dark = (-arcs).amin(dim=-1).amax(dim=1)
    score = torch.maximum(bright, dark)
    score = torch.where(score > float(threshold), score, torch.zeros_like(score))
    pooled = F.max_pool2d(
        score.unsqueeze(1), kernel_size=nms_size, stride=1, padding=nms_size // 2
    )[:, 0]
    return torch.where((score == pooled) & (score > 0), score, torch.zeros_like(score))


def block_uniform_points(
    score: torch.Tensor,
    *,
    max_points: int,
    margin: int,
    grid_rows: int = 10,
    grid_cols: int = 10,
    points_per_cell: int = 2,
) -> List[torch.Tensor]:
    """Select uniformly distributed points from each image's score map."""

    if score.ndim != 3:
        raise ValueError("score must have shape [B,H,W]")
    b, h, w = score.shape
    max_points = max(0, int(max_points))
    margin = max(0, int(margin))
    grid_rows = max(1, int(grid_rows))
    grid_cols = max(1, int(grid_cols))
    points_per_cell = max(1, int(points_per_cell))
    if max_points == 0 or h <= 2 * margin or w <= 2 * margin:
        return [score.new_empty((0, 2), dtype=torch.long) for _ in range(b)]

    # 网格边界是纯尺寸元数据，直接在 CPU/Python 计算，避免每个 cell 把 CUDA
    # scalar 转成 int 时强制同步 GPU stream。
    y_edges = [
        int(round(margin + (h - 2 * margin) * index / grid_rows))
        for index in range(grid_rows + 1)
    ]
    x_edges = [
        int(round(margin + (w - 2 * margin) * index / grid_cols))
        for index in range(grid_cols + 1)
    ]
    results: List[torch.Tensor] = []

    for batch_index in range(b):
        points = []
        values = []
        image_score = score[batch_index]
        for row in range(grid_rows):
            y0, y1 = y_edges[row], y_edges[row + 1]
            if y1 <= y0:
                continue
            for col in range(grid_cols):
                x0, x1 = x_edges[col], x_edges[col + 1]
                if x1 <= x0:
                    continue
                cell = image_score[y0:y1, x0:x1]
                if cell.numel() == 0:
                    continue
                k = min(points_per_cell, int(cell.numel()))
                cell_values, cell_indices = torch.topk(cell.reshape(-1), k=k, largest=True)
                yy = torch.div(cell_indices, cell.shape[1], rounding_mode="floor") + y0
                xx = torch.remainder(cell_indices, cell.shape[1]) + x0
                points.append(torch.stack((xx, yy), dim=1))
                values.append(cell_values)

        if not points:
            results.append(score.new_empty((0, 2), dtype=torch.long))
            continue
        points_tensor = torch.cat(points, dim=0)
        values_tensor = torch.cat(values, dim=0)
        # 每张图只做一次有效性压缩；原实现每个 cell 的 bool(any()) 都会触发
        # 一次 GPU->CPU 同步。筛选条件和最终 Top-K 顺序保持不变。
        valid = values_tensor > 0
        points_tensor = points_tensor[valid]
        values_tensor = values_tensor[valid]
        if points_tensor.shape[0] == 0:
            results.append(score.new_empty((0, 2), dtype=torch.long))
            continue
        if points_tensor.shape[0] > max_points:
            keep = torch.topk(values_tensor, k=max_points, largest=True).indices
            points_tensor = points_tensor.index_select(0, keep)
        results.append(points_tensor)
    return results


def detect_block_fast(
    gray: torch.Tensor,
    *,
    threshold: float,
    max_points: int,
    margin: int,
    grid_rows: int,
    grid_cols: int,
    points_per_cell: int,
    nms_size: int = 3,
) -> List[torch.Tensor]:
    scores = fast9_score(gray, threshold=threshold, nms_size=nms_size)
    return block_uniform_points(
        scores,
        max_points=max_points,
        margin=margin,
        grid_rows=grid_rows,
        grid_cols=grid_cols,
        points_per_cell=points_per_cell,
    )
