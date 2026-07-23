"""B 侧多候选窗口的生成与 tile 级候选选择。

该模块不依赖具体匹配模型。默认 ``single`` 只产生历史窗口；实验性的
``adaptive`` 才会围绕预测中心增加候选，因此模型热插拔不需要修改此处。
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np


@dataclass(frozen=True)
class CandidateWindow:
    """相对历史 B 窗口的偏移及其先验。偏移单位为 B 原图像素。"""

    candidate_id: int
    dx: int
    dy: int
    prior: float


def build_candidate_windows(
    *,
    mode,
    resize_factor_b,
    max_candidates=5,
    radius_px=96.0,
    uncertainty_px=96.0,
    low_uncertainty_px=24.0,
    high_uncertainty_px=96.0,
    center_dx=0.0,
    center_dy=0.0,
):
    """按不确定度生成少量 B 候选，并保证候选 0 始终是历史窗口。"""

    normalized = str(mode).strip().lower()
    if normalized == "single":
        return [CandidateWindow(0, 0, 0, 1.0)]
    if normalized != "adaptive":
        raise ValueError(
            f"MATCHER_B_CANDIDATE_MODE must be single/adaptive, got {mode!r}"
        )

    maximum = max(1, min(int(max_candidates), 9))
    uncertainty = max(0.0, float(uncertainty_px))
    has_prediction = math.hypot(float(center_dx), float(center_dy)) >= 0.5
    if uncertainty < float(low_uncertainty_px):
        requested = min(2 if has_prediction else 1, maximum)
    elif uncertainty < float(high_uncertainty_px):
        requested = min(3, maximum)
    else:
        requested = min(5, maximum)

    # radius_px 使用模型输入像素语义；转换到 B 原图坐标后与当前金字塔尺度一致。
    radius = max(1, int(round(float(radius_px) * float(resize_factor_b))))
    center_x = int(round(float(center_dx)))
    center_y = int(round(float(center_dy)))
    pattern = [
        (0, 0),
        (center_x, center_y),
        (center_x - radius, center_y),
        (center_x + radius, center_y),
        (center_x, center_y - radius),
        (center_x, center_y + radius),
        (center_x - radius, center_y - radius),
        (center_x + radius, center_y - radius),
        (center_x - radius, center_y + radius),
        (center_x + radius, center_y + radius),
    ]
    windows = []
    seen = set()
    for dx, dy in pattern:
        if (dx, dy) in seen:
            continue
        seen.add((dx, dy))
        candidate_id = len(windows)
        distance = math.hypot(dx - center_x, dy - center_y) / max(float(radius), 1.0)
        prior = 1.0 if candidate_id == 0 else math.exp(-0.35 * distance)
        windows.append(CandidateWindow(candidate_id, dx, dy, float(prior)))
        if len(windows) >= requested:
            break
    return windows


class SparseAnchorDisplacementField:
    """由上一层金字塔控制点构成的轻量局部位移与不确定度场。"""

    def __init__(self, anchor_points, residuals, *, neighbors=8, max_anchors=2048):
        points = np.asarray(anchor_points, dtype=np.float64).reshape(-1, 2)
        values = np.asarray(residuals, dtype=np.float64).reshape(-1, 2)
        if len(points) != len(values) or len(points) == 0:
            raise ValueError("sparse anchor points and residuals must be non-empty and aligned")
        finite = np.isfinite(points).all(axis=1) & np.isfinite(values).all(axis=1)
        points, values = points[finite], values[finite]
        if len(points) == 0:
            raise ValueError("sparse anchor field has no finite samples")
        maximum = max(1, int(max_anchors))
        if len(points) > maximum:
            # 保持全局覆盖的确定性等距抽样，避免按输入密度偏向局部纹理区。
            keep = np.linspace(0, len(points) - 1, maximum, dtype=np.int64)
            points, values = points[keep], values[keep]
        self.points = points
        self.residuals = values
        self.neighbors = max(1, min(int(neighbors), len(points)))

    def predict(self, x, y):
        query = np.asarray([float(x), float(y)], dtype=np.float64)
        distance2 = np.sum((self.points - query) ** 2, axis=1)
        if self.neighbors < len(distance2):
            indexes = np.argpartition(distance2, self.neighbors - 1)[: self.neighbors]
        else:
            indexes = np.arange(len(distance2))
        distances = np.sqrt(distance2[indexes])
        weights = 1.0 / np.maximum(distances, 1.0)
        weights /= weights.sum()
        local = self.residuals[indexes]
        center = np.sum(local * weights[:, None], axis=0)
        spread = np.sqrt(np.sum(np.sum((local - center) ** 2, axis=1) * weights))
        return float(center[0]), float(center[1]), float(spread)


def _quality_tuple(result, prior):
    residual = float(getattr(result, "candidate_median_residual", float("inf")))
    if not math.isfinite(residual):
        residual = float("inf")
    return (
        int(getattr(result, "candidate_inlier_count", len(result.kpts0))),
        float(getattr(result, "candidate_inlier_ratio", 1.0)),
        -residual,
        float(getattr(result, "candidate_spatial_coverage", 0.0)),
        float(prior),
    )


def select_candidate_result(
    entries,
    *,
    min_inliers=6,
    min_inlier_ratio=0.1,
    min_spatial_coverage=0.01,
):
    """选择一个父 tile 的最佳候选；没有候选过门槛时返回失败。"""

    entries = list(entries)
    accepted = []
    for entry in entries:
        result = entry["result"]
        if result is None:
            continue
        if (
            int(getattr(result, "candidate_inlier_count", len(result.kpts0)))
            >= int(min_inliers)
            and float(getattr(result, "candidate_inlier_ratio", 1.0))
            >= float(min_inlier_ratio)
            and float(getattr(result, "candidate_spatial_coverage", 0.0))
            >= float(min_spatial_coverage)
        ):
            accepted.append(entry)

    if accepted:
        return max(
            accepted,
            key=lambda entry: _quality_tuple(entry["result"], entry["prior"]),
        ), "selected"
    return None, "all_failed"


__all__ = [
    "CandidateWindow",
    "SparseAnchorDisplacementField",
    "build_candidate_windows",
    "select_candidate_result",
]
