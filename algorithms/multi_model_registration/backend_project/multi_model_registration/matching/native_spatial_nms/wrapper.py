# -*- coding: utf-8 -*-
from __future__ import annotations

import ctypes
from collections import defaultdict
from dataclasses import dataclass

import numpy as np

from .build import load_library, get_native_path, get_native_error

@dataclass
class SpatialNMSBackendState:
    """单次任务的 Spatial NMS 后端状态，失败不会污染后续任务。"""

    backend: str = "auto"
    parity_debug: bool = False
    native_attempted: bool = False
    native_failed: bool = False
    resolved_backend: str = "pending"
    load_reported: bool = False
    fallback_reported: bool = False

    def __post_init__(self):
        self.backend = str(self.backend).strip().lower()
        if self.backend not in {"auto", "native", "python"}:
            raise ValueError(
                "SPATIAL_NMS_BACKEND must be auto/native/python; "
                f"got {self.backend!r}"
            )

    def report_fallback(self, reason) -> None:
        if self.fallback_reported:
            return
        print("[SpatialNMS Native] C++ grid quota unavailable; falling back to Python implementation.")
        print(f"                    Reason: {reason}")
        print("                    This preserves the same presorted grid-cap rule but is slower.")
        self.fallback_reported = True


def _normalize_inputs(kpts0, kpts1, scores):
    if kpts0 is None or kpts1 is None or scores is None:
        return None, None, None

    kpts0_arr = np.ascontiguousarray(kpts0, dtype=np.float64)
    kpts1_arr = np.asarray(kpts1)
    scores_arr = np.asarray(scores).reshape(-1)

    n = int(scores_arr.shape[0])
    if n == 0:
        return kpts0_arr, kpts1_arr, scores_arr
    if kpts0_arr.ndim != 2 or kpts0_arr.shape[1] != 2 or kpts0_arr.shape[0] != n:
        raise ValueError(f"kpts0 must have shape (N,2), got {kpts0_arr.shape}, scores={scores_arr.shape}")
    if len(kpts1_arr) != n:
        raise ValueError(f"kpts1 length mismatch: {len(kpts1_arr)} vs {n}")

    return kpts0_arr, kpts1_arr, scores_arr


def _python_spatial_nms_presorted(kpts0_arr, kpts1_arr, scores_arr, grid_size=32, max_pts_per_grid=5):
    n = int(scores_arr.shape[0])
    if n == 0:
        return kpts0_arr, kpts1_arr, scores_arr

    grid_size = int(grid_size)
    max_pts_per_grid = int(max_pts_per_grid)
    if grid_size <= 0:
        raise ValueError(f"grid_size must be positive, got {grid_size}")
    if max_pts_per_grid <= 0:
        return kpts0_arr[:0], kpts1_arr[:0], scores_arr[:0]

    counts = defaultdict(int)
    keep = []
    inv_grid = 1.0 / float(grid_size)

    # Input is already sorted by score/tie-breaker in filtering.py.
    # Preserve order and apply the same grid quota rule.
    for i, (x, y) in enumerate(kpts0_arr):
        if not np.isfinite(x) or not np.isfinite(y):
            continue
        gx = int(np.floor(float(x) * inv_grid))
        gy = int(np.floor(float(y) * inv_grid))
        key = (gx, gy)
        if counts[key] < max_pts_per_grid:
            counts[key] += 1
            keep.append(i)

    keep = np.asarray(keep, dtype=np.int64)
    return kpts0_arr[keep], kpts1_arr[keep], scores_arr[keep]


def native_spatial_nms_presorted(
    kpts0,
    kpts1,
    scores,
    img_shape=None,
    grid_size=32,
    max_pts_per_grid=5,
    *,
    backend_state=None,
):
    """Run grid-quota Spatial NMS on already sorted matches.

    ``auto`` 优先使用 C++，当前任务失败后改用等价 Python 实现；``native``
    失败会直接报错，``python`` 不会触发编译或加载。
    """
    state = backend_state or SpatialNMSBackendState()

    kpts0_arr, kpts1_arr, scores_arr = _normalize_inputs(kpts0, kpts1, scores)
    if kpts0_arr is None:
        return kpts0, kpts1, scores

    grid_size = int(grid_size)
    max_pts_per_grid = int(max_pts_per_grid)
    if grid_size <= 0:
        raise ValueError(f"grid_size must be positive, got {grid_size}")
    if max_pts_per_grid <= 0:
        return kpts0_arr[:0], kpts1_arr[:0], scores_arr[:0]

    if state.backend != "python" and not state.native_failed:
        try:
            retry = not state.native_attempted
            state.native_attempted = True
            lib = load_library(force_retry=retry)
            if not state.load_reported:
                path = get_native_path()
                print(f"[SpatialNMS Native] C++ grid quota enabled: {path}")
                state.load_reported = True

            keep = np.empty(int(scores_arr.shape[0]), dtype=np.int64)
            kept_count = np.zeros(1, dtype=np.int64)

            ret = lib.mair_spatial_nms_presorted(
                ctypes.c_void_p(kpts0_arr.ctypes.data),
                ctypes.c_void_p(keep.ctypes.data),
                ctypes.c_longlong(int(scores_arr.shape[0])),
                ctypes.c_int(grid_size),
                ctypes.c_int(max_pts_per_grid),
                ctypes.c_void_p(kept_count.ctypes.data),
            )
            if ret != 0:
                raise RuntimeError(f"Native spatial NMS failed with code {ret}")

            count = int(kept_count[0])
            if count < 0 or count > int(scores_arr.shape[0]):
                raise RuntimeError(f"Native spatial NMS returned invalid count: {count}")
            keep = keep[:count]
            if (
                np.any(keep < 0)
                or np.any(keep >= int(scores_arr.shape[0]))
                or (len(keep) > 1 and np.any(keep[1:] <= keep[:-1]))
            ):
                raise RuntimeError("Native spatial NMS returned invalid or unordered indices")

            native_result = kpts0_arr[keep], kpts1_arr[keep], scores_arr[keep]
            if state.parity_debug:
                python_result = _python_spatial_nms_presorted(
                    kpts0_arr,
                    kpts1_arr,
                    scores_arr,
                    grid_size=grid_size,
                    max_pts_per_grid=max_pts_per_grid,
                )
                if not all(np.array_equal(a, b) for a, b in zip(native_result, python_result)):
                    raise RuntimeError("Native/Python spatial NMS parity check failed")
            state.resolved_backend = "native"
            return native_result

        except Exception as exc:
            state.native_failed = True
            if state.backend == "native":
                raise
            reason = get_native_error() or exc
            state.report_fallback(reason)

    state.resolved_backend = "python"
    return _python_spatial_nms_presorted(
        kpts0_arr,
        kpts1_arr,
        scores_arr,
        grid_size=grid_size,
        max_pts_per_grid=max_pts_per_grid,
    )
