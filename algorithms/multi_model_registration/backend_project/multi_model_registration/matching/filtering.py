import numpy as np
import cv2

from multi_model_registration.matching.native_spatial_nms import native_spatial_nms_presorted


class UnsupportedBackendError(RuntimeError):
    """显式请求的 OpenCV 几何估计器在当前版本不可用。"""


def resolve_global_ransac_estimator(mode):
    """解析本任务实际使用的估计器；显式 single 模式禁止算法替换。"""
    requested = str(mode).strip().lower()
    if requested == "dynamic_topk":
        if hasattr(cv2, "USAC_MAGSAC"):
            return cv2.USAC_MAGSAC, "USAC_MAGSAC", "USAC_MAGSAC"
        return cv2.RANSAC, "RANSAC", "USAC_MAGSAC_COMPAT"
    if requested == "usac_prosac_single":
        if not hasattr(cv2, "USAC_PROSAC"):
            raise UnsupportedBackendError(
                f"GLOBAL_RANSAC_MODE={requested!r} requires cv2.USAC_PROSAC; "
                f"OpenCV {cv2.__version__} does not provide it"
            )
        return cv2.USAC_PROSAC, "USAC_PROSAC", "USAC_PROSAC"
    if requested == "usac_magsac_single":
        if not hasattr(cv2, "USAC_MAGSAC"):
            raise UnsupportedBackendError(
                f"GLOBAL_RANSAC_MODE={requested!r} requires cv2.USAC_MAGSAC; "
                f"OpenCV {cv2.__version__} does not provide it"
            )
        return cv2.USAC_MAGSAC, "USAC_MAGSAC", "USAC_MAGSAC"
    raise ValueError(f"Unknown GLOBAL_RANSAC_MODE: {requested}")


def stable_sort_matches(kpts0, kpts1, scores, decimals=3):
    """
    对控制点做稳定排序：
    1. 分数高的点优先；
    2. 分数相同或非常接近时，用坐标作为 deterministic tie-breaker；
    3. 不改变点坐标和分数，只改变顺序。
    """
    if kpts0 is None or kpts1 is None or scores is None:
        return kpts0, kpts1, scores

    if len(scores) == 0:
        return kpts0, kpts1, scores

    kpts0 = np.asarray(kpts0)
    kpts1 = np.asarray(kpts1)
    scores = np.asarray(scores).reshape(-1)

    valid = (
        np.isfinite(kpts0).all(axis=1) &
        np.isfinite(kpts1).all(axis=1) &
        np.isfinite(scores)
    )

    kpts0 = kpts0[valid]
    kpts1 = kpts1[valid]
    scores = scores[valid]

    if len(scores) == 0:
        return kpts0, kpts1, scores

    # 分数量化，避免极小浮点差异导致排序随机抖动
    score_key = np.round(scores.astype(np.float64), decimals=decimals)

    x0_key = np.round(kpts0[:, 0], decimals=decimals)
    y0_key = np.round(kpts0[:, 1], decimals=decimals)
    x1_key = np.round(kpts1[:, 0], decimals=decimals)
    y1_key = np.round(kpts1[:, 1], decimals=decimals)

    # np.lexsort 最后一个 key 是主键：
    # -score_key 表示分数从高到低
    order = np.lexsort((
        y1_key,
        x1_key,
        y0_key,
        x0_key,
        -score_key,
    ))

    return kpts0[order], kpts1[order], scores[order]


def apply_spatial_nms(
    kpts0,
    kpts1,
    scores,
    img_shape,
    grid_size=32,
    max_pts_per_grid=5,
    *,
    backend_state=None,
):
    """
    Native spatial NMS for already sorted control points.

    matcher.py 在调用本函数前已经执行 stable_sort_matches()，因此这里不再重复 argsort，
    只把逐点网格计数下沉到 C++。这样保持筛选规则不变，同时去掉 Python for/dict 热点。
    """
    return native_spatial_nms_presorted(
        kpts0,
        kpts1,
        scores,
        img_shape,
        grid_size=grid_size,
        max_pts_per_grid=max_pts_per_grid,
        backend_state=backend_state,
    )


def run_dynamic_topk(
    pts0,
    pts1,
    scores,
    *,
    ransac_thresh,
    target_inliers,
    score_floor,
    step_size=10000,
    resolved_estimator=None,
    log=print,
):
    """保持原动态 Top-K RANSAC 的候选扩展和停止规则。"""
    target_inliers = int(target_inliers)
    if target_inliers <= 0:
        raise ValueError("target_inliers must be a positive integer")
    best_mask = None
    best_inlier_count = 0
    max_k = len(pts0)
    current_k = min(int(step_size), max_k)
    method, method_name, requested_method = (
        resolved_estimator or resolve_global_ransac_estimator("dynamic_topk")
    )
    log(
        f"[Matcher] Running Dynamic RANSAC (Target Inliers: >{target_inliers}, "
        f"Step: +{step_size})..."
    )
    log(
        "[Matcher RANSAC] "
        f"mode=dynamic_topk | requested={requested_method} | "
        f"actual={method_name}({method}) | OpenCV={cv2.__version__}"
    )
    while current_k > 0:
        pts0_k = pts0[:current_k]
        pts1_k = pts1[:current_k]
        if len(pts0_k) < 4:
            break
        _, mask_curr = cv2.findHomography(
            pts0_k, pts1_k, method, ransac_thresh, maxIters=3000
        )
        if mask_curr is not None:
            mask_curr = mask_curr.ravel().astype(bool)
            inlier_count = int(mask_curr.sum())
            current_min_conf = scores[current_k - 1]
            log(
                f"   -> Top-{current_k:<6} (Conf > {current_min_conf:.3f}) : "
                f"Found {inlier_count:<5} inliers"
            )
            if inlier_count > best_inlier_count:
                best_inlier_count = inlier_count
                full_mask = np.zeros(len(pts0), dtype=bool)
                full_mask[:current_k] = mask_curr
                best_mask = full_mask
            if target_inliers > 0 and inlier_count >= target_inliers:
                ratio = inlier_count / current_k
                log(
                    f"[Matcher] Excellent solution found (Inliers: {inlier_count}, "
                    f"Ratio: {ratio:.2f}). Stopping."
                )
                break
        if scores[current_k - 1] < score_floor:
            log(
                f"[Matcher] Confidence dropped below threshold ({score_floor}). "
                "Stopping expansion to prevent noise."
            )
            break
        if current_k == max_k:
            break
        current_k = min(max_k, current_k + int(step_size))
    return best_mask, {
        "mode": "dynamic_topk",
        "accepted": best_mask is not None,
        "inliers": int(best_inlier_count),
    }


def _spatial_coverage(points, image_shape, grid_size=8):
    if len(points) == 0:
        return 0.0
    height, width = image_shape
    gx = np.clip((points[:, 0] / max(float(width), 1.0) * grid_size).astype(int), 0, grid_size - 1)
    gy = np.clip((points[:, 1] / max(float(height), 1.0) * grid_size).astype(int), 0, grid_size - 1)
    return len(np.unique(gy * grid_size + gx)) / float(grid_size * grid_size)


def run_single_global_ransac(
    pts0,
    pts1,
    scores,
    *,
    mode,
    ransac_thresh,
    score_floor,
    image_shape,
    min_inliers=4,
    min_inlier_ratio=0.01,
    min_spatial_coverage=0.01,
    resolved_estimator=None,
):
    """执行一次 score-guided USAC，并返回通过完整有效性检查的全长 mask。"""
    requested = str(mode).lower()
    resolved_estimator = (
        resolved_estimator or resolve_global_ransac_estimator(requested)
    )
    candidate_count = int(
        np.count_nonzero(np.asarray(scores) >= float(score_floor))
    )
    diagnostics = {
        "mode": str(mode),
        "candidate_count": int(candidate_count),
        "accepted": False,
        "reason": "insufficient candidates",
    }
    if candidate_count < 4:
        return None, diagnostics

    method, method_name, requested_method = resolved_estimator
    if method_name != requested_method:
        raise AssertionError(
            f"Single RANSAC estimator mismatch: requested={requested_method}, actual={method_name}"
        )

    src = np.asarray(pts0[:candidate_count], dtype=np.float64)
    dst = np.asarray(pts1[:candidate_count], dtype=np.float64)
    H, mask = cv2.findHomography(
        src, dst, method, float(ransac_thresh), maxIters=3000, confidence=0.999
    )
    diagnostics["method"] = method_name
    diagnostics["requested_method"] = requested_method
    diagnostics["opencv_version"] = cv2.__version__
    if H is None or mask is None or not np.isfinite(H).all() or abs(float(H[2, 2])) < 1e-12:
        diagnostics["reason"] = "invalid homography"
        return None, diagnostics
    H = H / H[2, 2]
    inlier_mask = mask.ravel().astype(bool)
    inlier_count = int(np.count_nonzero(inlier_mask))
    inlier_ratio = inlier_count / float(candidate_count)
    if inlier_count >= 4:
        refined, _ = cv2.findHomography(src[inlier_mask], dst[inlier_mask], 0)
        if refined is not None and np.isfinite(refined).all() and abs(float(refined[2, 2])) > 1e-12:
            H = refined / refined[2, 2]

    projected = cv2.perspectiveTransform(
        src.astype(np.float32).reshape(-1, 1, 2), H
    ).reshape(-1, 2)
    errors = np.linalg.norm(projected - dst, axis=1)
    inlier_mask = errors <= float(ransac_thresh)
    inlier_errors = errors[inlier_mask]
    inlier_count = int(np.count_nonzero(inlier_mask))
    inlier_ratio = inlier_count / float(candidate_count)
    median_error = float(np.median(inlier_errors)) if inlier_errors.size else float("inf")
    p95_error = float(np.percentile(inlier_errors, 95)) if inlier_errors.size else float("inf")
    coverage = _spatial_coverage(src[inlier_mask], image_shape)

    height, width = image_shape
    corners = np.asarray(
        [[0.0, 0.0], [width, 0.0], [width, height], [0.0, height]],
        dtype=np.float32,
    ).reshape(-1, 1, 2)
    warped_corners = cv2.perspectiveTransform(corners, H).reshape(-1, 2)
    x, y = warped_corners[:, 0], warped_corners[:, 1]
    signed_area = 0.5 * float(np.sum(x * np.roll(y, -1) - y * np.roll(x, -1)))
    area_ratio = signed_area / max(float(width * height), 1.0)

    diagnostics.update(
        inliers=inlier_count,
        inlier_ratio=inlier_ratio,
        median_error=median_error,
        p95_error=p95_error,
        spatial_coverage=coverage,
        corner_area_ratio=area_ratio,
    )
    valid = (
        inlier_count >= int(min_inliers)
        and inlier_ratio >= float(min_inlier_ratio)
        and median_error <= float(ransac_thresh)
        and p95_error <= float(ransac_thresh) * 2.0
        and coverage >= float(min_spatial_coverage)
        and np.isfinite(warped_corners).all()
        and 1e-4 <= area_ratio <= 1e4
    )
    if not valid:
        diagnostics["reason"] = "model validity checks failed"
        return None, diagnostics

    full_mask = np.zeros(len(pts0), dtype=bool)
    full_mask[:candidate_count] = inlier_mask
    diagnostics["accepted"] = True
    diagnostics["reason"] = "accepted"
    return full_mask, diagnostics
