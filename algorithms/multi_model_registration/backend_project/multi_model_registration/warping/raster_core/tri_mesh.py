"""TRI 数值模型、Delaunay、局部校验与边界契约。"""

import math
import hashlib
import cv2
import numpy as np
from scipy.spatial import Delaunay
from .contracts import WarpModelError

def _control_point_fallback_bounds(
    points_ref,
    ref_w,
    ref_h,
    *,
    block_size,
    grid_step=128,
):
    """根据可靠参考控制点计算有限且保守的像素包围盒。"""
    points = np.asarray(points_ref, dtype=np.float64).reshape(-1, 2)
    points = points[np.isfinite(points).all(axis=1)]
    if len(points) < 4:
        raise WarpModelError("finite bounds fallback requires at least four controls")
    span = np.ptp(points, axis=0)
    if np.any(span < 1.0):
        raise WarpModelError(f"control-point span is degenerate: {span.tolist()}")
    margin = max(
        2 * int(block_size),
        3 * int(grid_step),
        int(math.ceil(0.02 * max(int(ref_w), int(ref_h)))),
    )
    min_x = max(0, int(math.floor(float(np.min(points[:, 0])))) - margin)
    min_y = max(0, int(math.floor(float(np.min(points[:, 1])))) - margin)
    max_x = min(int(ref_w), int(math.ceil(float(np.max(points[:, 0])))) + margin)
    max_y = min(int(ref_h), int(math.ceil(float(np.max(points[:, 1])))) + margin)
    if max_x <= min_x or max_y <= min_y:
        raise WarpModelError("control-point fallback produced an empty reference extent")
    return min_x, min_y, max_x, max_y

def _validate_base_model(
    matrix,
    matches_ref,
    matches_src,
    ref_w,
    ref_h,
    model_name,
    *,
    inlier_mask=None,
    min_inlier_ratio=0.05,
    min_coverage=1e-4,
    max_condition=1e14,
    require_inlier_mask=False,
):
    """验证 H/affine 的内点、覆盖、残差、投影分母及四角几何。"""
    if matrix is None:
        return None, f"{model_name} estimation returned None"
    H = np.asarray(matrix, dtype=np.float64)
    if H.shape == (2, 3):
        H = np.vstack((H, [0.0, 0.0, 1.0]))
    if H.shape != (3, 3) or not np.isfinite(H).all() or abs(float(H[2, 2])) < 1e-12:
        return None, f"{model_name} matrix is non-finite or non-normalizable"
    H = H / H[2, 2]
    condition = float(np.linalg.cond(H))
    if not math.isfinite(condition) or condition > float(max_condition):
        return None, f"{model_name} matrix is ill-conditioned: condition={condition:.3e}"

    ref_flat = np.asarray(matches_ref, dtype=np.float32).reshape(-1, 2)
    src = np.asarray(matches_src, dtype=np.float64).reshape(-1, 2)
    if inlier_mask is None and require_inlier_mask:
        return None, f"{model_name} did not return an inlier mask"
    if inlier_mask is None:
        inliers = np.ones(len(ref_flat), dtype=bool)
    else:
        inliers = np.asarray(inlier_mask).reshape(-1).astype(bool)
        if len(inliers) != len(ref_flat):
            return None, f"{model_name} returned an invalid inlier mask"
    inlier_count = int(np.count_nonzero(inliers))
    inlier_ratio = inlier_count / max(len(ref_flat), 1)
    if inlier_count < 4 or inlier_ratio < float(min_inlier_ratio):
        return None, (
            f"{model_name} has insufficient inliers: "
            f"count={inlier_count}, ratio={inlier_ratio:.3f}"
        )

    inlier_ref = ref_flat[inliers]
    hull = cv2.convexHull(inlier_ref.reshape(-1, 1, 2))
    coverage = float(abs(cv2.contourArea(hull))) / max(float(ref_w * ref_h), 1.0)
    if not math.isfinite(coverage) or coverage < float(min_coverage):
        return None, f"{model_name} inlier coverage is too small: coverage={coverage:.6g}"

    ref = ref_flat.reshape(-1, 1, 2)
    projected = cv2.perspectiveTransform(ref, H).reshape(-1, 2)
    errors = np.linalg.norm(projected[inliers] - src[inliers], axis=1)
    diagonal = math.hypot(float(ref_w), float(ref_h))
    median_limit = max(50.0, 0.05 * diagonal)
    p95_limit = max(200.0, 0.20 * diagonal)
    median_error = float(np.median(errors))
    p95_error = float(np.percentile(errors, 95))
    if not np.isfinite(errors).all() or median_error > median_limit or p95_error > p95_limit:
        return None, (
            f"{model_name} residuals are abnormal: median={median_error:.3f}, "
            f"p95={p95_error:.3f}"
        )
    corners = np.asarray(
        [[0.0, 0.0], [ref_w, 0.0], [ref_w, ref_h], [0.0, ref_h]],
        dtype=np.float32,
    ).reshape(-1, 1, 2)
    corner_h = np.column_stack((corners.reshape(-1, 2), np.ones(4, dtype=np.float64)))
    denominators = corner_h @ H[2, :]
    if np.any(np.abs(denominators) < 1e-8):
        return None, f"{model_name} projection denominator approaches zero at a corner"
    mapped = cv2.perspectiveTransform(corners, H).reshape(-1, 2)
    x, y = mapped[:, 0], mapped[:, 1]
    signed_area = 0.5 * float(np.sum(x * np.roll(y, -1) - y * np.roll(x, -1)))
    area_ratio = signed_area / max(float(ref_w * ref_h), 1.0)
    convex = bool(cv2.isContourConvex(mapped.astype(np.float32).reshape(-1, 1, 2)))
    if not np.isfinite(mapped).all() or not convex or not 1e-6 <= area_ratio <= 1e6:
        return None, f"{model_name} corner mapping is flipped or extreme: area_ratio={area_ratio}"
    return H, (
        f"accepted(inliers={inlier_count}/{len(ref_flat)}, coverage={coverage:.6f}, "
        f"median={median_error:.3f}, p95={p95_error:.3f}, condition={condition:.3e})"
    )

def _make_robust_uniform_mesh(matches_ref, matches_src, ref_w, ref_h, runtime_config):
    print(f"[Warper-TRI] Building Delaunay mesh with {len(matches_ref)} points...")
    min_inlier_ratio = float(runtime_config.get("TRI_BASE_MODEL_MIN_INLIER_RATIO", 0.05))
    min_coverage = float(runtime_config.get("TRI_BASE_MODEL_MIN_COVERAGE", 1e-4))
    max_condition = float(runtime_config.get("TRI_BASE_MODEL_MAX_CONDITION", 1e14))
    if not 0.0 <= min_inlier_ratio <= 1.0:
        raise ValueError("TRI_BASE_MODEL_MIN_INLIER_RATIO must be within [0, 1]")
    if not 0.0 <= min_coverage <= 1.0:
        raise ValueError("TRI_BASE_MODEL_MIN_COVERAGE must be within [0, 1]")
    if not math.isfinite(max_condition) or max_condition <= 0.0:
        raise ValueError("TRI_BASE_MODEL_MAX_CONDITION must be finite and positive")
    H_global, h_mask = cv2.findHomography(matches_ref, matches_src, cv2.RANSAC, 5.0)
    H_global, h_reason = _validate_base_model(
        H_global,
        matches_ref,
        matches_src,
        ref_w,
        ref_h,
        "homography",
        inlier_mask=h_mask,
        min_inlier_ratio=min_inlier_ratio,
        min_coverage=min_coverage,
        max_condition=max_condition,
        require_inlier_mask=True,
    )
    if H_global is None:
        affine, affine_mask = cv2.estimateAffine2D(
            np.asarray(matches_ref, dtype=np.float32),
            np.asarray(matches_src, dtype=np.float32),
            method=cv2.RANSAC,
            ransacReprojThreshold=5.0,
        )
        H_global, affine_reason = _validate_base_model(
            affine,
            matches_ref,
            matches_src,
            ref_w,
            ref_h,
            "affine",
            inlier_mask=affine_mask,
            min_inlier_ratio=min_inlier_ratio,
            min_coverage=min_coverage,
            max_condition=max_condition,
            require_inlier_mask=True,
        )
        if H_global is None:
            raise WarpModelError(
                "TRI robust mesh requires a validated global model; "
                f"homography={h_reason}; affine={affine_reason}"
            )
        print(f"[Warper-TRI Warning] Homography rejected ({h_reason}); using validated affine base model.")
        print(f"[Warper-TRI] Affine base diagnostics: {affine_reason}")
        accepted_inlier_mask = affine_mask
    else:
        print(f"[Warper-TRI] Homography base diagnostics: {h_reason}")
        accepted_inlier_mask = h_mask

    model_ref = np.asarray(matches_ref, dtype=np.float32).reshape(-1, 1, 2)
    model_src = np.asarray(matches_src, dtype=np.float64).reshape(-1, 2)
    model_inliers = np.asarray(accepted_inlier_mask).reshape(-1).astype(bool)
    if len(model_inliers) != len(model_src) or np.count_nonzero(model_inliers) < 4:
        raise WarpModelError(
            "TRI accepted global model returned an invalid inlier mask"
        )
    model_projected = cv2.perspectiveTransform(
        model_ref, H_global
    ).reshape(-1, 2)
    model_inlier_errors = np.linalg.norm(
        model_projected[model_inliers] - model_src[model_inliers],
        axis=1,
    )
    model_inlier_p95 = float(np.percentile(model_inlier_errors, 95))
    if not math.isfinite(model_inlier_p95):
        raise WarpModelError(
            "TRI accepted global model produced a non-finite inlier p95"
        )

    from scipy.interpolate import griddata
    from scipy.ndimage import gaussian_filter
    print(f"[Warper-TRI] Activating Robust Grid Regularization (Linear + Smooth)...")
    pts_reshaped = matches_ref.reshape(-1, 1, 2).astype(np.float32)
    base_src = cv2.perspectiveTransform(pts_reshaped, H_global).reshape(-1, 2)
    residuals = matches_src - base_src
    GRID_STEP = 128
    ext = 500
    x_coords = np.arange(-ext, ref_w + ext + GRID_STEP, GRID_STEP)
    y_coords = np.arange(-ext, ref_h + ext + GRID_STEP, GRID_STEP)
    grid_x, grid_y = np.meshgrid(x_coords, y_coords)
    grid_ref_pts = np.vstack((grid_x.ravel(), grid_y.ravel())).T
    # 残差先线性插值到规则网格；凸包外区域后续必须用 nearest 外推补齐。
    res_x_interp = griddata(matches_ref, residuals[:, 0], grid_ref_pts, method='linear')
    res_y_interp = griddata(matches_ref, residuals[:, 1], grid_ref_pts, method='linear')
    # 必须保留 nearest 外推，否则规则网格外缘会产生 NaN，后续 Delaunay/warp 会失效。
    nan_mask = np.isnan(res_x_interp)
    if np.any(nan_mask):
        res_x_interp[nan_mask] = griddata(matches_ref, residuals[:, 0], grid_ref_pts[nan_mask], method='nearest')
        res_y_interp[nan_mask] = griddata(matches_ref, residuals[:, 1], grid_ref_pts[nan_mask], method='nearest')
    # 高斯平滑 residual，降低随机匹配噪声造成的局部三角形剪切。
    sigma = 1.5
    smooth_res_x = gaussian_filter(res_x_interp.reshape(grid_y.shape), sigma=sigma).ravel()
    smooth_res_y = gaussian_filter(res_y_interp.reshape(grid_y.shape), sigma=sigma).ravel()
    grid_base_src = cv2.perspectiveTransform(
        grid_ref_pts.reshape(-1, 1, 2).astype(np.float32), H_global
    ).reshape(-1, 2)
    # STIFFNESS 保持当前逻辑不变；0.0 表示完全使用平滑后的 residual。
    STIFFNESS = 0.0
    final_grid_src = grid_base_src + np.vstack((smooth_res_x, smooth_res_y)).T * (1.0 - STIFFNESS)
    matches_ref = grid_ref_pts
    matches_src = final_grid_src
    print(f"[Warper-TRI] Robust uniform mesh created: {len(matches_ref)} nodes.")
    return matches_ref, matches_src, H_global, model_inlier_p95

def _build_delaunay_and_transforms(matches_ref, matches_src):
    tri = Delaunay(matches_ref)
    simplices = tri.simplices
    transforms = []
    for simplex in simplices:
        pts_dst_tri = matches_ref[simplex].astype(np.float32)
        pts_src_tri = matches_src[simplex].astype(np.float32)
        M = cv2.getAffineTransform(pts_dst_tri, pts_src_tri)
        transforms.append(M)
    transforms = np.asarray(transforms, dtype=np.float64)
    triangles_ref = np.ascontiguousarray(matches_ref[simplices].astype(np.float64))
    return tri, triangles_ref, transforms

def _validated_global_reference_corners(H_global, src_width, src_height):
    """按 aa9299b1 的全局单应逆变换计算源影像四角在参考像素中的位置。"""
    try:
        inverse = np.linalg.inv(np.asarray(H_global, dtype=np.float64))
    except np.linalg.LinAlgError as exc:
        raise WarpModelError("TRI global base model is not invertible") from exc
    if (
        inverse.shape != (3, 3)
        or not np.isfinite(inverse).all()
        or abs(float(inverse[2, 2])) < 1e-12
    ):
        raise WarpModelError("Inverse TRI base model is invalid")
    inverse = inverse / inverse[2, 2]
    source_corners = np.asarray(
        [
            [0.0, 0.0],
            [float(src_width), 0.0],
            [float(src_width), float(src_height)],
            [0.0, float(src_height)],
        ],
        dtype=np.float32,
    ).reshape(-1, 1, 2)
    homogeneous = np.column_stack(
        (source_corners.reshape(-1, 2), np.ones(4, dtype=np.float64))
    )
    if np.any(np.abs(homogeneous @ inverse[2, :]) < 1e-8):
        raise WarpModelError("Inverse TRI base model denominator approaches zero")
    reference_corners = cv2.perspectiveTransform(
        source_corners, inverse
    ).reshape(-1, 2)
    if (
        reference_corners.shape != (4, 2)
        or not np.isfinite(reference_corners).all()
        or np.any(np.ptp(reference_corners, axis=0) <= 1e-6)
        or not cv2.isContourConvex(
            reference_corners.astype(np.float32).reshape(-1, 1, 2)
        )
    ):
        raise WarpModelError("TRI global reference corners are invalid")
    return reference_corners.astype(np.float64)

def _validate_local_triangles(
    tri,
    matches_ref,
    matches_src,
    transforms,
    runtime_config,
):
    """在创建输出前一次性拒绝折叠、退化或病态的局部三角形。"""
    min_abs_area = float(runtime_config.get("TRI_LOCAL_MIN_ABS_AREA", 1e-6))
    min_area_ratio = float(runtime_config.get("TRI_LOCAL_AREA_RATIO_MIN", 1e-4))
    max_area_ratio = float(runtime_config.get("TRI_LOCAL_AREA_RATIO_MAX", 1e4))
    max_condition = float(
        runtime_config.get("TRI_LOCAL_AFFINE_MAX_CONDITION", 1e6)
    )
    simplices = np.asarray(tri.simplices, dtype=np.int64)
    ref_triangles = np.asarray(matches_ref, dtype=np.float64)[simplices]
    src_triangles = np.asarray(matches_src, dtype=np.float64)[simplices]

    def signed_area(triangles):
        edge_a = triangles[:, 1] - triangles[:, 0]
        edge_b = triangles[:, 2] - triangles[:, 0]
        return 0.5 * (
            edge_a[:, 0] * edge_b[:, 1]
            - edge_a[:, 1] * edge_b[:, 0]
        )

    ref_area = signed_area(ref_triangles)
    src_area = signed_area(src_triangles)
    area_ratio = np.abs(src_area / ref_area)
    linear = np.asarray(transforms, dtype=np.float64)[:, :, :2]
    determinants = np.linalg.det(linear)
    conditions = np.linalg.cond(linear)
    invalid = (
        ~np.isfinite(ref_area)
        | ~np.isfinite(src_area)
        | (np.abs(ref_area) < min_abs_area)
        | (np.abs(src_area) < min_abs_area)
        | (ref_area * src_area <= 0.0)
        | ~np.isfinite(area_ratio)
        | (area_ratio < min_area_ratio)
        | (area_ratio > max_area_ratio)
        | ~np.isfinite(determinants)
        | (determinants <= 0.0)
        | ~np.isfinite(conditions)
        | (conditions > max_condition)
    )
    if np.any(invalid):
        bad = np.flatnonzero(invalid)
        examples = ", ".join(
            f"#{index}(ref_area={ref_area[index]:.6g}, "
            f"src_area={src_area[index]:.6g}, ratio={area_ratio[index]:.6g}, "
            f"det={determinants[index]:.6g}, cond={conditions[index]:.6g})"
            for index in bad[:8]
        )
        raise WarpModelError(
            "TRI local mesh validation failed before output creation: "
            f"invalid={len(bad)}/{len(simplices)}; {examples}"
        )
    print(
        "[Warper-TRI] Local mesh validation passed: "
        f"triangles={len(simplices)}, max_condition={np.max(conditions):.6g}, "
        f"area_ratio=[{np.min(area_ratio):.6g}, {np.max(area_ratio):.6g}]"
    )

def _exact_tri_mesh_reference_bounds(
    tri,
    matches_ref,
    matches_src,
    transforms,
    src_width,
    src_height,
    margin_px,
):
    """由最终局部三角网精确求源有效矩形在参考坐标中的反像范围。"""
    if src_width <= 1 or src_height <= 1:
        raise WarpModelError("TRI exact bounds require a source image larger than 1x1")
    margin_px = float(margin_px)
    if not math.isfinite(margin_px) or margin_px < 0:
        raise ValueError("TRI_BOUNDS_MARGIN_PX must be finite and non-negative")

    simplices = np.asarray(tri.simplices, dtype=np.int64)
    ref_triangles = np.asarray(matches_ref, dtype=np.float64)[simplices]
    src_triangles = np.asarray(matches_src, dtype=np.float64)[simplices]
    src_max_x = float(src_width - 1)
    src_max_y = float(src_height - 1)
    inside_vertices = (
        (src_triangles[:, :, 0] >= 0.0)
        & (src_triangles[:, :, 0] <= src_max_x)
        & (src_triangles[:, :, 1] >= 0.0)
        & (src_triangles[:, :, 1] <= src_max_y)
    )
    fully_inside = np.all(inside_vertices, axis=1)
    src_min = np.min(src_triangles, axis=1)
    src_max = np.max(src_triangles, axis=1)
    bbox_intersects = (
        (src_max[:, 0] >= 0.0)
        & (src_min[:, 0] <= src_max_x)
        & (src_max[:, 1] >= 0.0)
        & (src_min[:, 1] <= src_max_y)
    )

    lower = np.asarray([np.inf, np.inf], dtype=np.float64)
    upper = np.asarray([-np.inf, -np.inf], dtype=np.float64)
    if np.any(fully_inside):
        inside_points = ref_triangles[fully_inside].reshape(-1, 2)
        lower = np.minimum(lower, np.min(inside_points, axis=0))
        upper = np.maximum(upper, np.max(inside_points, axis=0))

    source_rectangle = np.asarray(
        [[0.0, 0.0], [src_max_x, 0.0], [src_max_x, src_max_y], [0.0, src_max_y]],
        dtype=np.float32,
    )
    boundary_indices = np.flatnonzero(bbox_intersects & ~fully_inside)
    for triangle_index in boundary_indices:
        source_triangle = src_triangles[triangle_index].astype(np.float32)
        try:
            area, clipped = cv2.intersectConvexConvex(
                source_triangle, source_rectangle
            )
        except cv2.error as exc:
            raise WarpModelError(
                f"TRI source-domain clipping failed at triangle {triangle_index}: {exc}"
            ) from exc
        if clipped is None or float(area) <= 0.0:
            continue
        inverse_affine = cv2.invertAffineTransform(
            np.asarray(transforms[triangle_index], dtype=np.float64)
        )
        if inverse_affine.shape != (2, 3) or not np.isfinite(inverse_affine).all():
            raise WarpModelError(
                f"TRI local affine is not invertible at triangle {triangle_index}"
            )
        reference_polygon = cv2.transform(
            np.asarray(clipped, dtype=np.float64).reshape(-1, 1, 2),
            inverse_affine,
        ).reshape(-1, 2)
        if not np.isfinite(reference_polygon).all():
            raise WarpModelError(
                f"TRI inverse polygon contains NaN/Inf at triangle {triangle_index}"
            )
        lower = np.minimum(lower, np.min(reference_polygon, axis=0))
        upper = np.maximum(upper, np.max(reference_polygon, axis=0))

    if not np.isfinite(lower).all() or not np.isfinite(upper).all():
        raise WarpModelError("TRI exact mesh has no overlap with the source image")
    lower = lower - margin_px
    upper = upper + margin_px
    if np.any(upper <= lower):
        raise WarpModelError("TRI exact mesh bounds are empty or degenerate")
    return float(lower[0]), float(lower[1]), float(upper[0]), float(upper[1])

def _validate_tri_bounds_containment(
    canonical_bounds,
    exact_mesh_bounds,
    tolerance_px=0.0,
):
    """检查局部网格相对 canonical lattice 的超界程度。

    小幅局部 residual 超界在 06038e6d 的生产数据中是正常现象，不能因此改变
    输出晶格或中止任务。配置容差用于告警；只有超过固定比例/绝对下限的灾难级
    超界才 fail-closed，以拦截数值失控网格。
    """
    canonical = np.asarray(canonical_bounds, dtype=np.float64).reshape(4)
    exact = np.asarray(exact_mesh_bounds, dtype=np.float64).reshape(4)
    if not np.isfinite(canonical).all() or not np.isfinite(exact).all():
        raise WarpModelError("TRI bounds containment received NaN/Inf")
    if canonical[2] <= canonical[0] or canonical[3] <= canonical[1]:
        raise WarpModelError("TRI canonical bounds are empty or degenerate")
    if exact[2] <= exact[0] or exact[3] <= exact[1]:
        raise WarpModelError("TRI exact mesh bounds are empty or degenerate")
    tolerance_px = float(tolerance_px)
    if not math.isfinite(tolerance_px) or tolerance_px < 0.0:
        raise WarpModelError(
            "TRI bounds containment tolerance must be finite and non-negative"
        )
    outside = np.asarray(
        (
            canonical[0] - exact[0],
            canonical[1] - exact[1],
            exact[2] - canonical[2],
            exact[3] - canonical[3],
        ),
        dtype=np.float64,
    )
    worst_outside = float(np.max(outside))
    canonical_span = max(
        float(canonical[2] - canonical[0]),
        float(canonical[3] - canonical[1]),
    )
    catastrophic_limit = max(64.0, 0.01 * canonical_span)
    if worst_outside > catastrophic_limit + 1e-9:
        raise WarpModelError(
            "TRI exact local mesh catastrophically exceeds the aa9299b1 "
            "canonical output bounds; refusing to publish an unstable raster: "
            f"canonical={tuple(float(value) for value in canonical)}, "
            f"exact={tuple(float(value) for value in exact)}, "
            f"worst_outside={worst_outside:.6g}px, "
            f"catastrophic_limit={catastrophic_limit:.6g}px"
        )
    return (
        tuple(int(value) for value in canonical),
        tuple(max(0.0, float(value)) for value in outside),
        bool(worst_outside > tolerance_px + 1e-9),
        catastrophic_limit,
    )

def _tri_bounds_contract(
    canonical_bounds,
    exact_mesh_bounds,
    exact_outside,
    scale_x,
    scale_y,
):
    """Build the durable coverage contract for a canonical TRI output."""
    canonical = tuple(float(value) for value in canonical_bounds)
    exact = tuple(float(value) for value in exact_mesh_bounds)
    outside = tuple(max(0.0, float(value)) for value in exact_outside)
    scale_x = float(scale_x)
    scale_y = float(scale_y)
    core_width = int(math.ceil((canonical[2] - canonical[0]) / scale_x))
    core_height = int(math.ceil((canonical[3] - canonical[1]) / scale_y))
    footprint_max_x = canonical[0] + core_width * scale_x
    footprint_max_y = canonical[1] + core_height * scale_y
    epsilon_x = max(1e-9, abs(scale_x) * 1e-9)
    epsilon_y = max(1e-9, abs(scale_y) * 1e-9)
    padding = {
        "left": int(
            math.ceil(max(0.0, canonical[0] - exact[0] - epsilon_x) / scale_x)
        ),
        "top": int(
            math.ceil(max(0.0, canonical[1] - exact[1] - epsilon_y) / scale_y)
        ),
        "right": int(
            math.ceil(max(0.0, exact[2] - footprint_max_x - epsilon_x) / scale_x)
        ),
        "bottom": int(
            math.ceil(max(0.0, exact[3] - footprint_max_y - epsilon_y) / scale_y)
        ),
    }
    # Right/bottom floating-point overflow can already be covered by the
    # canonical output's ceil-rounded final pixel.  Only a non-zero lattice
    # extension means that valid exact-mesh coverage is actually clipped.
    exceeds = any(value > 0 for value in padding.values())
    return {
        "version": 1,
        "bounds_policy": "canonical_clipped" if exceeds else "canonical_complete",
        "exact_mesh_exceeds_canonical": bool(exceeds),
        "output_contains_complete_exact_mesh": not bool(exceeds),
        "canonical_reference_bounds": {
            "min_x": canonical[0],
            "min_y": canonical[1],
            "max_x": canonical[2],
            "max_y": canonical[3],
        },
        "exact_mesh_reference_bounds": {
            "min_x": exact[0],
            "min_y": exact[1],
            "max_x": exact[2],
            "max_y": exact[3],
        },
        "outside_reference_pixels": dict(
            zip(("left", "top", "right", "bottom"), outside)
        ),
        "output_lattice": {
            "reference_scale_x": scale_x,
            "reference_scale_y": scale_y,
            "core_width": core_width,
            "core_height": core_height,
            "extended_width": core_width + padding["left"] + padding["right"],
            "extended_height": core_height + padding["top"] + padding["bottom"],
            "padding_output_pixels": padding,
        },
    }

def _tri_model_fingerprint(matches_ref, matches_src, h_global):
    digest = hashlib.sha256()
    for array in (matches_ref, matches_src, h_global):
        values = np.ascontiguousarray(array, dtype=np.float64)
        digest.update(np.asarray(values.shape, dtype=np.int64).tobytes())
        digest.update(values.tobytes())
    return digest.hexdigest()

def _set_tri_bounds_metadata(dataset, contract):
    complete = bool(contract["output_contains_complete_exact_mesh"])
    metadata = {
        "MAIR_BOUNDS_POLICY": str(contract["bounds_policy"]),
        "MAIR_EXACT_MESH_COMPLETE": "YES" if complete else "NO",
    }
    for side, value in contract["outside_reference_pixels"].items():
        metadata[f"MAIR_EXACT_OVERFLOW_{side.upper()}_REF_PX"] = (
            f"{float(value):.12g}"
        )
    for key, value in metadata.items():
        result = dataset.SetMetadataItem(key, value)
        if result not in (None, 0):
            raise RuntimeError(f"Failed to set TRI bounds metadata {key}")

def _legacy_find_simplex_maps(tri, transforms, H_global, points_to_query, bh, bw):
    simplex_ids = tri.find_simplex(points_to_query)
    map_x = np.full(points_to_query.shape[0], -1.0, dtype=np.float32)
    map_y = np.full(points_to_query.shape[0], -1.0, dtype=np.float32)
    valid_mask = simplex_ids != -1
    invalid_mask = simplex_ids == -1
    # 对落在 Delaunay 内部的像素，使用所在三角形的局部仿射矩阵回映射到源图。
    if np.sum(valid_mask) > 0:
        valid_ids = simplex_ids[valid_mask]
        Ms = transforms[valid_ids]
        valid_pts = points_to_query[valid_mask]
        valid_pts_homo = np.hstack((valid_pts, np.ones((valid_pts.shape[0], 1))))
        valid_pts_homo = valid_pts_homo.reshape(-1, 3, 1)
        src_mapped = np.matmul(Ms, valid_pts_homo).squeeze(2)
        map_x[valid_mask] = src_mapped[:, 0]
        map_y[valid_mask] = src_mapped[:, 1]
    # 对落在三角网外的像素，使用全局 H_global 外推，避免输出边缘大面积空洞。
    if np.sum(invalid_mask) > 0 and H_global is not None:
        invalid_pts = points_to_query[invalid_mask]
        invalid_pts_reshaped = invalid_pts.reshape(-1, 1, 2).astype(np.float32)
        src_mapped_invalid = cv2.perspectiveTransform(invalid_pts_reshaped, H_global).squeeze(1)
        map_x[invalid_mask] = src_mapped_invalid[:, 0]
        map_y[invalid_mask] = src_mapped_invalid[:, 1]
    return map_x.reshape(bh, bw), map_y.reshape(bh, bw)
