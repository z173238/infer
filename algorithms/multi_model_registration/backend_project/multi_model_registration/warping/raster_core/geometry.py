"""控制点、坐标、输出网格与栅格资源估计。"""

import os
import math
import shutil
import cv2
import numpy as np
from multi_model_registration.common.geospatial import create_coordinate_transformation
from multi_model_registration.common.geospatial import estimate_pixel_axis_sizes_m
from multi_model_registration.common.geospatial import projections_match
from multi_model_registration.common.geospatial import spatial_reference_from_user_input
from multi_model_registration.common.geospatial import transform_point
from tqdm import tqdm
from .gdal_runtime import gdal
from .contracts import (
    WarpModelError,
    _WarpGridSpec,
)

class GdalProgress(object):
    def __init__(self, desc="Processing"):
        self.pbar = tqdm(total=100, desc=f"[Warper] {desc}", unit="%")
        self.last_progress = 0

    def gdal_callback(self, pct, message, user_data):
        current_progress = int(pct * 100)
        if current_progress > self.last_progress:
            self.pbar.update(current_progress - self.last_progress)
            self.last_progress = current_progress
        return 1

    def finish(self):
        if self.last_progress < 100:
            self.pbar.update(100 - self.last_progress)
        self.pbar.close()

def pixel2world(x, y, gt):
    geo_x = gt[0] + x * gt[1] + y * gt[2]
    geo_y = gt[3] + x * gt[4] + y * gt[5]
    return geo_x, geo_y

def _poly3_design_matrix(points):
    """在归一化像素坐标中构建三次多项式设计矩阵。"""
    points = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    center = np.mean(points, axis=0)
    scale = np.maximum(np.ptp(points, axis=0) * 0.5, 1.0)
    normalized = (points - center) / scale
    x, y = normalized[:, 0], normalized[:, 1]
    return np.column_stack((
        np.ones_like(x),
        x, y,
        x * x, x * y, y * y,
        x * x * x, x * x * y, x * y * y, y * y * y,
    ))

def _validate_warp_controls(
    src_points,
    ref_points,
    warp_method,
    stage,
    *,
    poly3_max_condition=1e12,
):
    """在每次去重/采样后验证数量、唯一性和 POLY3 可解性。"""
    src = np.asarray(src_points, dtype=np.float64).reshape(-1, 2)
    ref = np.asarray(ref_points, dtype=np.float64).reshape(-1, 2)
    if len(src) != len(ref):
        raise WarpModelError(f"{stage}: control-array length mismatch")
    finite = np.isfinite(src).all(axis=1) & np.isfinite(ref).all(axis=1)
    src, ref = src[finite], ref[finite]
    minimum = 10 if str(warp_method).upper() == "POLY3" else 4
    if len(src) < minimum:
        raise WarpModelError(
            f"{stage}: {warp_method} requires at least {minimum} controls; got {len(src)}"
        )
    unique_src = len(np.unique(np.round(src, 6), axis=0))
    unique_ref = len(np.unique(np.round(ref, 6), axis=0))
    if unique_src < minimum:
        raise WarpModelError(
            f"{stage}: insufficient unique source controls ({unique_src}/{minimum})"
        )
    if unique_ref < minimum:
        raise WarpModelError(
            f"{stage}: insufficient unique reference controls ({unique_ref}/{minimum})"
        )
    if str(warp_method).upper() == "POLY3":
        design = _poly3_design_matrix(src)
        rank = int(np.linalg.matrix_rank(design))
        if rank < 10:
            raise WarpModelError(
                f"{stage}: POLY3 control geometry is rank-deficient: rank={rank}/10"
            )
        condition = float(np.linalg.cond(design))
        if not math.isfinite(condition) or condition > float(poly3_max_condition):
            raise WarpModelError(
                f"{stage}: POLY3 design is ill-conditioned: "
                f"condition={condition:.3e}, limit={float(poly3_max_condition):.3e}"
            )
    return src, ref

def _stable_reference_pixel_groups(points):
    """按参考像素格 floor(x + 0.5) 分组，并保持首次出现顺序。"""
    points = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    cell_keys = np.floor(points + 0.5).astype(np.int64)
    groups = {}
    for index, key in enumerate(cell_keys):
        groups.setdefault((int(key[0]), int(key[1])), []).append(index)
    return [np.asarray(indices, dtype=np.int64) for indices in groups.values()]

def _validate_rounded_reference_duplicate_mappings(
    ref_rounded,
    ref_points,
    src_points,
    H_global,
    *,
    source_conflict_tolerance_px,
    model_inlier_p95_px,
    source_raster_size,
):
    """验证 TRI rounded-reference 重复组，同时保持 aa9299b1 的首次索引结果。

    正常重复点仍由后续 ``np.unique(..., return_index=True)`` 保留第一个；普通的
    多尺度映射差异只告警，只有接近无穷的灾难性源坐标才 fail-closed。
    """
    keys = np.asarray(ref_rounded, dtype=np.int64).reshape(-1, 2)
    ref = np.asarray(ref_points, dtype=np.float64).reshape(-1, 2)
    src = np.asarray(src_points, dtype=np.float64).reshape(-1, 2)
    H = np.asarray(H_global, dtype=np.float64)
    if len(keys) != len(ref) or len(keys) != len(src):
        raise ValueError("TRI duplicate validation requires aligned controls")
    if H.shape != (3, 3) or not np.isfinite(H).all():
        raise WarpModelError(
            "TRI duplicate validation requires a finite 3x3 global model"
        )
    tolerance = float(source_conflict_tolerance_px)
    if not math.isfinite(tolerance) or tolerance < 0:
        raise ValueError(
            "WARP_SOURCE_CONFLICT_TOLERANCE_PX must be finite and non-negative"
        )
    inlier_p95 = float(model_inlier_p95_px)
    if not math.isfinite(inlier_p95) or inlier_p95 < 0:
        raise WarpModelError(
            "TRI duplicate validation requires a finite non-negative "
            "global-model inlier p95"
        )
    source_width, source_height = (
        float(value) for value in source_raster_size
    )
    if (
        not math.isfinite(source_width)
        or not math.isfinite(source_height)
        or source_width <= 0
        or source_height <= 0
    ):
        raise ValueError(
            "TRI duplicate validation requires a positive finite source size"
        )
    # Duplicate controls are discarded by the unchanged 06038e6d first-index
    # rule before mesh construction. Only finite values that are many raster
    # extents away can indicate the near-infinite coordinate bug this guard is
    # intended to catch. Normal multi-scale disagreement is diagnostic only.
    catastrophic_limit = max(
        1_000_000.0,
        4.0 * math.hypot(source_width, source_height),
    )
    probe_points = np.concatenate(
        (
            ref,
            ref + np.asarray([1.0, 0.0], dtype=np.float64),
            ref + np.asarray([0.0, 1.0], dtype=np.float64),
        ),
        axis=0,
    )
    homogeneous = np.column_stack(
        (probe_points, np.ones(len(probe_points), dtype=np.float64))
    )
    projected_h = homogeneous @ H.T
    denominators = projected_h[:, 2]
    if (
        not np.isfinite(projected_h).all()
        or np.any(np.abs(denominators) < 1e-8)
    ):
        raise WarpModelError(
            "TRI duplicate validation encountered an invalid global projection"
        )
    projected_all = projected_h[:, :2] / denominators[:, None]
    projected, projected_x_step, projected_y_step = np.split(
        projected_all, 3
    )
    pixel_footprints = np.maximum(
        np.linalg.norm(projected_x_step - projected, axis=1),
        np.linalg.norm(projected_y_step - projected, axis=1),
    )
    residuals = src - projected

    groups = {}
    for index, key in enumerate(keys):
        groups.setdefault((int(key[0]), int(key[1])), []).append(index)
    soft_conflict_groups = 0
    soft_conflict_key = None
    soft_conflict_distance = 0.0
    soft_conflict_allowance = 0.0
    for key, indices in groups.items():
        if len(indices) < 2:
            continue
        group_indices = np.asarray(indices, dtype=np.int64)
        group_projected = projected[group_indices]
        group_residuals = residuals[group_indices]
        group_pixel_footprints = pixel_footprints[group_indices]
        worst_excess = -math.inf
        worst_residual_distance = 0.0
        worst_model_allowance = 0.0
        for offset in range(len(group_indices) - 1):
            residual_distances = np.linalg.norm(
                group_residuals[offset + 1 :] - group_residuals[offset],
                axis=1,
            )
            expected_distances = np.linalg.norm(
                group_projected[offset + 1 :] - group_projected[offset],
                axis=1,
            )
            # rounded-reference 去重本身具有一个参考像素的量化不确定性。即使两个
            # 候选的浮点参考坐标完全相同，也允许一个参考像素在源图中的实际足迹；
            # 这对高低分辨率影像（例如 1:16）尤为重要。
            model_allowances = np.maximum(
                expected_distances,
                np.maximum(
                    group_pixel_footprints[offset],
                    group_pixel_footprints[offset + 1 :],
                ),
            )
            # 不同金字塔层级可能在同一参考像素上产生略有差异的源坐标。两个合法
            # 候选的残差差值可达到单点 RANSAC 内点误差的数倍，因此额外使用最终
            # 全局模型的实际 inlier p95 建立任务自适应噪声预算。该预算只参与
            # fail-closed 校验，不改变 aa9299b1 的首次索引去重结果。
            model_allowances = model_allowances + 3.0 * inlier_p95
            excess = residual_distances - model_allowances - tolerance
            if len(excess):
                worst_index = int(np.argmax(excess))
                if float(excess[worst_index]) > worst_excess:
                    worst_excess = float(excess[worst_index])
                    worst_residual_distance = float(
                        residual_distances[worst_index]
                    )
                    worst_model_allowance = float(
                        model_allowances[worst_index]
                    )
        if worst_residual_distance > catastrophic_limit:
            raise WarpModelError(
                "TRI duplicate reference control is catastrophically invalid: "
                f"rounded_ref={key}, controls={len(indices)}, "
                f"residual_distance={worst_residual_distance:.6g}px, "
                f"catastrophic_limit={catastrophic_limit:.6g}px"
            )
        if worst_excess > 0.0:
            soft_conflict_groups += 1
            if worst_residual_distance > soft_conflict_distance:
                soft_conflict_key = key
                soft_conflict_distance = worst_residual_distance
                soft_conflict_allowance = worst_model_allowance
    if soft_conflict_groups:
        print(
            "[Warper-TRI Warning] Preserving finite duplicate-control "
            f"disagreement in {soft_conflict_groups} group(s); "
            f"worst_rounded_ref={soft_conflict_key}, "
            f"residual_distance={soft_conflict_distance:.6g}px, "
            f"legacy_allowance={soft_conflict_allowance + tolerance:.6g}px, "
            f"catastrophic_limit={catastrophic_limit:.6g}px. "
        )

def _resolve_duplicate_warp_controls(
    src_points,
    ref_points,
    *,
    source_conflict_tolerance_px,
):
    """分别按源/参考像素单位合并近重复点并拒绝冲突组。"""
    src = np.asarray(src_points, dtype=np.float64).reshape(-1, 2)
    ref = np.asarray(ref_points, dtype=np.float64).reshape(-1, 2)
    source_tolerance = float(source_conflict_tolerance_px)
    if not math.isfinite(source_tolerance) or source_tolerance < 0:
        raise ValueError(
            "WARP_SOURCE_CONFLICT_TOLERANCE_PX must be finite and non-negative"
        )

    def merge_by_key(key_points, other_points, label, conflict_tolerance):
        if len(key_points) == 0:
            return np.empty((0, 2)), np.empty((0, 2))
        merged_key = []
        merged_other = []
        rejected_groups = 0
        rejected_points = 0
        for indices in _stable_reference_pixel_groups(key_points):
            group_other = other_points[indices]
            if len(indices) > 1:
                differences = group_other[:, None, :] - group_other[None, :, :]
                spread = float(np.max(np.linalg.norm(differences, axis=2)))
            else:
                spread = 0.0
            if spread > conflict_tolerance:
                rejected_groups += 1
                rejected_points += len(indices)
                continue
            merged_key.append(np.median(key_points[indices], axis=0))
            merged_other.append(np.median(group_other, axis=0))
        if rejected_groups:
            print(
                f"[Warper Warning] Rejected {rejected_points} controls from "
                f"{rejected_groups} conflicting duplicate {label} groups "
                f"(opposite_tolerance={conflict_tolerance:g}px)."
            )
        if not merged_key:
            return np.empty((0, 2)), np.empty((0, 2))
        return np.asarray(merged_key), np.asarray(merged_other)

    # 源近重复组比较参考像素距离；参考近重复组比较源像素距离。
    ref, src = merge_by_key(
        ref,
        src,
        "reference",
        source_tolerance,
    )
    src, ref = merge_by_key(
        src,
        ref,
        "source",
        source_tolerance,
    )
    return src, ref

def _reference_points_to_metric(
    points_ref, ref_gt, ref_proj, img_w, img_h, *, strict_crs=True
):
    """将参考像素点映射到局部米制平面；地理 CRS 使用局部 AEQD。"""
    points = np.asarray(points_ref, dtype=np.float64).reshape(-1, 2)
    world = np.asarray(
        [pixel2world(point[0], point[1], ref_gt) for point in points],
        dtype=np.float64,
    )
    origin = np.asarray(pixel2world(img_w * 0.5, img_h * 0.5, ref_gt))
    try:
        srs = spatial_reference_from_user_input(ref_proj)
        if srs.IsProjected():
            unit = float(srs.GetLinearUnits() or 1.0)
            return (world - origin) * unit
        if not srs.IsGeographic():
            raise ValueError("reference CRS is neither projected nor geographic")
        to_wgs84 = create_coordinate_transformation(ref_proj, "EPSG:4326")
        center_lon, center_lat = transform_point(
            to_wgs84, float(origin[0]), float(origin[1])
        )
        world_wgs84 = np.asarray(
            [transform_point(to_wgs84, x, y) for x, y in world],
            dtype=np.float64,
        )
        # 在经纬度统一到 WGS84 后消除跨 180 度经线的数值跳变。
        world_wgs84[:, 0] = center_lon + (
            (world_wgs84[:, 0] - center_lon + 180.0) % 360.0 - 180.0
        )
        local_aeqd = (
            f"+proj=aeqd +lat_0={center_lat:.15g} +lon_0={center_lon:.15g} "
            "+datum=WGS84 +units=m +no_defs"
        )
        to_metric = create_coordinate_transformation("EPSG:4326", local_aeqd)
        metric = np.asarray(
            [transform_point(to_metric, x, y) for x, y in world_wgs84],
            dtype=np.float64,
        )
        if not np.isfinite(metric).all():
            raise ValueError("local AEQD transformation returned NaN/Inf")
        return metric
    except ValueError as exc:
        if strict_crs:
            raise WarpModelError(
                f"Physical sampling requires a valid reference CRS: {exc}"
            ) from exc
        axis_sizes = _pixel_axis_lengths(ref_gt)
        dx = world[:, 0] - origin[0]
        dy = world[:, 1] - origin[1]
        unit_x = unit_y = 1.0
        if max(axis_sizes) <= 0.1:
            unit_x = 111320.0 * max(0.01, abs(math.cos(math.radians(origin[1]))))
            unit_y = 110540.0
        return np.column_stack((dx * unit_x, dy * unit_y))

def smart_spatial_sampling(pts_src, pts_ref, img_w, img_h, target_points, ref_gt, ref_proj=None, adaptive=True,
                           base_density_pts=5, base_density_size_m=50.0,
                           strict_physical_crs=True):
    original_count = len(pts_src)
    print(f"[Sampling] Mode: Geo-Grid & Density Conservation | Original: {original_count} | Target: {target_points}")
    if original_count == 0:
        return pts_src, pts_ref

    # 标准 north-up 栅格必须保持 aa9299b1 的像素网格公式。该公式既是当前
    # 精度基准，也避免局部投影/凸包的细微舍入改变控制点集合和后续 TRI 窗口。
    # 旋转或剪切栅格无法拆成两个独立像素轴，仍走下方完整 GeoTransform 路径。
    if _is_standard_north_up(ref_gt):
        axis_sizes_m = estimate_pixel_axis_sizes_m(
            ref_gt,
            ref_proj,
            img_w,
            img_h,
            assume_small_unprojected_is_geographic=True,
        )
        if axis_sizes_m is None:
            raise WarpModelError(
                "Cannot estimate physical reference pixel-axis sizes"
            )
        res_x_m = max(float(axis_sizes_m[0]), 1e-6)
        res_y_m = max(float(axis_sizes_m[1]), 1e-6)
        if adaptive:
            min_x_px, min_y_px = np.min(pts_ref, axis=0)
            max_x_px, max_y_px = np.max(pts_ref, axis=0)
            valid_w_m = max(max_x_px - min_x_px, 1) * res_x_m
            valid_h_m = max(max_y_px - min_y_px, 1) * res_y_m
        else:
            valid_w_m = max(img_w, 1) * res_x_m
            valid_h_m = max(img_h, 1) * res_y_m
        valid_area_sqm = valid_w_m * valid_h_m
        expected_grids = max(1, int(target_points / 1.5))
        physical_grid_size_m = max(
            math.sqrt(valid_area_sqm / expected_grids),
            base_density_size_m,
        )
        area_ratio = (physical_grid_size_m / base_density_size_m) ** 2
        dynamic_max_pts_per_grid = max(
            1, int(base_density_pts * area_ratio)
        )
        grid_size_x_px = max(1, int(physical_grid_size_m / res_x_m))
        grid_size_y_px = max(1, int(physical_grid_size_m / res_y_m))
        print(
            f"[Sampling] Density Rule: <= {base_density_pts} pts / "
            f"{base_density_size_m}x{base_density_size_m}m"
        )
        print(
            f"[Sampling] Base Geo-Grid: {physical_grid_size_m:.1f}m "
            f"-> Dynamic Cap: {dynamic_max_pts_per_grid} pts/grid"
        )
        print(
            f"[Sampling] Pixel Grid   : {grid_size_x_px} x "
            f"{grid_size_y_px} px (aa9299b1 common path)"
        )
        grid_cols = (pts_ref[:, 0] // grid_size_x_px).astype(np.int64)
        grid_rows = (pts_ref[:, 1] // grid_size_y_px).astype(np.int64)
        if len(grid_cols) == 0:
            return pts_src, pts_ref
        max_col = np.max(grid_cols) + 1
        grid_ids = grid_rows * max_col + grid_cols
        grid_counts = {}
        ranks = np.zeros(original_count, dtype=np.int32)
        for index in range(original_count):
            grid_id = grid_ids[index]
            count = grid_counts.get(grid_id, 0)
            ranks[index] = count
            grid_counts[grid_id] = count + 1
        if original_count <= target_points:
            cutoff_rank = dynamic_max_pts_per_grid - 1
            print("[Sampling] Under target quota. Enforcing density cap.")
        else:
            sorted_indices = np.argsort(ranks, kind="mergesort")
            computed_cutoff = ranks[sorted_indices[target_points - 1]]
            cutoff_rank = min(
                computed_cutoff, dynamic_max_pts_per_grid - 1
            )
        final_indices = np.where(ranks <= cutoff_rank)[0]
        print(
            f"[Sampling] Final Selected: {len(final_indices)} points "
            f"(Cutoff Rank: {cutoff_rank})"
        )
        return pts_src[final_indices], pts_ref[final_indices]

    # 直接使用完整 GeoTransform 映射到局部米制坐标，不能把剪切网格拆成两个
    # 独立的“米/像素”标量，否则相邻物理格会被错误合并。
    metric_with_origin = _reference_points_to_metric(
        np.vstack((
            np.asarray(pts_ref, dtype=np.float64).reshape(-1, 2),
            np.asarray([[0.0, 0.0]], dtype=np.float64),
        )),
        ref_gt, ref_proj, img_w, img_h,
        strict_crs=strict_physical_crs,
    )
    metric_points = metric_with_origin[:-1]
    metric_origin = metric_with_origin[-1]

    # =================================================
    # 2. 计算真实物理覆盖面积
    #    adaptive=True  使用控制点米制凸包；adaptive=False 使用完整像元
    #    平行四边形面积，均不会把剪切/旋转轴误当成正交矩形。
    # =================================================
    if adaptive:
        if len(metric_points) >= 3:
            hull = cv2.convexHull(metric_points.astype(np.float32).reshape(-1, 1, 2))
            valid_area_sqm = abs(float(cv2.contourArea(hull)))
        else:
            valid_area_sqm = 0.0
    else:
        full_metric = _reference_points_to_metric(
            np.asarray([[0, 0], [img_w, 0], [img_w, img_h], [0, img_h]]),
            ref_gt,
            ref_proj,
            img_w,
            img_h,
            strict_crs=strict_physical_crs,
        )
        x, y = full_metric[:, 0], full_metric[:, 1]
        valid_area_sqm = 0.5 * abs(
            float(np.sum(x * np.roll(y, -1) - y * np.roll(x, -1)))
        )
    valid_area_sqm = max(valid_area_sqm, 1.0)
    # =================================================
    # 3. 动态推导物理网格与每格容量上限
    # =================================================
    # 预估分格数量，期望每个格子分担约 1.5 个点。
    expected_grids = max(1, int(target_points / 1.5))
    physical_grid_size_m = math.sqrt(valid_area_sqm / expected_grids)
    physical_grid_size_m = max(physical_grid_size_m, base_density_size_m)
    area_ratio = (physical_grid_size_m / base_density_size_m) ** 2
    dynamic_max_pts_per_grid = max(1, int(base_density_pts * area_ratio))

    print(f"[Sampling] Density Rule: <= {base_density_pts} pts / {base_density_size_m}x{base_density_size_m}m")
    print(f"[Sampling] Base Geo-Grid: {physical_grid_size_m:.1f}m -> Dynamic Cap: {dynamic_max_pts_per_grid} pts/grid")
    print("[Sampling] Grid Mapping : full GeoTransform -> local metric plane")

    # =================================================
    # 4. 将参考点映射到物理网格
    # =================================================
    # 网格锚点固定为参考影像像素原点对应的 metric 原点，保持 aa9299b1
    # common path 的 cell id、rank 与采样顺序。
    shifted_metric = metric_points - metric_origin
    grid_cols = np.floor(shifted_metric[:, 0] / physical_grid_size_m).astype(np.int64)
    grid_rows = np.floor(shifted_metric[:, 1] / physical_grid_size_m).astype(np.int64)
    if len(grid_cols) > 0:
        min_col = int(np.min(grid_cols))
        min_row = int(np.min(grid_rows))
        max_col = int(np.max(grid_cols))
        column_span = max_col - min_col + 1
    else:
        return pts_src, pts_ref
    grid_ids = (grid_rows - min_row) * column_span + (grid_cols - min_col)
    grid_counts = {}
    ranks = np.zeros(original_count, dtype=np.int32)
    for i in range(original_count):
        gid = grid_ids[i]
        count = grid_counts.get(gid, 0)
        ranks[i] = count
        grid_counts[gid] = count + 1

    # =================================================
    # 5. 整层录取 + 动态密度兜底
    # =================================================
    if original_count <= target_points:
        cutoff_rank = dynamic_max_pts_per_grid - 1
        print(f"[Sampling] Under target quota. Enforcing density cap.")
    else:
        sorted_indices = np.argsort(ranks, kind='mergesort')
        computed_cutoff = ranks[sorted_indices[target_points - 1]]
        cutoff_rank = min(computed_cutoff, dynamic_max_pts_per_grid - 1)
    valid_mask = ranks <= cutoff_rank
    final_indices = np.where(valid_mask)[0]
    print(f"[Sampling] Final Selected: {len(final_indices)} points (Cutoff Rank: {cutoff_rank})")
    return pts_src[final_indices], pts_ref[final_indices]

def _preserve_tri_control_set(pts_src, pts_ref, requested_target_points):
    """TRI 保留全部可靠且唯一的控制点，不把面积估算值当作硬裁剪配额。

    Matcher 已完成质量过滤，进入这里前又完成了有限值检查和参考像素去重。
    TRI 后续会把散点残差正则化到固定规则网格，因此常规缩点不会减少 block
    热路径的计算量，反而会丢失局部形变约束。极端冲突点仍由重复映射校验、
    全局模型校验和局部三角形校验 fail-closed，不能通过静默减点掩盖。
    """
    src = np.asarray(pts_src, dtype=np.float64).reshape(-1, 2)
    ref = np.asarray(pts_ref, dtype=np.float64).reshape(-1, 2)
    if len(src) != len(ref):
        raise WarpModelError(
            "TRI precision-preserving control selection requires aligned arrays"
        )
    requested = int(requested_target_points)
    quota_note = (
        "not applied"
        if requested < len(src)
        else "already above available controls"
    )
    print(
        "[Sampling] TRI precision-preserving mode | "
        f"Reliable unique controls: {len(src)} | "
        f"Requested quota: {requested} ({quota_note})"
    )
    return src, ref

def _validate_output_shape(width, height, max_pixels, *, stage, bounds_source):
    """验证输出尺寸；只有正整数配额才限制经过验证的正常大图。"""
    width = int(width)
    height = int(height)
    if width <= 0 or height <= 0:
        raise RuntimeError(
            f"{stage} output bounds are invalid: "
            f"source={bounds_source}, size={width}x{height}"
        )

    pixel_count = width * height
    max_pixels = int(max_pixels or 0)
    if max_pixels < 0:
        raise ValueError("WARP_MAX_OUTPUT_PIXELS must be 0 or a positive integer")
    if max_pixels > 0 and pixel_count > max_pixels:
        raise RuntimeError(
            f"{stage} output exceeds the explicitly configured resource cap: "
            f"source={bounds_source}, size={width}x{height}, "
            f"pixels={pixel_count}, limit={max_pixels}"
        )
    return pixel_count

def _is_standard_north_up(geotransform):
    return bool(
        geotransform
        and float(geotransform[1]) > 0.0
        and float(geotransform[5]) < 0.0
        and abs(float(geotransform[2])) < 1e-12
        and abs(float(geotransform[4])) < 1e-12
    )

def _pixel_axis_lengths(geotransform):
    x_size = math.hypot(float(geotransform[1]), float(geotransform[4]))
    y_size = math.hypot(float(geotransform[2]), float(geotransform[5]))
    if not math.isfinite(x_size) or not math.isfinite(y_size) or x_size <= 0 or y_size <= 0:
        raise WarpModelError("GeoTransform contains invalid pixel axis vectors")
    return x_size, y_size

def _source_pixel_size_in_reference_crs(
    src_gt,
    src_proj,
    src_width,
    src_height,
    ref_proj,
):
    """在源影像中心把两个像素轴向量转换到参考 CRS 后量取长度。"""
    center_x = float(src_width) * 0.5
    center_y = float(src_height) * 0.5
    source_points = (
        pixel2world(center_x, center_y, src_gt),
        pixel2world(center_x + 1.0, center_y, src_gt),
        pixel2world(center_x, center_y + 1.0, src_gt),
    )

    source_missing = not src_proj or not str(src_proj).strip()
    target_missing = not ref_proj or not str(ref_proj).strip()
    if source_missing or target_missing:
        if source_missing and target_missing:
            transformed = source_points
        else:
            raise WarpModelError(
                "Cannot preserve source GSD across CRS because one projection is missing"
            )
    else:
        transformation = create_coordinate_transformation(src_proj, ref_proj)
        transformed = tuple(
            transform_point(transformation, point[0], point[1])
            for point in source_points
        )

    origin, x_neighbor, y_neighbor = transformed
    x_res = math.hypot(x_neighbor[0] - origin[0], x_neighbor[1] - origin[1])
    y_res = math.hypot(y_neighbor[0] - origin[0], y_neighbor[1] - origin[1])
    if not math.isfinite(x_res) or not math.isfinite(y_res) or x_res <= 0 or y_res <= 0:
        raise WarpModelError("Source pixel size in reference CRS is invalid")
    return x_res, y_res

def _transform_geo_points_to_reference(points, source_proj, reference_proj):
    """把源地理坐标统一转换到参考 CRS，禁止跨 CRS 数值直接混算。"""
    points = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    if not np.isfinite(points).all():
        raise WarpModelError("Source geographic coordinates contain NaN/Inf")
    if projections_match(source_proj, reference_proj):
        return points.copy()
    if not source_proj or not str(source_proj).strip():
        raise WarpModelError("Source CRS is required for cross-CRS GDAL warp")
    if not reference_proj or not str(reference_proj).strip():
        raise WarpModelError("Reference CRS is required for cross-CRS GDAL warp")
    transformation = create_coordinate_transformation(source_proj, reference_proj)
    transformed = np.asarray(
        [transform_point(transformation, point[0], point[1]) for point in points],
        dtype=np.float64,
    )
    if transformed.shape != points.shape or not np.isfinite(transformed).all():
        raise WarpModelError("Cross-CRS transformation returned invalid coordinates")
    return transformed

def _reference_extent_corners(ref_gt, ref_width, ref_height):
    """返回参考影像四角地理坐标；旋转/剪切网格不能只使用对角两点。"""
    return np.asarray(
        [
            pixel2world(0, 0, ref_gt),
            pixel2world(ref_width, 0, ref_gt),
            pixel2world(ref_width, ref_height, ref_gt),
            pixel2world(0, ref_height, ref_gt),
        ],
        dtype=np.float64,
    )

def _axis_aligned_geo_bounds(points):
    """为 GDAL north-up 输出计算有限的轴对齐地理包围盒。"""
    points = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    if len(points) == 0 or not np.isfinite(points).all():
        raise WarpModelError("Cannot derive geographic bounds from invalid points")
    lower = np.min(points, axis=0)
    upper = np.max(points, axis=0)
    if np.any(upper <= lower):
        raise WarpModelError("Geographic bounds are empty or degenerate")
    return [float(lower[0]), float(lower[1]), float(upper[0]), float(upper[1])]

def _reference_pixel_points(points_geo, ref_gt):
    """把参考 CRS 地理坐标精确换算为浮点参考像素坐标。"""
    points = np.asarray(points_geo, dtype=np.float64).reshape(-1, 2)
    axis_matrix = np.asarray(
        [[float(ref_gt[1]), float(ref_gt[2])], [float(ref_gt[4]), float(ref_gt[5])]],
        dtype=np.float64,
    )
    determinant = float(np.linalg.det(axis_matrix))
    if not math.isfinite(determinant) or abs(determinant) < 1e-18:
        raise WarpModelError("Reference GeoTransform is singular")
    pixel_points = (points - np.asarray([ref_gt[0], ref_gt[3]], dtype=np.float64)) @ np.linalg.inv(axis_matrix).T
    if not np.isfinite(pixel_points).all():
        raise WarpModelError("Reference pixel coordinates contain NaN/Inf")
    return pixel_points

def _reference_pixel_window(points_geo, ref_gt):
    """把参考 CRS 地理坐标换算为覆盖它们的整数参考像素窗口。"""
    pixel_points = _reference_pixel_points(points_geo, ref_gt)
    nearest_integer = np.rint(pixel_points)
    pixel_points = np.where(
        np.abs(pixel_points - nearest_integer) <= 1e-9,
        nearest_integer,
        pixel_points,
    )
    minimum = np.floor(np.min(pixel_points, axis=0)).astype(np.int64)
    maximum = np.ceil(np.max(pixel_points, axis=0)).astype(np.int64)
    if np.any(maximum <= minimum):
        raise WarpModelError("Reference pixel window is empty or degenerate")
    return int(minimum[0]), int(minimum[1]), int(maximum[0]), int(maximum[1])

def _shift_geotransform(geotransform, pixel_x, pixel_y):
    """保持完整六参数像素轴，仅把网格原点平移到指定参考像素。"""
    shifted = list(geotransform)
    shifted[0], shifted[3] = pixel2world(pixel_x, pixel_y, geotransform)
    return tuple(float(value) for value in shifted)

def _create_gcp_vrt(src_path, gcps, reference_projection):
    """创建显式声明参考 CRS 的 GCP VRT，供 bounds 与实际 Warp 共同复用。"""
    source_ds = gdal.Open(src_path)
    if source_ds is None:
        raise WarpModelError(f"Cannot open source image for GCP warp: {src_path}")
    vrt_ds = gdal.Translate(
        "", source_ds, format="VRT", GCPs=gcps, outputSRS=reference_projection
    )
    if vrt_ds is None:
        raise WarpModelError("Cannot create GCP VRT")
    gcp_projection = vrt_ds.GetGCPProjection()
    if not projections_match(gcp_projection, reference_projection):
        set_gcp_error = vrt_ds.SetGCPs(gcps, reference_projection)
        if set_gcp_error not in (None, 0):
            raise WarpModelError("Failed to assign reference CRS to GCP VRT")
    return source_ds, vrt_ds

def _transform_gdal_points(transformer, samples):
    """兼容不同 GDAL Python binding 的批量 transformer 返回格式。"""
    samples = np.asarray(samples, dtype=np.float64).reshape(-1, 2)
    result = transformer.TransformPoints(
        False, [(float(x), float(y), 0.0) for x, y in samples]
    )
    if not isinstance(result, tuple) or len(result) != 2:
        raise WarpModelError("GDAL polynomial transformer returned an unknown result")
    first, second = result

    def looks_like_points(value):
        try:
            return len(value) == len(samples) and len(value[0]) >= 2
        except (TypeError, IndexError):
            return False

    if looks_like_points(first):
        transformed, success = first, second
    elif looks_like_points(second):
        transformed, success = second, first
    else:
        raise WarpModelError("GDAL polynomial transformer returned no point array")
    transformed = np.asarray(transformed, dtype=np.float64)[:, :2]
    success = np.asarray(success)
    if success.ndim == 0:
        success = np.full(len(samples), bool(success), dtype=bool)
    else:
        success = success.reshape(-1).astype(bool)
    if len(success) != len(samples) or transformed.shape != samples.shape:
        raise WarpModelError("GDAL polynomial transformer returned inconsistent arrays")
    valid = success & np.isfinite(transformed).all(axis=1)
    valid_ratio = float(np.count_nonzero(valid)) / max(len(samples), 1)
    if valid_ratio < 0.95:
        raise WarpModelError(
            "GDAL polynomial transformer dense-sample success rate is too low: "
            f"{valid_ratio:.2%}"
        )
    return transformed[valid]

def _adaptive_gdal_polynomial_bounds(
    vrt_ds,
    reference_projection,
    reference_geotransform,
    width,
    height,
    convergence_px,
    max_level,
):
    """逐级加密同一 GDAL POLY3 模型，边界和曲率同时收敛后才接受。"""
    convergence_px = float(convergence_px)
    max_level = int(max_level)
    if not math.isfinite(convergence_px) or convergence_px <= 0:
        raise ValueError("POLY3_BOUNDS_CONVERGENCE_PX must be finite and positive")
    if max_level < 5 or max_level > 10:
        raise ValueError("POLY3_BOUNDS_MAX_LEVEL must be within [5, 10]")
    transformer = gdal.Transformer(
        vrt_ds,
        None,
        [
            "METHOD=GCP_POLYNOMIAL",
            "MAX_GCP_ORDER=3",
            f"DST_SRS={reference_projection}",
        ],
    )
    if transformer is None:
        raise WarpModelError("GDAL polynomial transformer is unavailable")

    previous_bounds = None
    for level in range(4, max_level + 1):
        point_count = (1 << level) + 1
        xs = np.linspace(0.0, float(width), point_count)
        ys = np.linspace(0.0, float(height), point_count)
        xx, yy = np.meshgrid(xs, ys)
        samples = np.column_stack((xx.ravel(), yy.ravel()))
        transformed_geo = _transform_gdal_points(transformer, samples)
        if len(transformed_geo) != len(samples):
            raise WarpModelError(
                "POLY3 adaptive bounds require every refinement sample to transform"
            )
        transformed_pixel = _reference_pixel_points(
            transformed_geo, reference_geotransform
        ).reshape(point_count, point_count, 2)
        flat = transformed_pixel.reshape(-1, 2)
        bounds = np.asarray(
            [
                np.min(flat[:, 0]),
                np.min(flat[:, 1]),
                np.max(flat[:, 0]),
                np.max(flat[:, 1]),
            ],
            dtype=np.float64,
        )

        # 新一级的奇数行列就是上一层单元的中心/边中点。与双线性预测比较，
        # 可发现“边界数值暂时稳定、单元内部仍高曲率”的情况。
        curvature = math.inf
        if point_count >= 33:
            coarse = transformed_pixel[::2, ::2]
            centers = transformed_pixel[1::2, 1::2]
            center_prediction = 0.25 * (
                coarse[:-1, :-1]
                + coarse[1:, :-1]
                + coarse[:-1, 1:]
                + coarse[1:, 1:]
            )
            horizontal = transformed_pixel[::2, 1::2]
            horizontal_prediction = 0.5 * (coarse[:, :-1] + coarse[:, 1:])
            vertical = transformed_pixel[1::2, ::2]
            vertical_prediction = 0.5 * (coarse[:-1, :] + coarse[1:, :])
            curvature = max(
                float(np.max(np.linalg.norm(centers - center_prediction, axis=2))),
                float(np.max(np.linalg.norm(horizontal - horizontal_prediction, axis=2))),
                float(np.max(np.linalg.norm(vertical - vertical_prediction, axis=2))),
            )

        bounds_delta = math.inf
        if previous_bounds is not None:
            bounds_delta = float(np.max(np.abs(bounds - previous_bounds)))
        print(
            "[Warper-POLY3 Bounds] "
            f"level={level}, grid={point_count}x{point_count}, "
            f"bounds_delta={bounds_delta:.6g}px, curvature={curvature:.6g}px"
        )
        if bounds_delta <= convergence_px and curvature <= convergence_px:
            return bounds, level, curvature
        previous_bounds = bounds

    raise WarpModelError(
        "POLY3 adaptive bounds did not converge before "
        f"POLY3_BOUNDS_MAX_LEVEL={max_level}"
    )

def _resolve_warp_grid_spec(
    runtime_config,
    src_gt,
    src_proj,
    src_width,
    src_height,
    ref_gt,
    ref_proj,
    *,
    for_tri,
):
    requested = str(runtime_config.get("WARP_OUTPUT_GRID_MODE", "auto")).strip().lower()
    if requested not in {"auto", "source_gsd_in_reference_crs", "reference_grid"}:
        raise ValueError(
            "WARP_OUTPUT_GRID_MODE must be auto/source_gsd_in_reference_crs/reference_grid"
        )

    same_crs = projections_match(src_proj, ref_proj)
    if requested == "auto":
        mode = (
            "source_gsd_in_reference_crs"
            if same_crs and _is_standard_north_up(src_gt) and _is_standard_north_up(ref_gt)
            else "reference_grid"
        )
    else:
        mode = requested

    ref_x_res, ref_y_res = _pixel_axis_lengths(ref_gt)
    if mode == "reference_grid":
        return _WarpGridSpec(mode, ref_x_res, ref_y_res, 1.0, 1.0)

    if for_tri and not _is_standard_north_up(ref_gt):
        raise WarpModelError(
            "TRI source_gsd_in_reference_crs requires a standard north-up reference; "
            "use WARP_OUTPUT_GRID_MODE='reference_grid' for rotated/sheared grids"
        )
    output_x_res, output_y_res = _source_pixel_size_in_reference_crs(
        src_gt, src_proj, src_width, src_height, ref_proj
    )
    return _WarpGridSpec(
        mode,
        output_x_res,
        output_y_res,
        output_x_res / ref_x_res,
        output_y_res / ref_y_res,
    )

def _log_output_resource_estimate(
    output_path,
    width,
    height,
    bands,
    gdal_dtype,
    *,
    block_size,
    stage,
):
    pixel_count = int(width) * int(height)
    bytes_per_sample = max(1, int(math.ceil(gdal.GetDataTypeSize(gdal_dtype) / 8.0)))
    uncompressed_bytes = pixel_count * max(1, int(bands)) * bytes_per_sample
    blocks = math.ceil(int(width) / int(block_size)) * math.ceil(int(height) / int(block_size))
    output_dir = os.path.abspath(os.path.dirname(output_path) or ".")
    try:
        free_bytes = shutil.disk_usage(output_dir).free
        free_text = f"{free_bytes / (1024 ** 3):.2f} GiB"
    except OSError as exc:
        free_bytes = None
        free_text = f"unknown ({exc})"
    print(
        f"[{stage} Output Estimate] size={width}x{height}, pixels={pixel_count}, "
        f"bands={bands}, dtype={gdal.GetDataTypeName(gdal_dtype)}, "
        f"uncompressed={uncompressed_bytes / (1024 ** 3):.2f} GiB, "
        f"disk_free={free_text}, blocks={blocks}"
    )
    if free_bytes is not None and uncompressed_bytes > free_bytes:
        print(
            f"[{stage} Output Warning] Theoretical uncompressed size exceeds free disk; "
            "compression/SPARSE_OK may reduce actual usage, so execution continues."
        )
    return uncompressed_bytes

def _gtiff_creation_options(driver, num_threads, block_size=512):
    """优先 ZSTD；旧 GDAL/GTiff 未声明支持时兼容回退 DEFLATE。"""
    num_threads = int(num_threads)
    if num_threads <= 0:
        raise ValueError("WARP_GTIFF_THREADS must be a positive integer")
    block_size = int(block_size)
    if block_size <= 0 or block_size % 16 != 0:
        raise ValueError("GTiff block size must be a positive multiple of 16")
    metadata_key = getattr(gdal, "DMD_CREATIONOPTIONLIST", "DMD_CREATIONOPTIONLIST")
    option_list = (driver.GetMetadataItem(metadata_key) or "").upper()
    compression = "ZSTD" if "ZSTD" in option_list else "DEFLATE"
    if compression != "ZSTD":
        print("[Warper Compatibility] GTiff ZSTD unavailable; using DEFLATE.")
    options = [
        "TILED=YES",
        "BIGTIFF=YES",
        f"COMPRESS={compression}",
        f"NUM_THREADS={num_threads}",
        f"BLOCKXSIZE={block_size}",
        f"BLOCKYSIZE={block_size}",
        "SPARSE_OK=TRUE",
    ]
    if compression == "ZSTD":
        options.append("ZSTD_LEVEL=1")
    else:
        options.append("ZLEVEL=1")
    return options

def _write_band_window(band, data, xoff, yoff, label):
    """写入单个输出波段；任何 GDAL 错误码都按不完整输出处理。"""
    result = band.WriteArray(data, int(xoff), int(yoff))
    if result not in (None, 0):
        raise RuntimeError(f"{label} WriteArray failed with code {result}")

def _write_multiband_window(dataset, data, xoff, yoff):
    """Write a contiguous [C, H, W] block in one GDAL binding call."""
    array = np.asarray(data)
    if array.ndim == 2:
        array = array[np.newaxis, ...]
    if array.ndim != 3 or array.shape[0] <= 0:
        raise ValueError(
            f"Multiband write requires [C, H, W] data, got {array.shape}"
        )
    if not array.flags.c_contiguous:
        array = np.ascontiguousarray(array)
    result = dataset.WriteArray(
        array,
        int(xoff),
        int(yoff),
        band_list=list(range(1, int(array.shape[0]) + 1)),
        interleave="band",
    )
    if result not in (None, 0):
        raise RuntimeError(
            f"GDAL multiband WriteArray failed with code {result}"
        )
