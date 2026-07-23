"""TPS、POLY3、AFFINE、TRANSLATE 与统一 Warp 分派。"""

import os
import math
import uuid
from pathlib import Path
import cv2
import numpy as np
from multi_model_registration.common.geospatial import projections_match
from .gdal_runtime import gdal, gdal_array
from .contracts import (
    RasterOutputSpec,
    WarpModelError,
)
from .gdal_runtime import _temporary_gdal_options
from .geometry import (
    GdalProgress,
    _adaptive_gdal_polynomial_bounds,
    _axis_aligned_geo_bounds,
    _create_gcp_vrt,
    _gtiff_creation_options,
    _log_output_resource_estimate,
    _preserve_tri_control_set,
    _reference_extent_corners,
    _reference_pixel_points,
    _reference_pixel_window,
    _resolve_duplicate_warp_controls,
    _resolve_warp_grid_spec,
    _shift_geotransform,
    _transform_geo_points_to_reference,
    _validate_output_shape,
    _validate_warp_controls,
    pixel2world,
    smart_spatial_sampling,
)
from .gpu_runtime import _mair_cfg_int
from .publication import (
    _cleanup_raster_family,
    _dataset_output_spec,
    _nodata_equal,
    _preflight_raster_output_space,
    _validate_raster_metadata,
)
from .raster_semantics import (
    _log_source_nodata_sanitization,
    _resolve_output_nodata_values,
    _resolve_raster_semantics,
    _sanitize_source_nodata_values,
    _set_source_nodata_audit_metadata,
)
from .tri_mesh import (
    _control_point_fallback_bounds,
    _validate_base_model,
)
from .tri_warp import warp_with_triangulation


def _validate_inplace_gdal_warp_result(result):
    """验证向预创建 Dataset 写入时 ``gdal.Warp`` 的兼容返回值。

    不同 GDAL Python binding 可能返回非零状态码、True 或 Dataset 代理。
    这些返回值只用于判断执行状态；预创建的 ``destination_ds`` 始终是
    后续刷新、更新元数据和关闭时唯一可信的 Dataset 生命周期对象。
    """
    if result is None:
        raise RuntimeError(
            "gdal.Warp returned None while writing to a pre-created "
            "destination dataset"
        )

    if isinstance(result, (bool, int, np.integer)):
        if int(result) == 0:
            raise RuntimeError(
                "gdal.Warp returned a failure status while writing to "
                "the pre-created destination dataset"
            )
        return

    dataset_attributes = (
        "RasterXSize",
        "RasterYSize",
        "RasterCount",
        "GetRasterBand",
    )
    if all(hasattr(result, name) for name in dataset_attributes):
        return

    raise TypeError(
        "gdal.Warp returned an unsupported result type for an in-place warp: "
        f"{type(result).__name__}"
    )


def _flush_gdal_dataset_required(dataset, label):
    """严格刷新 GDAL Dataset，并兼容返回 None 或 CE_None 的 binding。"""
    if dataset is None:
        raise RuntimeError(f"{label} dataset is unavailable before FlushCache")

    try:
        result = dataset.FlushCache()
    except Exception as exc:
        raise RuntimeError(f"Failed to flush {label} dataset: {exc}") from exc

    if result not in (None, 0):
        raise RuntimeError(
            f"FlushCache failed for {label} dataset with status={result!r}"
        )

def warp_with_geocoords(src_path, img_ref, matches_src, matches_ref, output_path, tp_count,
                        ref_gt=None, ref_proj=None, is_adaptive=True, warp_method='TPS',
                        runtime_config=None, runtime_device=None,
                        tri_output_lattice_window=None):
    print(f"[Warper] Opening files and collecting metadata...")
    if runtime_config is None:
        raise ValueError("warp_with_geocoords requires an explicit RuntimeConfig")

    warp_method = str(warp_method).strip().upper()
    allowed_methods = {"TRI", "TPS", "POLY3", "AFFINE", "TRANSLATE"}
    if warp_method not in allowed_methods:
        raise ValueError(f"Unsupported WARP_METHOD={warp_method!r}")
    tp_count = int(tp_count)
    if tp_count <= 0:
        raise ValueError("target_points must be a positive integer")
    poly3_max_condition = float(
        runtime_config.get("POLY3_MAX_DESIGN_CONDITION", 1e12)
    )
    matches_src, matches_ref = _validate_warp_controls(
        matches_src,
        matches_ref,
        warp_method,
        "input cleanup",
        poly3_max_condition=poly3_max_condition,
    )
    tri_duplicate_validation_controls = None
    if warp_method == "TRI":
        # TRI common path 保持 aa9299b1 的确定性参考像素去重顺序；改变这里的
        # 分组/中位数策略会改变采样点集合、全局模型和局部网格，既影响精度，
        # 也会显著放大部分 block 的源读取窗口。
        ref_rounded = np.round(matches_ref).astype(np.int64)
        tri_duplicate_validation_controls = (
            ref_rounded,
            np.asarray(matches_ref, dtype=np.float64).copy(),
            np.asarray(matches_src, dtype=np.float64).copy(),
        )
        _, unique_indices = np.unique(
            ref_rounded, axis=0, return_index=True
        )
        if len(unique_indices) < len(matches_ref):
            print(
                f"[Warper] Removed {len(matches_ref) - len(unique_indices)} "
                "duplicate/overlapping reference points."
            )
            matches_src = matches_src[unique_indices]
            matches_ref = matches_ref[unique_indices]
    else:
        matches_src, matches_ref = _resolve_duplicate_warp_controls(
            matches_src,
            matches_ref,
            source_conflict_tolerance_px=runtime_config.get(
                "WARP_SOURCE_CONFLICT_TOLERANCE_PX", 1.0
            ),
        )
    matches_src, matches_ref = _validate_warp_controls(
        matches_src,
        matches_ref,
        warp_method,
        "reference-point deduplication",
        poly3_max_condition=poly3_max_condition,
    )

    # 1. 解析参考影像 (Ref) 信息
    # -------------------------------------------------------------
    try:
        if isinstance(img_ref, str):
            # === DISK 模式 ===
            print(f"[Warper] Reference source: DISK ({os.path.basename(img_ref)})")
            ds_ref = gdal.Open(img_ref)
            if ds_ref is None:
                raise ValueError(f"Cannot open reference file: {img_ref}")
            ref_w = ds_ref.RasterXSize
            ref_h = ds_ref.RasterYSize
            ref_proj_internal = ds_ref.GetProjection()
            ref_gt_internal = ds_ref.GetGeoTransform()
            ds_ref = None
        elif isinstance(img_ref, np.ndarray):
            # === RAM 模式 ===
            print(f"[Warper] Reference source: RAM (Array Shape: {img_ref.shape})")
            ref_h, ref_w = img_ref.shape[:2]
            if ref_gt is None or ref_proj is None:
                raise ValueError("[Error] RAM mode requires 'ref_gt' and 'ref_proj' arguments!")
            ref_proj_internal = ref_proj
            ref_gt_internal = ref_gt
        else:
            raise ValueError(f"[Error] Unknown reference image type: {type(img_ref)}")
    except Exception as e:
        raise RuntimeError(f"Failed to parse reference metadata: {e}") from e

    # ==================================================
    # 分支 1：TRI 模式（三角网仿射变换）
    # ==================================================
    if warp_method == 'TRI':
        # TRI 的 block 热路径由固定规则网格决定，常规缩点不会加速逐块变形；
        # 保留全部可靠控制点，以免损失局部形变约束。
        p_src, p_ref = _preserve_tri_control_set(
            matches_src,
            matches_ref,
            tp_count,
        )
        p_src, p_ref = _validate_warp_controls(
            p_src,
            p_ref,
            warp_method,
            "spatial sampling",
            poly3_max_condition=poly3_max_condition,
        )
        return warp_with_triangulation(
            src_path=src_path,
            img_ref=img_ref,
            matches_src=p_src,
            matches_ref=p_ref,
            output_path=output_path,
            ref_gt=ref_gt_internal,
            ref_proj=ref_proj_internal,
            block_size=int(runtime_config.get("WARP_BLOCK_SIZE", 1024)),
            runtime_config=runtime_config,
            runtime_device=runtime_device,
            duplicate_validation_controls=tri_duplicate_validation_controls,
            output_lattice_window=tri_output_lattice_window,
        )

    # ==================================================
    # 分支 2：GDAL Warp（TPS / POLY3 / AFFINE / TRANSLATE）
    # ==================================================
    # 2. 读取原图 (Source) 元数据（仅 GDAL Warp 分支需要）。
    try:
        ds_src_info = gdal.Open(src_path)
        if ds_src_info is None:
            raise RuntimeError(f"Cannot open source image: {src_path}")
        src_gt = ds_src_info.GetGeoTransform()
        src_proj = ds_src_info.GetProjection()
        src_width = ds_src_info.RasterXSize
        src_height = ds_src_info.RasterYSize
        src_datatype = ds_src_info.GetRasterBand(1).DataType
        src_bands_count = ds_src_info.RasterCount
        _, _, gdal_resample_algorithm = _resolve_raster_semantics(
            ds_src_info, runtime_config, for_tri=False
        )
        src_numpy_type = gdal_array.GDALTypeCodeToNumericTypeCode(src_datatype)
        if src_numpy_type is None:
            raise WarpModelError(
                f"GDAL dtype {gdal.GetDataTypeName(src_datatype)!r} cannot be "
                "mapped to a lossless NumPy dtype"
            )
        src_numpy_dtype = np.dtype(src_numpy_type)
        strict_source_nodata = bool(
            runtime_config.get("WARP_STRICT_SOURCE_NODATA", False)
        )
        raw_source_nodata = tuple(
            ds_src_info.GetRasterBand(index).GetNoDataValue()
            for index in range(1, src_bands_count + 1)
        )
        source_nodata, ignored_source_nodata = _sanitize_source_nodata_values(
            raw_source_nodata,
            src_numpy_dtype,
            strict=strict_source_nodata,
        )
        _log_source_nodata_sanitization(
            raw_source_nodata,
            source_nodata,
            ignored_source_nodata,
            src_numpy_dtype,
            strict=strict_source_nodata,
        )
        output_nodata_values = _resolve_output_nodata_values(
            runtime_config,
            source_nodata,
            src_numpy_dtype,
            src_bands_count,
            strict_source_nodata=strict_source_nodata,
        )
        output_nodata = output_nodata_values[0]
        if any(
            not _nodata_equal(value, output_nodata)
            for value in output_nodata_values[1:]
        ):
            raise WarpModelError(
                "GDAL Warp requires one common output NoData value; use explicit mode "
                "when source bands declare different NoData values"
            )
        grid_spec = _resolve_warp_grid_spec(
            runtime_config,
            src_gt,
            src_proj,
            src_width,
            src_height,
            ref_gt_internal,
            ref_proj_internal,
            for_tri=False,
        )
        orig_x_res = grid_spec.output_x_res
        orig_y_res = grid_spec.output_y_res
        ds_src_info = None
        print(f"[Info] Source Data Type: {gdal.GetDataTypeName(src_datatype)} | Bands: {src_bands_count}")
        print(
            f"[Warper] Output grid: mode={grid_spec.mode}, "
            f"resolution={orig_x_res:.12g}x{orig_y_res:.12g} in reference CRS"
        )
    except Exception as e:
        raise RuntimeError(f"Failed to read source metadata: {e}") from e

    # 3. 空间采样，控制 GCP 数量和物理分布。
    p_src_pix, p_ref_pix = smart_spatial_sampling(
        matches_src, matches_ref, ref_w, ref_h,
        target_points=tp_count,
        ref_gt=ref_gt_internal,
        ref_proj=ref_proj_internal,
        adaptive=is_adaptive,
        strict_physical_crs=bool(
            runtime_config.get("WARP_PHYSICAL_SAMPLING_STRICT", True)
        ),
    )
    p_src_pix, p_ref_pix = _validate_warp_controls(
        p_src_pix,
        p_ref_pix,
        warp_method,
        "spatial sampling",
        poly3_max_condition=poly3_max_condition,
    )

    # 4. 构造 GCP（地面控制点）。
    gcps = []
    # 提前获取源影像 GeoTransform 和尺寸，后续平移/动态 bounds 都需要。
    ds_src_tmp = gdal.Open(src_path)
    src_gt_tmp = ds_src_tmp.GetGeoTransform()
    sw_tmp = ds_src_tmp.RasterXSize
    sh_tmp = ds_src_tmp.RasterYSize
    ds_src_tmp = None

    source_control_geo_ref = None
    source_control_ref_pixel = None
    if warp_method == "TRANSLATE":
        # 纯平移需要在统一参考 CRS 中计算地理位移；其他 GCP 模型直接定义
        # “源像素 -> 参考地理坐标”，不应额外拟合另一套跨 CRS 模型。
        source_control_geo_ref = _transform_geo_points_to_reference(
            [pixel2world(point[0], point[1], src_gt_tmp) for point in p_src_pix],
            src_proj,
            ref_proj_internal,
        )
        source_control_ref_pixel = _reference_pixel_points(
            source_control_geo_ref, ref_gt_internal
        )

    affine_target_ref_pixel = None
    if warp_method == 'TRANSLATE':
        print("[Warper] Mode: TRANSLATE. Extracting pure geographic translation shift...")
        # 阈值严格使用参考像素单位。源 GSD 与参考 GSD 不同时，不能拿源分辨率
        # 把像素阈值换成地理距离，否则会随输入影像分辨率改变判定结果。
        shifts_ref_pixel = np.asarray(p_ref_pix) - source_control_ref_pixel
        shift_ref_pixel = np.median(shifts_ref_pixel, axis=0)
        translation_residual = np.linalg.norm(
            shifts_ref_pixel - shift_ref_pixel, axis=1
        )
        threshold_px = float(
            runtime_config.get("WARP_BOUNDS_RANSAC_THRESHOLD_PX", 5.0)
        )
        residual_p95 = float(np.percentile(translation_residual, 95.0))
        if not math.isfinite(residual_p95) or residual_p95 > threshold_px:
            raise WarpModelError(
                "TRANSLATE controls are inconsistent: "
                f"residual_p95={residual_p95:.6g}px, allowed={threshold_px:.6g}px"
            )
        ref_axis_matrix = np.asarray(
            [
                [float(ref_gt_internal[1]), float(ref_gt_internal[2])],
                [float(ref_gt_internal[4]), float(ref_gt_internal[5])],
            ],
            dtype=np.float64,
        )
        shift_x_geo, shift_y_geo = ref_axis_matrix @ shift_ref_pixel
        print(f"[Warper] Global Geo-Translation Vector: dX={shift_x_geo:.6f}, dY={shift_y_geo:.6f}")
        # 仅使用源影像四角构造纯平移 GCP，避免多项式拟合引入非平移畸变。
        corners = [(0, 0), (sw_tmp, 0), (sw_tmp, sh_tmp), (0, sh_tmp)]
        source_corner_geo_ref = _transform_geo_points_to_reference(
            [pixel2world(sx, sy, src_gt_tmp) for sx, sy in corners],
            src_proj,
            ref_proj_internal,
        )
        for (sx, sy), (orig_geo_x, orig_geo_y) in zip(corners, source_corner_geo_ref):
            target_geo_x = orig_geo_x + shift_x_geo
            target_geo_y = orig_geo_y + shift_y_geo
            gcps.append(gdal.GCP(target_geo_x, target_geo_y, 0, float(sx), float(sy)))
    elif warp_method == "AFFINE":
        threshold_px = float(
            runtime_config.get("WARP_BOUNDS_RANSAC_THRESHOLD_PX", 5.0)
        )
        affine_matrix, affine_inliers = cv2.estimateAffine2D(
            np.asarray(p_src_pix, dtype=np.float32),
            np.asarray(p_ref_pix, dtype=np.float32),
            method=cv2.RANSAC,
            ransacReprojThreshold=threshold_px,
        )
        validated_affine, affine_reason = _validate_base_model(
            affine_matrix,
            p_src_pix,
            p_ref_pix,
            sw_tmp,
            sh_tmp,
            "AFFINE",
            inlier_mask=affine_inliers,
            require_inlier_mask=True,
        )
        if validated_affine is None:
            raise WarpModelError(f"AFFINE model rejected: {affine_reason}")
        affine_matrix = validated_affine[:2, :]
        corners = np.asarray(
            [[0, 0], [sw_tmp, 0], [sw_tmp, sh_tmp], [0, sh_tmp]],
            dtype=np.float32,
        )
        affine_target_ref_pixel = cv2.transform(
            corners.reshape(-1, 1, 2), affine_matrix
        ).reshape(-1, 2)
        # 实际 GDAL order=1 与边界计算共享同一组四角合成 GCP，避免再次用全部
        # 原始点最小二乘拟合出另一套模型。
        for (sx, sy), ref_pixel in zip(corners, affine_target_ref_pixel):
            target_geo_x, target_geo_y = pixel2world(
                ref_pixel[0], ref_pixel[1], ref_gt_internal
            )
            gcps.append(
                gdal.GCP(target_geo_x, target_geo_y, 0, float(sx), float(sy))
            )
    else:
        for i in range(len(p_src_pix)):
            src_x, src_y = float(p_src_pix[i][0]), float(p_src_pix[i][1])
            ref_pix_x, ref_pix_y = float(p_ref_pix[i][0]), float(p_ref_pix[i][1])
            # 将参考图像素坐标转换为参考图地理坐标，作为 GCP 目标坐标。
            ref_geo_x, ref_geo_y = pixel2world(ref_pix_x, ref_pix_y, ref_gt_internal)
            gcps.append(gdal.GCP(ref_geo_x, ref_geo_y, 0, src_x, src_y))

    # =========================================================================
    # 5. 确定 GDAL Warp 变形算法
    # =========================================================================
    if warp_method == 'POLY3':
        use_tps = False
        poly_order = 3
    elif warp_method == 'AFFINE' or warp_method == 'TRANSLATE':
        use_tps = False
        poly_order = 1
    elif warp_method == 'TPS':
        use_tps = True
        poly_order = None
    else:
        raise AssertionError(f"Unexpected validated warp method: {warp_method!r}")

    src_ds = None
    vrt_ds = None
    translate_cross_crs = bool(
        warp_method == "TRANSLATE"
        and not projections_match(src_proj, ref_proj_internal)
    )
    if warp_method == "POLY3":
        # 同一个 VRT 先用于稠密 bounds，再直接交给最终 gdal.Warp。
        src_ds, vrt_ds = _create_gcp_vrt(
            src_path, gcps, ref_proj_internal
        )
    elif translate_cross_crs:
        # 原始源图直接由 GDAL/PROJ 重投影到未平移目标格网，随后仅修改
        # GeoTransform 原点，因此跨 CRS 过程只有一次实际像素重采样。
        src_ds = gdal.Open(src_path)
        if src_ds is None:
            raise RuntimeError(f"Cannot open source image: {src_path}")
        print("[Warper TRANSLATE] backend=single_resample_cross_crs")
    elif warp_method == "TRANSLATE":
        print("[Warper TRANSLATE] backend=same_crs_affine")

    # =========================================================================
    # 6. 计算输出范围（Output Bounds）
    # =========================================================================
    if warp_method == 'TPS':
        target_corners_geo = _reference_extent_corners(
            ref_gt_internal, ref_w, ref_h
        )
        out_bounds = _axis_aligned_geo_bounds(target_corners_geo)
        min_rx, min_ry, max_rx, max_ry = 0, 0, int(ref_w), int(ref_h)
        bounds_source = "full_reference"
        print(
            f"[Warper] Mode: {warp_method}. Using full reference extent "
            "for model-consistent safe output bounds."
        )
    elif warp_method == "POLY3":
        try:
            adaptive_bounds, bounds_level, bounds_curvature = _adaptive_gdal_polynomial_bounds(
                vrt_ds,
                ref_proj_internal,
                ref_gt_internal,
                sw_tmp,
                sh_tmp,
                runtime_config.get("POLY3_BOUNDS_CONVERGENCE_PX", 0.5),
                runtime_config.get("POLY3_BOUNDS_MAX_LEVEL", 8),
            )
            margin_px = float(runtime_config.get("POLY3_BOUNDS_MARGIN_PX", 4.0))
            if not math.isfinite(margin_px) or margin_px < 0:
                raise ValueError("POLY3_BOUNDS_MARGIN_PX must be finite and non-negative")
            min_rx = int(math.floor(adaptive_bounds[0] - margin_px))
            min_ry = int(math.floor(adaptive_bounds[1] - margin_px))
            max_rx = int(math.ceil(adaptive_bounds[2] + margin_px))
            max_ry = int(math.ceil(adaptive_bounds[3] + margin_px))
            if max_rx <= min_rx or max_ry <= min_ry:
                raise WarpModelError("POLY3 dense bounds are empty")
            target_corners_geo = np.asarray(
                [
                    pixel2world(min_rx, min_ry, ref_gt_internal),
                    pixel2world(max_rx, min_ry, ref_gt_internal),
                    pixel2world(max_rx, max_ry, ref_gt_internal),
                    pixel2world(min_rx, max_ry, ref_gt_internal),
                ],
                dtype=np.float64,
            )
            out_bounds = _axis_aligned_geo_bounds(target_corners_geo)
            bounds_source = "gdal_polynomial_adaptive"
            print(
                "[Warper] Mode: POLY3. Bounds derived from the same GDAL "
                f"GCP model (level={bounds_level}, curvature={bounds_curvature:.6g}px)."
            )
        except WarpModelError as exc:
            target_corners_geo = _reference_extent_corners(
                ref_gt_internal, ref_w, ref_h
            )
            out_bounds = _axis_aligned_geo_bounds(target_corners_geo)
            min_rx, min_ry, max_rx, max_ry = 0, 0, int(ref_w), int(ref_h)
            bounds_source = "full_reference_fallback_poly3"
            print(
                f"[Warper Warning] POLY3 dense GDAL bounds failed ({exc}); "
                "fallback=full_reference."
            )
    else:
        try:
            # 纯平移：根据地理偏移量推算源图四角的目标地理坐标。
            if warp_method == 'TRANSLATE':
                target_corners_geo = source_corner_geo_ref + np.asarray(
                    [shift_x_geo, shift_y_geo], dtype=np.float64
                )
            else:
                if affine_target_ref_pixel is None:
                    raise WarpModelError("Validated AFFINE model is unavailable")
                target_corners_geo = np.asarray(
                    [
                        pixel2world(point[0], point[1], ref_gt_internal)
                        for point in affine_target_ref_pixel
                    ],
                    dtype=np.float64,
                )

            if not np.isfinite(target_corners_geo).all():
                raise WarpModelError("Dynamic bounds contain non-finite coordinates")
            # north-up 路径使用地理包围盒；reference_grid 路径使用参考像素窗口。
            out_bounds = _axis_aligned_geo_bounds(target_corners_geo)
            bounds_source = "dynamic"
            # 同时换算到参考图像素坐标，仅用于日志输出和调试确认。
            min_rx, min_ry, max_rx, max_ry = _reference_pixel_window(
                target_corners_geo, ref_gt_internal
            )
        except (WarpModelError, cv2.error, np.linalg.LinAlgError) as e:
            min_rx, min_ry, max_rx, max_ry = _control_point_fallback_bounds(
                p_ref_pix,
                ref_w,
                ref_h,
                block_size=int(runtime_config.get("WARP_BLOCK_SIZE", 2048)),
            )
            fallback_corners = np.asarray([
                pixel2world(min_rx, min_ry, ref_gt_internal),
                pixel2world(max_rx, min_ry, ref_gt_internal),
                pixel2world(max_rx, max_ry, ref_gt_internal),
                pixel2world(min_rx, max_ry, ref_gt_internal),
            ], dtype=np.float64)
            geo_min = np.min(fallback_corners, axis=0)
            geo_max = np.max(fallback_corners, axis=0)
            out_bounds = [geo_min[0], geo_min[1], geo_max[0], geo_max[1]]
            bounds_source = "control_point_fallback"
            print(
                f"[Warper Warning] Dynamic Bounds failed ({e}); "
                "using finite reliable-control extent."
            )

        print(
            f"[Warper] Geo-Bounds applied (source={bounds_source}). "
            f"Ref Pixels: X({min_rx}~{max_rx}), Y({min_ry}~{max_ry})"
        )

    if grid_spec.mode == "reference_grid":
        estimate_w = int(max_rx - min_rx)
        estimate_h = int(max_ry - min_ry)
        output_gt = _shift_geotransform(ref_gt_internal, min_rx, min_ry)
    else:
        estimate_w = int(math.ceil((out_bounds[2] - out_bounds[0]) / max(abs(orig_x_res), 1e-12)))
        estimate_h = int(math.ceil((out_bounds[3] - out_bounds[1]) / max(abs(orig_y_res), 1e-12)))
        output_gt = (
            float(out_bounds[0]),
            float(orig_x_res),
            0.0,
            float(out_bounds[3]),
            0.0,
            -float(orig_y_res),
        )
    _validate_output_shape(
        estimate_w,
        estimate_h,
        runtime_config.get("WARP_MAX_OUTPUT_PIXELS", 0),
        stage=f"GDAL-{warp_method}",
        bounds_source=bounds_source,
    )
    estimated_output_bytes = _log_output_resource_estimate(
        output_path,
        estimate_w,
        estimate_h,
        src_bands_count,
        src_datatype,
        block_size=int(runtime_config.get("WARP_BLOCK_SIZE", 2048)),
        stage=f"GDAL-{warp_method}",
    )
    bytes_per_sample = max(
        1, int(math.ceil(gdal.GetDataTypeSize(src_datatype) / 8.0))
    )
    alpha_stage_bytes = (
        int(estimate_w)
        * int(estimate_h)
        * (int(src_bands_count) + 1)
        * bytes_per_sample
    )
    _preflight_raster_output_space(
        output_path,
        estimated_output_bytes,
        additional_stage_bytes=alpha_stage_bytes,
    )

    # 7. 配置 GDAL WarpOptions 并执行非 TRI 分支。
    progress_bar = GdalProgress(desc="Warping Image")
    gtiff_driver = gdal.GetDriverByName("GTiff")
    if gtiff_driver is None:
        raise RuntimeError("GDAL GTiff driver is unavailable")
    gtiff_threads = _mair_cfg_int(
        runtime_config,
        "WARP_GTIFF_THREADS",
        min(16, max(1, os.cpu_count() or 8)),
        min_value=1,
    )
    creation_options = _gtiff_creation_options(
        gtiff_driver,
        gtiff_threads,
    )
    gdal_warp_options = [
        "NUM_THREADS=ALL_CPUS",
        # 无效像素的数据区固定填 0；有效性只由 internal mask 表达。
        "INIT_DEST=0",
    ]
    warp_option_args = dict(
        dstSRS=ref_proj_internal,
        resampleAlg=gdal_resample_algorithm,
        srcNodata=None,
        dstAlpha=True,
        # 启用 GDAL Warp 多线程。
        multithread=True,
        warpOptions=gdal_warp_options,
        callback=progress_bar.gdal_callback,
    )
    if not translate_cross_crs:
        warp_option_args["tps"] = use_tps
        warp_option_args["polynomialOrder"] = poly_order
    if output_nodata is not None:
        warp_option_args["dstNodata"] = float(output_nodata)
    # 所有非 TRI 方法都预创建确定网格；这样实际 GDAL Warp 不会重新舍入范围，
    # RasterOutputSpec 的尺寸和 GeoTransform 才是真正的事前契约。
    warp_stage_path = Path(f"{output_path}.warp-alpha-{uuid.uuid4().hex}.tif")
    _cleanup_raster_family(warp_stage_path)
    warp_output_gt = tuple(float(value) for value in output_gt)
    if translate_cross_crs:
        unshifted_gt = list(warp_output_gt)
        unshifted_gt[0] -= float(shift_x_geo)
        unshifted_gt[3] -= float(shift_y_geo)
        warp_output_gt = tuple(unshifted_gt)
    expected_nodata = tuple(output_nodata_values)
    output_spec = None
    destination_ds = None
    warp_result = None
    translated_ds = None
    try:
        destination_ds = gtiff_driver.Create(
            str(warp_stage_path),
            estimate_w,
            estimate_h,
            src_bands_count + 1,
            src_datatype,
            options=creation_options,
        )
        if destination_ds is None:
            raise RuntimeError(
                f"GDAL failed to create warp staging grid: {warp_stage_path}"
            )
        destination_ds.SetGeoTransform(warp_output_gt)
        destination_ds.SetProjection(ref_proj_internal)
        if output_nodata is not None:
            for band_index in range(1, src_bands_count + 1):
                destination_ds.GetRasterBand(band_index).SetNoDataValue(
                    output_nodata
                )
        destination_ds.GetRasterBand(
            src_bands_count + 1
        ).SetColorInterpretation(getattr(gdal, "GCI_AlphaBand", 6))
        options = gdal.WarpOptions(**warp_option_args)

        # 给源数据临时挂载 GCP，再交给 GDAL Warp 执行 TPS/多项式/仿射重采样。
        if not translate_cross_crs and vrt_ds is None:
            src_ds, vrt_ds = _create_gcp_vrt(
                src_path, gcps, ref_proj_internal
            )
        warp_source = src_ds if translate_cross_crs else vrt_ds
        if warp_source is None:
            raise RuntimeError("GDAL Warp source dataset is unavailable")
        log_dev = "/dev/null" if os.name != 'nt' else "NUL"
        warp_destination = destination_ds
        with _temporary_gdal_options({
            "GDAL_CACHEMAX": "102400",
            "GDAL_SWATH_SIZE": "100000000",
            "CPL_LOG": log_dev,
            "CPL_LOG_ERRORS": "ON",
        }):
            warp_result = gdal.Warp(
                warp_destination,
                warp_source,
                options=options,
            )
        _validate_inplace_gdal_warp_result(warp_result)

        # gdal.Warp 的返回值可能只是整数状态码。所有 Dataset 操作必须作用于
        # 预创建的目标对象，才能保持确定输出网格和正确的刷新生命周期。
        if translate_cross_crs:
            set_gt_result = destination_ds.SetGeoTransform(output_gt)
            if set_gt_result not in (None, 0):
                raise RuntimeError(
                    "GDAL failed to apply final translated GeoTransform"
                )
        _flush_gdal_dataset_required(destination_ds, "GDAL warp staging")

        # 先释放可能存在的额外 SWIG 返回代理，再关闭真正的目标 Dataset。
        warp_result = None
        destination_ds = None
        translate_args = dict(
            format="GTiff",
            bandList=list(range(1, src_bands_count + 1)),
            maskBand=src_bands_count + 1,
            outputType=src_datatype,
            creationOptions=creation_options,
        )
        if output_nodata is not None:
            translate_args["noData"] = float(output_nodata)
        translated_ds = gdal.Translate(
            output_path,
            str(warp_stage_path),
            options=gdal.TranslateOptions(**translate_args),
        )
        if translated_ds is None:
            raise RuntimeError(
                "GDAL failed to create data-only output with an internal mask"
            )
        _set_source_nodata_audit_metadata(
            translated_ds,
            raw_source_nodata,
            source_nodata,
            ignored_source_nodata,
            strict=strict_source_nodata,
        )
        _flush_gdal_dataset_required(translated_ds, "translated warp output")
        actual_spec = _dataset_output_spec(translated_ds)
        per_dataset_flag = int(getattr(gdal, "GMF_PER_DATASET", 2))
        if any(
            not (int(flags) & per_dataset_flag)
            for flags in actual_spec.mask_flags
        ):
            raise RuntimeError(
                "Non-TRI warp did not create the required internal dataset mask"
            )
        expected_output_spec = RasterOutputSpec(
            width=estimate_w,
            height=estimate_h,
            bands=src_bands_count,
            dtype=src_datatype,
            projection=ref_proj_internal or "",
            geotransform=tuple(float(value) for value in output_gt),
            nodata=expected_nodata,
            mask_flags=actual_spec.mask_flags,
            color_interpretations=actual_spec.color_interpretations,
        )
        _validate_raster_metadata(actual_spec, expected_output_spec)
        output_spec = expected_output_spec
        translated_ds = None
        progress_bar.finish()
        if not os.path.exists(output_path):
            raise RuntimeError(f"GDAL Warp did not create output: {output_path}")
        print(f"\n[SUCCESS] Geo-referenced Image Generated: {output_path}")
    except Exception as e:
        progress_bar.pbar.close()
        print(f"\n[CRITICAL ERROR] Warp failed: {str(e)}")
        raise
    finally:
        translated_ds = None
        warp_result = None
        destination_ds = None
        vrt_ds = None
        src_ds = None
        _cleanup_raster_family(warp_stage_path)
    if output_spec is None:
        raise RuntimeError("GDAL Warp completed without an output specification")
    return output_spec
