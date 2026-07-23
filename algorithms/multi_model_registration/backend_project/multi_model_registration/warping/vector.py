import os
import importlib
import json
import socket
import cv2
import math
import gc
import shutil
import time
import numpy as np
import pandas as pd
from osgeo import gdal
import geopandas as gpd
from shapely.affinity import affine_transform, translate
from shapely.geometry import Point, LineString, Polygon, MultiPolygon, MultiPoint, GeometryCollection
from pyproj import CRS
from sklearn.linear_model import RANSACRegressor, LinearRegression
from scipy.interpolate import Rbf
from scipy.spatial import Delaunay
import concurrent.futures
from tqdm import tqdm
import argparse
import uuid
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

# ==============================================================================
# 工具函数
# ==============================================================================
def pixel_to_geo(x_pix, y_pix, gt):
    x_geo = gt[0] + float(x_pix) * gt[1] + float(y_pix) * gt[2]
    y_geo = gt[3] + float(x_pix) * gt[4] + float(y_pix) * gt[5]
    return x_geo, y_geo


def filter_geographic_outliers(pts_src, pts_dst, sigma_thresh=3.0):
    """
    MAD 地理残差异常值剔除 (Geographic Outlier NMS)
    """
    if len(pts_src) < 10:
        return pts_src, pts_dst

    offsets = pts_dst - pts_src
    median_offset = np.median(offsets, axis=0)
    mad = np.median(np.abs(offsets - median_offset), axis=0)
    mad = np.maximum(mad, 1e-6)  # 防止除零

    z_scores = np.abs(offsets - median_offset) / mad
    mask = (z_scores[:, 0] < sigma_thresh) & (z_scores[:, 1] < sigma_thresh)

    outlier_count = len(pts_src) - np.sum(mask)
    print(f"    [Outlier NMS] Initial points: {len(pts_src)}, Removed severe geographic outliers: {outlier_count}")

    return pts_src[mask], pts_dst[mask]


def smart_spatial_sampling(pts_src, pts_ref, target_points):
    original_count = len(pts_src)
    if original_count <= target_points:
        return pts_src, pts_ref

    print(f"    [Sampling] Optimizing spatial distribution: {original_count} -> {target_points}")
    indices = np.arange(original_count)
    np.random.shuffle(indices)
    pts_src, pts_ref = pts_src[indices], pts_ref[indices]

    min_x, min_y = np.min(pts_ref, axis=0)
    max_x, max_y = np.max(pts_ref, axis=0)
    valid_w = max(1e-5, max_x - min_x)
    valid_h = max(1e-5, max_y - min_y)

    grid_size = math.sqrt((valid_w * valid_h) / target_points)
    grid_cols = (pts_ref[:, 0] // grid_size).astype(int)
    grid_rows = (pts_ref[:, 1] // grid_size).astype(int)
    grid_ids = grid_cols * 1000000 + grid_rows

    _, unique_indices = np.unique(grid_ids, return_index=True)

    if len(unique_indices) > target_points * 1.1:
        np.random.shuffle(unique_indices)
        unique_indices = unique_indices[:int(target_points * 1.1)]

    print(f"    [Sampling] Maintained {len(unique_indices)} uniformly distributed high-quality control points.")
    return pts_src[unique_indices], pts_ref[unique_indices]


def get_affine_matrix_float64(pts_src, pts_dst):
    X = np.column_stack((pts_src, np.ones(3, dtype=np.float64)))
    M_T = np.linalg.solve(X, pts_dst)
    return M_T.T


def resolve_vector_transform_mode(raster_mode, explicit_mode="AUTO"):
    """解析栅格/矢量模型组合，禁止 POLY3 在 AUTO 下静默近似为 TRI。"""
    raster = str(raster_mode).strip().upper()
    requested = str(explicit_mode or "AUTO").strip().upper()
    allowed = {"AUTO", "TRI", "TPS", "AFFINE", "TRANSLATE"}
    if requested not in allowed:
        raise ValueError(
            "VECTOR_TRANSFORM_MODE must be AUTO/TRI/TPS/AFFINE/TRANSLATE; "
            f"got {explicit_mode!r}"
        )
    if requested == "AUTO":
        if raster == "POLY3":
            raise ValueError(
                "WARP_METHOD=POLY3 has no equivalent vector AUTO model; set "
                "VECTOR_TRANSFORM_MODE explicitly (for example TRI) after accepting "
                "that raster/vector models differ"
            )
        mapping = {
            "TRI": "TRI",
            "TPS": "TPS",
            "AFFINE": "AFFINE",
            "TRANSLATE": "TRANSLATE_ONLY",
        }
        if raster not in mapping:
            raise ValueError(f"Unsupported vector AUTO mapping for WARP_METHOD={raster}")
        resolved = mapping[raster]
    else:
        resolved = "TRANSLATE_ONLY" if requested == "TRANSLATE" else requested

    conceptual_vector = "TRANSLATE" if resolved == "TRANSLATE_ONLY" else resolved
    models_differ = raster != conceptual_vector
    print(
        "[Vector Model] "
        f"raster={raster}, vector={conceptual_vector}, "
        f"models_are_not_equivalent={models_differ}"
    )
    return resolved


def _validate_vector_global_model(matrix, src_local, dst_local, model_name):
    if matrix is None:
        return None, f"{model_name} estimation returned None"
    H = np.asarray(matrix, dtype=np.float64)
    if H.shape == (2, 3):
        H = np.vstack((H, [0.0, 0.0, 1.0]))
    if H.shape != (3, 3) or not np.isfinite(H).all() or abs(float(H[2, 2])) < 1e-12:
        return None, f"{model_name} matrix is invalid"
    H = H / H[2, 2]
    projected = cv2.perspectiveTransform(
        np.asarray(src_local, dtype=np.float32).reshape(-1, 1, 2), H
    ).reshape(-1, 2)
    errors = np.linalg.norm(projected - np.asarray(dst_local), axis=1)
    span = np.ptp(np.asarray(dst_local), axis=0)
    diagonal = max(float(np.hypot(span[0], span[1])), 1e-12)
    if (
        not np.isfinite(projected).all()
        or float(np.median(errors)) > 0.05 * diagonal
        or float(np.percentile(errors, 95)) > 0.20 * diagonal
    ):
        return None, f"{model_name} residuals are abnormal"
    src_min = np.min(src_local, axis=0)
    src_max = np.max(src_local, axis=0)
    corners = np.asarray([
        [src_min[0], src_min[1]], [src_max[0], src_min[1]],
        [src_max[0], src_max[1]], [src_min[0], src_max[1]],
    ], dtype=np.float32).reshape(-1, 1, 2)
    mapped_corners = cv2.perspectiveTransform(corners, H).reshape(-1, 2)
    x, y = mapped_corners[:, 0], mapped_corners[:, 1]
    signed_area = 0.5 * float(np.sum(x * np.roll(y, -1) - y * np.roll(x, -1)))
    src_area = max(float(np.prod(src_max - src_min)), 1e-24)
    area_ratio = signed_area / src_area
    if not np.isfinite(mapped_corners).all() or not 1e-6 <= area_ratio <= 1e6:
        return None, f"{model_name} corner mapping is flipped or extreme"
    return H, "accepted"


# ==============================================================================
# 全局提取与计算逻辑
# ==============================================================================
def compute_global_transformation(orientation, reference_records, transform_mode):
    """从显式输入计算矢量变换，避免不同任务共享可变的模块全局状态。"""
    transform_mode = str(transform_mode).strip().upper()
    if transform_mode == "TRANSLATE":
        transform_mode = "TRANSLATE_ONLY"
    print(f"=== Starting System Error Extraction (Mode: {transform_mode}) ===")

    all_src_geo = []
    all_dst_geo = []
    src_crs_wkt = None
    dst_crs_wkt = None

    for npz_path, path_A, path_B in reference_records:
        if not os.path.exists(npz_path): continue
        data = np.load(npz_path)

        # pts_ref_pix 属于图像 A，pts_src_pix 属于图像 B
        pts_ref_pix, pts_src_pix = data['pts_ref'], data['pts_src']

        ds_A = gdal.Open(path_A)
        gt_A = ds_A.GetGeoTransform()
        proj_A = ds_A.GetProjection()
        ds_A = None

        ds_B = gdal.Open(path_B)
        gt_B = ds_B.GetGeoTransform()
        proj_B = ds_B.GetProjection()
        ds_B = None

        src_crs_wkt = proj_B if orientation else proj_A
        dst_crs_wkt = proj_A if orientation else proj_B

        for (pt_A, pt_B) in zip(pts_ref_pix, pts_src_pix):
            # 正确获取地理坐标 (A配A，B配B)
            geo_x_A, geo_y_A = pixel_to_geo(pt_A[0], pt_A[1], gt_A)
            geo_x_B, geo_y_B = pixel_to_geo(pt_B[0], pt_B[1], gt_B)

            if orientation:
                all_src_geo.append([geo_x_B, geo_y_B])  # Source = 未配准的 B
                all_dst_geo.append([geo_x_A, geo_y_A])  # Target = 基准图 A
            else:
                all_src_geo.append([geo_x_A, geo_y_A])  # Source = 基准图 A
                all_dst_geo.append([geo_x_B, geo_y_B])  # Target = 未配准的 B

    all_src_geo = np.array(all_src_geo, dtype=np.float64)
    all_dst_geo = np.array(all_dst_geo, dtype=np.float64)

    if len(all_src_geo) < 4: return None
    print(f"[Info] Successfully aggregated {len(all_src_geo)} initial control points.")

    all_src_geo, all_dst_geo = filter_geographic_outliers(all_src_geo, all_dst_geo, sigma_thresh=4.0)

    if transform_mode == 'TRANSLATE_ONLY':
        offset_x = np.mean(all_dst_geo[:, 0] - all_src_geo[:, 0])
        offset_y = np.mean(all_dst_geo[:, 1] - all_src_geo[:, 1])
        return {
            'mode': 'TRANSLATE_ONLY', 'dx': offset_x, 'dy': offset_y,
            'src_crs_wkt': src_crs_wkt, 'dst_crs_wkt': dst_crs_wkt
        }

    elif transform_mode == 'AFFINE':
        reg_x = RANSACRegressor(LinearRegression()).fit(all_src_geo, all_dst_geo[:, 0])
        reg_y = RANSACRegressor(LinearRegression()).fit(all_src_geo, all_dst_geo[:, 1])

        a, b = reg_x.estimator_.coef_
        xoff = reg_x.estimator_.intercept_
        d, e = reg_y.estimator_.coef_
        yoff = reg_y.estimator_.intercept_
        matrix = [a, b, d, e, xoff, yoff]
        return {
            'mode': 'AFFINE', 'matrix': matrix,
            'src_crs_wkt': src_crs_wkt, 'dst_crs_wkt': dst_crs_wkt
        }

    elif transform_mode == 'TPS':
        src_samp, dst_samp = smart_spatial_sampling(all_src_geo, all_dst_geo, target_points=8000)
        cx, cy = np.mean(src_samp[:, 0]), np.mean(src_samp[:, 1])
        off_x, off_y = dst_samp[:, 0] - src_samp[:, 0], dst_samp[:, 1] - src_samp[:, 1]
        tps_x = Rbf(src_samp[:, 0] - cx, src_samp[:, 1] - cy, off_x, function='thin_plate')
        tps_y = Rbf(src_samp[:, 0] - cx, src_samp[:, 1] - cy, off_y, function='thin_plate')
        return {
            'mode': 'TPS', 'tps_x': tps_x, 'tps_y': tps_y, 'cx': cx, 'cy': cy,
            'src_crs_wkt': src_crs_wkt, 'dst_crs_wkt': dst_crs_wkt
        }

    elif transform_mode == 'TRI':
        src_samp, dst_samp = smart_spatial_sampling(all_src_geo, all_dst_geo, target_points=500000)
        print("[Info] Building 64-bit lossless Delaunay triangulation mesh...")

        cx_src, cy_src = np.mean(src_samp[:, 0]), np.mean(src_samp[:, 1])
        cx_dst, cy_dst = np.mean(dst_samp[:, 0]), np.mean(dst_samp[:, 1])

        src_local = src_samp - [cx_src, cy_src]
        dst_local = dst_samp - [cx_dst, cy_dst]
        H_global, _ = cv2.findHomography(src_local, dst_local, cv2.RANSAC, 5.0)
        H_global, h_reason = _validate_vector_global_model(
            H_global, src_local, dst_local, "homography"
        )
        if H_global is None:
            affine, _ = cv2.estimateAffine2D(
                src_local.astype(np.float32),
                dst_local.astype(np.float32),
                method=cv2.RANSAC,
                ransacReprojThreshold=5.0,
            )
            H_global, affine_reason = _validate_vector_global_model(
                affine, src_local, dst_local, "affine"
            )
            if H_global is None:
                raise RuntimeError(
                    "TRI vector transform requires a verified global extrapolation model; "
                    f"homography={h_reason}; affine={affine_reason}"
                )
            print(
                f"[Vector Warning] Homography rejected ({h_reason}); "
                "using validated affine extrapolation."
            )

        min_x, min_y = np.min(src_samp, axis=0)
        max_x, max_y = np.max(src_samp, axis=0)
        ext_x, ext_y = (max_x - min_x) * 5, (max_y - min_y) * 5  # 扩大5倍更安全

        local_min_x, local_min_y = min_x - cx_src, min_y - cy_src
        local_max_x, local_max_y = max_x - cx_src, max_y - cy_src

        corners_src_local = np.array([
            [local_min_x - ext_x, local_min_y - ext_y], [local_max_x + ext_x, local_min_y - ext_y],
            [local_max_x + ext_x, local_max_y + ext_y], [local_min_x - ext_x, local_max_y + ext_y]
        ], dtype=np.float64).reshape(-1, 1, 2)

        corners_dst_local = cv2.perspectiveTransform(corners_src_local, H_global).reshape(-1, 2)
        corners_src_local = corners_src_local.reshape(-1, 2)

        corners_src = corners_src_local + [cx_src, cy_src]
        corners_dst = corners_dst_local + [cx_dst, cy_dst]

        src_samp = np.vstack([src_samp, corners_src])
        dst_samp = np.vstack([dst_samp, corners_dst])
        print(" -> [Info] Added anti-divergence virtual peripheral anchors.")

        tri = Delaunay(src_samp)
        transforms = np.zeros((len(tri.simplices), 2, 3), dtype=np.float64)
        valid_simplices = np.ones(len(tri.simplices), dtype=bool)
        coordinate_scale = max(float(np.ptp(src_samp, axis=0).max()), 1.0)
        area_epsilon = np.finfo(np.float64).eps * coordinate_scale * coordinate_scale * 128.0
        for simplex_index, simplex in enumerate(tri.simplices):
            p_src = src_samp[simplex]
            p_dst = dst_samp[simplex]
            twice_area = abs(float(np.cross(p_src[1] - p_src[0], p_src[2] - p_src[0])))
            if twice_area <= area_epsilon:
                valid_simplices[simplex_index] = False
                continue
            try:
                transforms[simplex_index] = get_affine_matrix_float64(p_src, p_dst)
            except np.linalg.LinAlgError:
                valid_simplices[simplex_index] = False

        invalid_count = int(np.count_nonzero(~valid_simplices))
        invalid_ratio = invalid_count / max(len(valid_simplices), 1)
        print(
            f"[Vector TRI] Degenerate triangles: {invalid_count}/{len(valid_simplices)} "
            f"({invalid_ratio:.2%}), epsilon={area_epsilon:.3e}"
        )
        if not np.any(valid_simplices) or invalid_ratio > 0.10:
            raise RuntimeError(
                f"TRI vector mesh has an abnormal degenerate ratio: {invalid_ratio:.2%}"
            )

        return {
            'mode': 'TRI', 'tri': tri, 'transforms': transforms,
            'valid_simplices': valid_simplices,
            'H_global': H_global, 'cx_src': cx_src, 'cy_src': cy_src, 'cx_dst': cx_dst, 'cy_dst': cy_dst,
            'src_crs_wkt': src_crs_wkt, 'dst_crs_wkt': dst_crs_wkt
        }

    raise ValueError(f"Unsupported vector transform mode: {transform_mode}")


# ==============================================================================
# 多进程加速的模块级无状态函数
# ==============================================================================
def transform_coords_global(coords, params):
    """提取为全局函数，避免闭包引发的 multiprocessing Pickle 序列化失败"""
    c_arr = np.array(coords, dtype=np.float64)
    if len(c_arr) == 0: return c_arr
    mode = params['mode']

    if mode == 'TPS':
        new_x = c_arr[:, 0] + params['tps_x'](c_arr[:, 0] - params['cx'], c_arr[:, 1] - params['cy'])
        new_y = c_arr[:, 1] + params['tps_y'](c_arr[:, 0] - params['cx'], c_arr[:, 1] - params['cy'])
        return np.column_stack((new_x, new_y))

    elif mode == 'TRI':
        simplex_ids = params['tri'].find_simplex(c_arr)
        new_coords = np.zeros_like(c_arr, dtype=np.float64)

        inside_mask = simplex_ids != -1
        valid_mask = inside_mask.copy()
        if np.any(inside_mask):
            valid_mask[inside_mask] &= params['valid_simplices'][simplex_ids[inside_mask]]
        if np.sum(valid_mask) > 0:
            valid_ids = simplex_ids[valid_mask]
            Ms = params['transforms'][valid_ids]
            pts = c_arr[valid_mask]
            pts_homo = np.hstack((pts, np.ones((pts.shape[0], 1), dtype=np.float64))).reshape(-1, 3, 1)
            new_coords[valid_mask] = np.matmul(Ms, pts_homo).squeeze(2)

        invalid_mask = ~valid_mask
        if np.sum(invalid_mask) > 0:
            H = params.get('H_global')
            if H is None:
                raise RuntimeError(
                    "TRI vector point requires global extrapolation outside a valid simplex"
                )
            pts = c_arr[invalid_mask]
            pts_shifted = pts - [params['cx_src'], params['cy_src']]
            pts_homo = np.hstack((pts_shifted, np.ones((pts_shifted.shape[0], 1), dtype=np.float64)))
            mapped = np.dot(H, pts_homo.T).T
            denominator = mapped[:, 2:]
            if np.any(~np.isfinite(mapped)) or np.any(np.abs(denominator) < 1e-12):
                raise RuntimeError("Global TRI vector extrapolation produced invalid coordinates")
            new_coords[invalid_mask] = mapped[:, :2] / denominator + [params['cx_dst'], params['cy_dst']]

        return new_coords

    raise ValueError(f"Unsupported vector coordinate transform mode: {mode}")


def transform_geom_global(geom, params):
    """全局并行安全的对象几何重构映射函数"""
    if geom is None: return None
    mode = params['mode']

    if mode == 'TRANSLATE_ONLY':
        return translate(geom, xoff=params['dx'], yoff=params['dy'])
    elif mode == 'AFFINE':
        return affine_transform(geom, params['matrix'])

    if geom.geom_type == 'LineString':
        return LineString(transform_coords_global(geom.coords, params))
    elif geom.geom_type == 'Point':
        xy = transform_coords_global([(geom.x, geom.y)], params)[0]
        return Point(xy[0], xy[1])
    elif geom.geom_type == 'MultiLineString':
        return geom.__class__([LineString(transform_coords_global(line.coords, params)) for line in geom.geoms])
    elif geom.geom_type == 'MultiPoint':
        return MultiPoint([
            Point(*transform_coords_global([(point.x, point.y)], params)[0])
            for point in geom.geoms
        ])
    elif geom.geom_type == 'Polygon':
        new_ext = transform_coords_global(geom.exterior.coords, params)
        new_ints = [transform_coords_global(ring.coords, params) for ring in geom.interiors]
        return Polygon(new_ext, new_ints)
    elif geom.geom_type == 'MultiPolygon':
        new_polys = []
        for poly in geom.geoms:
            new_ext = transform_coords_global(poly.exterior.coords, params)
            new_ints = [transform_coords_global(ring.coords, params) for ring in poly.interiors]
            new_polys.append(Polygon(new_ext, new_ints))
        return geom.__class__(new_polys)
    elif geom.geom_type == 'GeometryCollection':
        return GeometryCollection([
            transform_geom_global(part, params)
            for part in geom.geoms
        ])
    raise ValueError(f"Unsupported geometry type for vector warp: {geom.geom_type}")


def process_chunk(chunk, params):
    """单个进程 Worker 的处理主逻辑"""
    chunk.geometry = chunk.geometry.apply(lambda geom: transform_geom_global(geom, params))
    return chunk


_SHAPEFILE_COMPONENT_SUFFIXES = {
    ".shp", ".shx", ".dbf", ".prj", ".cpg", ".qix", ".sbn", ".sbx",
    ".fix", ".shp.xml", ".qpj", ".ain", ".aih", ".atx", ".ixs", ".mxs",
    ".fbn", ".fbx", ".fields.json",
}


@dataclass(frozen=True)
class VectorOutputSpec:
    feature_count: int
    crs_wkt: str
    geometry_types: tuple
    fields: tuple
    bounds: tuple
    empty_geometry_count: int
    encoding: str


def _vector_spec_summary(spec):
    """生成可稳定写入事务 journal 的矢量规格摘要。"""
    if spec is None:
        return None
    return {
        "feature_count": int(spec.feature_count),
        "crs_wkt": str(spec.crs_wkt),
        "geometry_types": list(spec.geometry_types),
        "fields": [list(field) for field in spec.fields],
        "bounds": [float(value) for value in spec.bounds],
        "empty_geometry_count": int(spec.empty_geometry_count),
        "encoding": str(spec.encoding),
    }


def _vector_spec_from_summary(summary):
    if summary is None:
        return None
    required = {
        "feature_count",
        "crs_wkt",
        "geometry_types",
        "fields",
        "bounds",
        "empty_geometry_count",
        "encoding",
    }
    if not isinstance(summary, dict) or required != set(summary):
        raise RuntimeError("Vector transaction contains an invalid spec summary")
    return VectorOutputSpec(
        feature_count=int(summary["feature_count"]),
        crs_wkt=str(summary["crs_wkt"]),
        geometry_types=tuple(str(value) for value in summary["geometry_types"]),
        fields=tuple(tuple(str(value) for value in field) for field in summary["fields"]),
        bounds=tuple(float(value) for value in summary["bounds"]),
        empty_geometry_count=int(summary["empty_geometry_count"]),
        encoding=str(summary["encoding"]),
    )


def _inspect_vector_dataset(dataset_path, *, require_valid_geometry=False):
    """重开并遍历矢量内容，形成可在事务前后比较的完整契约。"""
    dataset_path = Path(dataset_path)
    open_flags = getattr(gdal, "OF_VECTOR", 0) | getattr(gdal, "OF_READONLY", 0)
    dataset = gdal.OpenEx(str(dataset_path), open_flags)
    if dataset is None or dataset.GetLayerCount() != 1:
        raise RuntimeError(f"Shapefile must contain exactly one readable layer: {dataset_path}")
    try:
        layer = dataset.GetLayer(0)
        definition = layer.GetLayerDefn()
        if definition is None:
            raise RuntimeError("Shapefile layer definition is invalid")
        fields = tuple(
            (
                definition.GetFieldDefn(index).GetName(),
                definition.GetFieldDefn(index).GetTypeName(),
            )
            for index in range(definition.GetFieldCount())
        )
        geometry_types = set()
        empty_count = 0
        readable_count = 0
        layer.ResetReading()
        for feature in layer:
            readable_count += 1
            geometry = feature.GetGeometryRef()
            if geometry is None or geometry.IsEmpty():
                empty_count += 1
                continue
            geometry_types.add(geometry.GetGeometryName().upper())
            if require_valid_geometry and not geometry.IsValid():
                raise RuntimeError(
                    f"Invalid geometry in feature FID={feature.GetFID()}"
                )
        declared_count = int(layer.GetFeatureCount(force=1))
        if declared_count != readable_count:
            raise RuntimeError(
                "Shapefile feature iteration count mismatch: "
                f"declared={declared_count}, readable={readable_count}"
            )
        spatial_ref = layer.GetSpatialRef()
        crs_wkt = spatial_ref.ExportToWkt() if spatial_ref is not None else ""
        extent = layer.GetExtent(force=1)
        bounds = () if extent is None else (
            float(extent[0]), float(extent[2]), float(extent[1]), float(extent[3])
        )
        cpg = dataset_path.with_suffix(".cpg")
        encoding = (
            cpg.read_text(encoding="ascii", errors="ignore").strip()
            if cpg.exists()
            else ""
        )
        return VectorOutputSpec(
            feature_count=declared_count,
            crs_wkt=crs_wkt,
            geometry_types=tuple(sorted(geometry_types)),
            fields=fields,
            bounds=bounds,
            empty_geometry_count=empty_count,
            encoding=encoding,
        )
    finally:
        dataset = None


def _assert_vector_spec(actual, expected):
    if actual.feature_count != expected.feature_count:
        raise RuntimeError("Published vector feature count changed")
    if bool(actual.crs_wkt) != bool(expected.crs_wkt) or (
        actual.crs_wkt
        and CRS.from_wkt(actual.crs_wkt) != CRS.from_wkt(expected.crs_wkt)
    ):
        raise RuntimeError("Published vector CRS changed")
    if actual.geometry_types != expected.geometry_types:
        raise RuntimeError("Published vector geometry types changed")
    if actual.fields != expected.fields:
        raise RuntimeError("Published vector field schema changed")
    if actual.empty_geometry_count != expected.empty_geometry_count:
        raise RuntimeError("Published vector empty-geometry count changed")
    if actual.encoding.upper().replace("-", "") != expected.encoding.upper().replace("-", ""):
        raise RuntimeError("Published vector encoding declaration changed")
    if len(actual.bounds) != len(expected.bounds) or (
        actual.bounds and not np.allclose(actual.bounds, expected.bounds, rtol=1e-10, atol=1e-9)
    ):
        raise RuntimeError("Published vector extent changed")


def _shape_dataset_members(dataset_path):
    """返回同 basename 的 Shapefile 组件，避免漏删 sidecar。"""
    path = Path(dataset_path)
    members = []
    if path.parent.exists():
        stem_lower = path.stem.lower()
        for candidate in path.parent.iterdir():
            name_lower = candidate.name.lower()
            if not name_lower.startswith(f"{stem_lower}."):
                continue
            tail = name_lower[len(stem_lower):]
            if tail in _SHAPEFILE_COMPONENT_SUFFIXES:
                members.append(candidate)
    return sorted(members, key=lambda item: item.name.lower())


def _cleanup_vector_dataset(dataset_path):
    for member in _shape_dataset_members(dataset_path):
        member.unlink(missing_ok=True)


def _validate_temp_shapefile(temp_path, expected_spec=None, *, require_valid_geometry=False):
    """验证必需组件非空且数据集能够被 GDAL/OGR 正常打开。"""
    temp_path = Path(temp_path)
    members = _shape_dataset_members(temp_path)
    tails = {member.name[len(temp_path.stem):].lower() for member in members}
    missing = {".shp", ".shx", ".dbf"} - tails
    if missing:
        raise RuntimeError(
            "Temporary Shapefile is incomplete: "
            f"path={temp_path}, missing={sorted(missing)}"
        )
    required = [
        member
        for member in members
        if member.name[len(temp_path.stem):].lower() in {".shp", ".shx", ".dbf"}
    ]
    for member in required:
        if member.stat().st_size <= 0:
            raise RuntimeError(f"Shapefile component is empty: {member}")
    actual_spec = _inspect_vector_dataset(
        temp_path, require_valid_geometry=require_valid_geometry
    )
    if expected_spec is not None:
        _assert_vector_spec(actual_spec, expected_spec)
    return members


def _member_target(member, source_stem, target_path):
    tail = member.name[len(source_stem):]
    return Path(target_path).parent / f"{Path(target_path).stem}{tail}"


def _move_dataset_family(source_path, target_path):
    moved = []
    source_path = Path(source_path)
    try:
        for member in _shape_dataset_members(source_path):
            target = _member_target(member, source_path.stem, target_path)
            os.replace(member, target)
            moved.append((member, target))
    except Exception:
        # 当前阶段尚未发布新结果，优先把已经移动的组件恢复到原 basename。
        for original, moved_path in reversed(moved):
            if moved_path.exists():
                os.replace(moved_path, original)
        raise
    return moved


def _copy_or_link_dataset_family(
    source_path, backup_path, expected_spec, *, hardlink_supported
):
    """按预检结果选择 hardlink 或 copy2，建立可验证的旧结果 backup。"""
    source_path = Path(source_path)
    backup_path = Path(backup_path)
    copied = []
    copied_bytes = 0
    modes = set()
    started = time.perf_counter()
    try:
        for source in _shape_dataset_members(source_path):
            target = _member_target(source, source_path.stem, backup_path)
            copied_bytes += int(source.stat().st_size)
            if hardlink_supported:
                os.link(source, target)
                modes.add("hardlink")
            else:
                shutil.copy2(source, target)
                modes.add("copy")
            copied.append(target)
        _validate_temp_shapefile(backup_path, expected_spec)
        for target in copied:
            with open(target, "r+b") as handle:
                os.fsync(handle.fileno())
        _fsync_directory(backup_path.parent)
    except Exception:
        _cleanup_vector_dataset(backup_path)
        raise
    elapsed = time.perf_counter() - started
    mode = next(iter(modes)) if len(modes) == 1 else "mixed"
    free_bytes = shutil.disk_usage(source_path.parent).free
    print(
        "[Vector Backup] "
        f"mode={mode}, bytes={copied_bytes}, elapsed={elapsed:.3f}s, "
        f"disk_free={free_bytes}"
    )
    return copied


def _vector_journal_path(output_path):
    output_path = Path(output_path)
    return output_path.with_name(
        f".{output_path.stem}.transaction-{uuid.uuid4().hex}.journal"
    )


def _fsync_directory(directory):
    """POSIX 上同步目录项；Windows 不支持目录 fsync 时由 replace 语义保证。"""
    if os.name == "nt":
        return
    descriptor = os.open(str(directory), os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _write_vector_journal(journal_path, record):
    """通过同目录临时文件原子更新 JSON journal，并同步文件和目录项。"""
    journal_path = Path(journal_path)
    temp_journal = journal_path.with_name(
        f".{journal_path.name}.tmp-{uuid.uuid4().hex}"
    )
    try:
        with open(temp_journal, "w", encoding="utf-8") as handle:
            json.dump(record, handle, ensure_ascii=False, sort_keys=True)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp_journal, journal_path)
        _fsync_directory(journal_path.parent)
    finally:
        temp_journal.unlink(missing_ok=True)


def _read_vector_journal(journal_path):
    try:
        record = json.loads(Path(journal_path).read_text(encoding="utf-8"))
    except (OSError, ValueError, TypeError) as exc:
        raise RuntimeError(f"Vector transaction journal is invalid: {journal_path}") from exc
    required = {
        "version",
        "target",
        "temp",
        "backup",
        "phase",
        "pid",
        "old_spec",
        "new_spec",
    }
    if not isinstance(record, dict) or required - set(record):
        raise RuntimeError(f"Vector transaction journal is incomplete: {journal_path}")
    if record["version"] != 1 or record["phase"] not in {"prepared", "committed"}:
        raise RuntimeError(f"Vector transaction journal has unsupported values: {journal_path}")
    return record


def _probe_hardlink_support(directory):
    source = Path(directory) / f".hardlink-probe-{uuid.uuid4().hex}"
    target = source.with_name(f"{source.name}.link")
    try:
        with open(source, "wb") as handle:
            handle.write(b"1")
            handle.flush()
            os.fsync(handle.fileno())
        os.link(source, target)
        return True
    except OSError:
        return False
    finally:
        target.unlink(missing_ok=True)
        source.unlink(missing_ok=True)


def _preflight_vector_backup(output_path, estimated_new_bytes=0, *, new_already_written=False):
    output_path = Path(output_path)
    members = _shape_dataset_members(output_path)
    old_bytes = sum(int(member.stat().st_size) for member in members)
    hardlink_supported = _probe_hardlink_support(output_path.parent)
    backup_bytes = 0 if hardlink_supported else old_bytes
    new_bytes = max(0, int(estimated_new_bytes))
    required = (
        backup_bytes
        + (0 if new_already_written else new_bytes)
        + int(math.ceil((backup_bytes + new_bytes) * 0.15))
    )
    free_bytes = shutil.disk_usage(output_path.parent).free
    print(
        "[Vector Backup Preflight] "
        f"hardlink={hardlink_supported}, required={required}, disk_free={free_bytes}"
    )
    if free_bytes < required:
        raise RuntimeError(
            "Insufficient disk space for Shapefile output and transactional backup: "
            f"required_with_margin={required}, free={free_bytes}"
        )
    return hardlink_supported


def _promote_vector_dataset(temp_path, output_path, expected_spec=None):
    """以 backup/rollback 事务语义发布多文件 Shapefile。"""
    temp_path = Path(temp_path)
    output_path = Path(output_path)
    new_spec = _inspect_vector_dataset(temp_path)
    if expected_spec is not None:
        _assert_vector_spec(new_spec, expected_spec)
    temp_members = _validate_temp_shapefile(temp_path, new_spec)
    temp_bytes = sum(int(member.stat().st_size) for member in temp_members)
    hardlink_supported = _preflight_vector_backup(
        output_path, temp_bytes, new_already_written=True
    )
    for member in temp_members:
        with open(member, "r+b") as handle:
            os.fsync(handle.fileno())
    _fsync_directory(temp_path.parent)
    backup_path = output_path.with_name(
        f".{output_path.stem}.backup-{uuid.uuid4().hex}{output_path.suffix}"
    )
    mapping = []
    for member in temp_members:
        mapping.append(
            (member, _member_target(member, temp_path.stem, output_path))
        )

    existing_members = _shape_dataset_members(output_path)
    journal_path = _vector_journal_path(output_path)
    backup_name = None
    old_spec = None
    record = {
        "version": 1,
        "target": output_path.name,
        "temp": temp_path.name,
        "backup": backup_name,
        "phase": "prepared",
        "pid": os.getpid(),
        "old_spec": _vector_spec_summary(old_spec),
        "new_spec": _vector_spec_summary(new_spec),
    }
    try:
        if existing_members:
            old_spec = _inspect_vector_dataset(output_path)
            _validate_temp_shapefile(output_path, old_spec)
            for member in _shape_dataset_members(output_path):
                with open(member, "r+b") as handle:
                    os.fsync(handle.fileno())
            _fsync_directory(output_path.parent)
            _copy_or_link_dataset_family(
                output_path,
                backup_path,
                old_spec,
                hardlink_supported=hardlink_supported,
            )
            backup_name = backup_path.name
            record["backup"] = backup_name
            record["old_spec"] = _vector_spec_summary(old_spec)
        _write_vector_journal(journal_path, record)
    except Exception:
        _cleanup_vector_dataset(backup_path)
        journal_path.unlink(missing_ok=True)
        _fsync_directory(output_path.parent)
        raise
    try:
        # journal/backup 已持久化后再删除全部旧组件，避免新结果继承旧空间索引。
        _cleanup_vector_dataset(output_path)
        # 主 .shp 最后发布；消费者不会先看到缺 sidecar 的主文件。
        mapping.sort(key=lambda pair: pair[1].suffix.lower() == ".shp")
        for source, target in mapping:
            os.replace(source, target)
        _validate_temp_shapefile(output_path, new_spec)
        record["phase"] = "committed"
        _write_vector_journal(journal_path, record)
    except Exception as publish_error:
        _cleanup_vector_dataset(output_path)
        _cleanup_vector_dataset(temp_path)
        try:
            if _shape_dataset_members(backup_path):
                _move_dataset_family(backup_path, output_path)
                _validate_temp_shapefile(output_path, old_spec)
            elif old_spec is not None:
                raise RuntimeError(
                    "Vector rollback requires the recorded old dataset backup"
                )
            elif _shape_dataset_members(output_path):
                raise RuntimeError(
                    "First vector publish rollback left a partial target"
                )
            journal_path.unlink(missing_ok=True)
            _fsync_directory(output_path.parent)
        except Exception as rollback_error:
            raise RuntimeError(
                "Shapefile publish failed and backup rollback also failed: "
                f"publish={publish_error}; rollback={rollback_error}"
            ) from rollback_error
        raise
    else:
        try:
            _cleanup_vector_dataset(backup_path)
            _cleanup_vector_dataset(temp_path)
            journal_path.unlink(missing_ok=True)
            _fsync_directory(output_path.parent)
        except OSError as cleanup_error:
            raise RuntimeError(
                "Shapefile output was published, but transaction artifacts "
                "could not be removed; recovery is required before continuing"
            ) from cleanup_error


def _transaction_dataset_paths(output_path, marker):
    """列出同一目标遗留的临时/备份 Shapefile 主文件。"""
    output_path = Path(output_path)
    if not output_path.parent.exists():
        return []
    prefix = f".{output_path.stem}.{marker}-".lower()
    candidates = [
        candidate
        for candidate in output_path.parent.iterdir()
        if candidate.name.lower().startswith(prefix)
        and candidate.suffix.lower() == ".shp"
    ]
    return sorted(
        candidates,
        key=lambda path: path.stat().st_mtime_ns if path.exists() else -1,
        reverse=True,
    )


def _transaction_journal_paths(output_path):
    output_path = Path(output_path)
    if not output_path.parent.exists():
        return []
    prefix = f".{output_path.stem}.transaction-".lower()
    return sorted(
        [
            candidate
            for candidate in output_path.parent.iterdir()
            if candidate.name.lower().startswith(prefix)
            and candidate.suffix.lower() == ".journal"
        ],
        key=lambda path: path.stat().st_mtime_ns if path.exists() else -1,
        reverse=True,
    )


def _is_complete_shapefile(dataset_path):
    try:
        _validate_temp_shapefile(dataset_path)
    except (OSError, RuntimeError):
        return False
    return True


def _recover_stale_vector_transaction(output_path):
    """仅按 journal 指向的备份恢复，绝不猜测“最新备份”。"""
    output_path = Path(output_path)
    for stale_journal_temp in output_path.parent.glob(
        f"..{output_path.stem}.transaction-*.journal.tmp-*"
    ):
        stale_journal_temp.unlink(missing_ok=True)
    backups = _transaction_dataset_paths(output_path, "backup")
    temporaries = _transaction_dataset_paths(output_path, "tmp")
    journals = _transaction_journal_paths(output_path)
    target_complete = _is_complete_shapefile(output_path)

    if target_complete and not journals:
        # 正式结果完整时，孤立临时文件只可能是已完成事务的清理残留。
        for stale_path in backups + temporaries:
            _cleanup_vector_dataset(stale_path)
        if backups or temporaries:
            print(
                "[Vector Recovery] Valid output retained; cleaned stale "
                f"transactions: backups={len(backups)}, temp={len(temporaries)}"
            )
        return False

    if not journals:
        target_members = _shape_dataset_members(output_path)
        if target_members:
            raise RuntimeError(
                "Incomplete Shapefile target has no transaction journal; "
                f"refusing ambiguous automatic recovery: {output_path}"
            )
        complete_orphans = [
            backup for backup in backups if _is_complete_shapefile(backup)
        ]
        if complete_orphans:
            raise RuntimeError(
                "Complete orphan Shapefile backup has no transaction journal; "
                "refusing to guess which version should be restored: "
                + ", ".join(path.name for path in complete_orphans)
            )
        for stale_path in backups + temporaries:
            _cleanup_vector_dataset(stale_path)
        return False

    def resolve_member(name, label, allow_none=False):
        if name is None and allow_none:
            return None
        if not isinstance(name, str) or not name or Path(name).name != name:
            raise RuntimeError(
                f"Vector transaction journal has unsafe {label} basename: {name!r}"
            )
        return output_path.parent / name

    restored_any = False
    # 旧事务先恢复、新事务后恢复，最终状态对应最后一次精确 journal；任何一步都
    # 只使用自己记录的 backup，不按 mtime 推断。
    for journal_path in reversed(journals):
        record = _read_vector_journal(journal_path)
        if record["target"] != output_path.name:
            raise RuntimeError(
                "Vector transaction journal target does not match requested output: "
                f"journal={record['target']}, output={output_path.name}"
            )
        temp_path = resolve_member(record["temp"], "temp")
        backup_path = resolve_member(record["backup"], "backup", allow_none=True)
        old_spec = _vector_spec_from_summary(record["old_spec"])
        new_spec = _vector_spec_from_summary(record["new_spec"])
        target_complete = _is_complete_shapefile(output_path)
        restored = False

        # prepared 表示发布没有完成，必须恢复精确记录的旧版本；第一次发布没有
        # 备份，此时只清理可见半成品，让本次任务重新计算。
        should_restore = record["phase"] == "prepared" or not target_complete
        if should_restore and backup_path is not None:
            if not _is_complete_shapefile(backup_path):
                raise RuntimeError(
                    "Referenced Shapefile backup is missing or incomplete; "
                    f"manual recovery is required: {backup_path}"
                )
            _validate_temp_shapefile(backup_path, old_spec)
            _cleanup_vector_dataset(output_path)
            _move_dataset_family(backup_path, output_path)
            _validate_temp_shapefile(output_path, old_spec)
            restored = True
            restored_any = True
        elif should_restore and old_spec is not None:
            raise RuntimeError(
                "Vector transaction records an old dataset but its backup is missing"
            )
        elif should_restore:
            _cleanup_vector_dataset(output_path)
        else:
            _validate_temp_shapefile(output_path, new_spec)

        _cleanup_vector_dataset(temp_path)
        if backup_path is not None:
            _cleanup_vector_dataset(backup_path)
        journal_path.unlink(missing_ok=True)
        print(
            "[Vector Recovery] Recovered interrupted Shapefile transaction "
            f"(phase={record['phase']}, restored_backup={restored})."
        )
    _fsync_directory(output_path.parent)
    return restored_any


def _is_vector_engine_unavailable(exc):
    if isinstance(exc, (ImportError, ModuleNotFoundError)):
        return True
    message = str(exc).lower()
    return any(
        marker in message
        for marker in (
            "no module named 'pyogrio'",
            "pyogrio is not installed",
            "pyogrio is unavailable",
            "unsupported engine 'pyogrio'",
        )
    )


def _is_vector_encoding_error(exc):
    if isinstance(exc, UnicodeError):
        return True
    message = str(exc).lower()
    return any(
        marker in message
        for marker in (
            "encoding",
            "codec",
            "decode",
            "invalid byte sequence",
            "utf-8",
            "utf8",
        )
    )


def _pyogrio_available():
    try:
        importlib.import_module("pyogrio")
    except (ImportError, ModuleNotFoundError, OSError):
        return False
    return True


def _declared_shapefile_encoding(input_shp):
    """优先读取同 basename 的 .cpg，返回规范化编码或 None。"""
    input_path = Path(input_shp)
    if not input_path.parent.exists():
        return None
    expected_name = f"{input_path.stem}.cpg".lower()
    cpg_path = next(
        (
            candidate
            for candidate in input_path.parent.iterdir()
            if candidate.name.lower() == expected_name
        ),
        None,
    )
    if cpg_path is None:
        return None
    declared = cpg_path.read_text(encoding="ascii", errors="ignore").strip()
    normalized = declared.replace("_", "-").replace(" ", "").upper()
    aliases = {
        "UTF8": "UTF-8",
        "UTF-8": "UTF-8",
        "GBK": "GBK",
        "CP936": "CP936",
        "GB18030": "GB18030",
        "ISO-8859-1": "ISO-8859-1",
        "LATIN1": "ISO-8859-1",
    }
    return aliases.get(normalized, declared or None)


def _read_with_selected_engine(input_shp, encoding, use_pyogrio):
    kwargs = {"encoding": encoding}
    if use_pyogrio:
        kwargs["engine"] = "pyogrio"
    return gpd.read_file(input_shp, **kwargs)


def _read_with_engine_unavailability_fallback(input_shp, encoding, use_pyogrio):
    try:
        return _read_with_selected_engine(input_shp, encoding, use_pyogrio)
    except Exception as exc:
        if not use_pyogrio or not _is_vector_engine_unavailable(exc):
            raise
        print("[Engine Warning] Pyogrio failed to load; retrying with the default engine.")
        return _read_with_selected_engine(input_shp, encoding, False)


def _read_shapefile_with_engine_fallback(input_shp):
    """仅对明确的引擎缺失或编码错误回退，其他 I/O/数据错误原样上抛。"""
    use_pyogrio = _pyogrio_available()
    declared_encoding = _declared_shapefile_encoding(input_shp)
    if not use_pyogrio:
        print("[Engine Warning] Pyogrio is unavailable; using the default GeoPandas engine.")
    if declared_encoding:
        print(f"[Vector] Using encoding declared by .cpg: {declared_encoding}")
        return _read_with_engine_unavailability_fallback(
            input_shp, declared_encoding, use_pyogrio
        )
    try:
        return _read_with_engine_unavailability_fallback(
            input_shp, "utf-8", use_pyogrio
        )
    except Exception as exc:
        if not _is_vector_encoding_error(exc):
            raise
        print("[Encoding Warning] UTF-8 failed; retrying input as GBK.")
        return _read_with_engine_unavailability_fallback(
            input_shp, "GBK", use_pyogrio
        )


def _write_shapefile_with_engine_fallback(gdf, temp_path):
    if _pyogrio_available():
        try:
            gdf.to_file(temp_path, encoding='utf-8', engine='pyogrio')
            return
        except Exception as exc:
            if not _is_vector_engine_unavailable(exc):
                raise
            print("[Engine Warning] Pyogrio failed to load; using the default engine.")
    gdf.to_file(temp_path, encoding='utf-8')


@contextmanager
def _exclusive_vector_output_lock(output_path):
    """使用操作系统文件锁拒绝两个进程同时发布同一 Shapefile。"""
    output_path = Path(output_path)
    lock_path = output_path.with_name(f".{output_path.stem}.lock")
    handle = open(lock_path, "a+b")
    acquired = False
    try:
        handle.seek(0, os.SEEK_END)
        if handle.tell() == 0:
            handle.write(b"0")
            handle.flush()
        handle.seek(0)
        if os.name == "nt":
            import msvcrt

            try:
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            except OSError as exc:
                raise RuntimeError(
                    f"Vector output is already being written: {output_path}"
                ) from exc
        else:
            import fcntl

            try:
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError as exc:
                raise RuntimeError(
                    f"Vector output is already being written: {output_path}"
                ) from exc
        acquired = True
        metadata = json.dumps(
            {
                "pid": os.getpid(),
                "hostname": socket.gethostname(),
                "started": time.time(),
                "target": str(output_path),
            },
            ensure_ascii=False,
            sort_keys=True,
        ).encode("utf-8")
        handle.seek(0)
        handle.truncate()
        handle.write(metadata)
        handle.flush()
        os.fsync(handle.fileno())
        yield
    finally:
        if acquired:
            try:
                if os.name == "nt":
                    import msvcrt

                    handle.seek(0)
                    msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
                else:
                    import fcntl

                    fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
            except OSError:
                pass
        handle.close()


# ==============================================================================
# 数据加载与多进程分发主控
# ==============================================================================
def apply_transformation_to_shp(params, input_shp, output_shp):
    if not params:
        return
    output_path = Path(output_shp)
    if output_path.suffix.lower() != ".shp":
        raise ValueError("Atomic vector output currently requires a .shp target")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with _exclusive_vector_output_lock(output_path):
        return _apply_transformation_to_shp_locked(params, input_shp, output_shp)


def _apply_transformation_to_shp_locked(params, input_shp, output_shp):
    if not params: return

    output_path = Path(output_shp)
    if output_path.suffix.lower() != ".shp":
        raise ValueError("Atomic vector output currently requires a .shp target")
    output_dir = output_path.parent
    if not output_dir.exists():
        print(f"       -> Directory '{output_dir}' does not exist. Creating it now...")
        output_dir.mkdir(parents=True, exist_ok=True)
    _recover_stale_vector_transaction(output_path)
    input_estimate = sum(
        int(member.stat().st_size) for member in _shape_dataset_members(input_shp)
    )
    _preflight_vector_backup(output_path, input_estimate)

    print(f"\n=== Starting Vector Deformation ===")
    print(f"[Info] Loading vector directly into high-speed RAM using pyogrio engine: {input_shp}")

    # 使用 pyogrio 引擎加载至内存；权限、损坏或驱动错误不能静默换引擎。
    gdf = _read_shapefile_with_engine_fallback(input_shp)

    mode = params['mode']
    src_crs_wkt = params.get('src_crs_wkt')
    dst_crs_wkt = params.get('dst_crs_wkt')

    if src_crs_wkt:
        src_crs = CRS.from_wkt(src_crs_wkt)
        if gdf.crs is None:
            print("[Vector Warning] Input SHP has no CRS. Assuming source image CRS.")
            gdf = gdf.set_crs(src_crs, allow_override=True)
        elif CRS.from_user_input(gdf.crs) != src_crs:
            print(f"[Vector] Reprojecting SHP from {gdf.crs} to source image CRS.")
            gdf = gdf.to_crs(src_crs)

    # ------------------ 自动分发多进程 ------------------
    if len(gdf) < 500:
        print(f"[Info] Performing high-precision {mode} calculation (Single-Process for small dataset)...")
        gdf.geometry = gdf.geometry.apply(lambda geom: transform_geom_global(geom, params))
    else:
        cpu_count = os.cpu_count() or 1
        num_workers = max(1, min(72, 4 * cpu_count // 5))
        if num_workers == 1:
            print(
                f"[Info] Performing high-precision {mode} calculation "
                "(single available CPU, no process-spawn overhead)..."
            )
            gdf.geometry = gdf.geometry.apply(
                lambda geom: transform_geom_global(geom, params)
            )
        else:
            print(f"[Info] Performing high-precision {mode} calculation (Multi-Processing enabled)...")
            print(f"       -> Splitting {len(gdf)} records into {num_workers} CPU cores for parallel RAM deformation.")

            chunk_size = int(np.ceil(len(gdf) / num_workers))
            chunks = [gdf.iloc[i:i + chunk_size].copy() for i in range(0, len(gdf), chunk_size)]

            # 释放原始的大 DataFrame，防止内存爆掉导致进入 Swap 虚拟磁盘
            del gdf
            gc.collect()

            with concurrent.futures.ProcessPoolExecutor(max_workers=num_workers) as executor:
                future_to_index = {executor.submit(process_chunk, chunk, params): i for i, chunk in enumerate(chunks)}
                results = [None] * len(chunks)

                for future in tqdm(concurrent.futures.as_completed(future_to_index), total=len(future_to_index),
                                   desc="[Vector Warping in RAM]"):
                    idx = future_to_index[future]
                    results[idx] = future.result()

            # 使用第一块图斑的 crs 重建，无需调用原始大 gdf
            original_crs = results[0].crs
            gdf = gpd.GeoDataFrame(pd.concat(results, ignore_index=True), crs=original_crs)

            # 清理碎片，保持内存健康
            del results
            del chunks
            gc.collect()
    # -----------------------------------------------------------

    if dst_crs_wkt:
        gdf = gdf.set_crs(CRS.from_wkt(dst_crs_wkt), allow_override=True)

    print(f"[Info] Flushing results from RAM to disk...")

    temp_path = output_path.with_name(
        f".{output_path.stem}.tmp-{uuid.uuid4().hex}{output_path.suffix}"
    )

    # 始终写同目录临时 basename；验证 sidecar 后才替换最终整组文件。
    rename_dict = {}
    try:
        try:
            _write_shapefile_with_engine_fallback(gdf, temp_path)
        except Exception as e:
            if "ISO-8859-1" not in str(e) and "encoding" not in str(e).lower():
                raise
            print("\n[Warning] Your underlying library strictly limits attribute table column names to English!")
            print("[Info] Automatically renaming columns containing Chinese (your data content will not be lost)...")

            for i, col in enumerate(gdf.columns):
                if col == 'geometry':
                    continue
                try:
                    col.encode('iso-8859-1')
                except UnicodeEncodeError:
                    rename_dict[col] = f"Field_{i}"
            if rename_dict:
                print(f" -> [Info] Force renaming fields: {rename_dict}")
                gdf = gdf.rename(columns=rename_dict)
            _cleanup_vector_dataset(temp_path)
            _write_shapefile_with_engine_fallback(gdf, temp_path)

        if rename_dict:
            mapping_path = temp_path.with_name(f"{temp_path.stem}.fields.json")
            with open(mapping_path, "w", encoding="utf-8", newline="\n") as handle:
                json.dump(
                    {"encoding": "UTF-8", "original_to_output": rename_dict},
                    handle,
                    ensure_ascii=False,
                    sort_keys=True,
                    indent=2,
                )
                handle.flush()
                os.fsync(handle.fileno())
        expected_spec = _inspect_vector_dataset(temp_path)
        if expected_spec.feature_count != len(gdf):
            raise RuntimeError(
                "Temporary Shapefile lost features before publication: "
                f"expected={len(gdf)}, actual={expected_spec.feature_count}"
            )
        _promote_vector_dataset(temp_path, output_path, expected_spec)
    except Exception as e:
        _cleanup_vector_dataset(temp_path)
        raise RuntimeError(
            f"Vector output was not published; raster output remains valid: {e}"
        ) from e

    print(f"[Success] Vector alignment complete and atomically published to: {output_shp}")

def parse_args():
        parser = argparse.ArgumentParser(description="图像配准脚本")

        parser.add_argument('--output-dir', type=str, default=None,
                            help='输出目录')
        # 只接收认识的参数
        args, unknown = parser.parse_known_args()

        return args


if __name__ == "__main__":
    # 0. 适配命令行解析
    args = parse_args()

    # ==============================================================================
    # 独立运行模式 (Standalone) 配置区
    # 当不传入 --output-dir 参数单独运行脚本时，将默认使用这里的配置。
    # 用户可以在这里自由修改参数。
    # ==============================================================================
    STANDALONE_INPUT_SHP = "/home/ubuntu/workspace/multi-model-registration/experiments/dataset/opt-opt-shp/OOS1/shp/大春图斑(ht)/大春图斑.shp"
    STANDALONE_OUTPUT_SHP = "/home/ubuntu/workspace/multi-model-registration/dataoutput_engineering_sensitive_final_pyramid/oos1/shp/aligned_大春图斑.shp"

    STANDALONE_REFERENCE_RECORDS = [
        (
            "/home/ubuntu/workspace/multi-model-registration/dataoutput_engineering_sensitive_final_pyramid/oos1/matches_global.npz",
            "/home/ubuntu/workspace/multi-model-registration/experiments/dataset/opt-opt-shp/OOS1/航测院.tif",  # A: 基准图
            "/home/ubuntu/workspace/multi-model-registration/experiments/dataset/opt-opt-shp/OOS1/ht.tif"   # B: 待配准图 (推导出 Shapefile 的图)
        ),
    ]

    # 可以使用 TPS、TRI、AFFINE、TRANSLATE，后两者建议在局部配准使用，默认 TRI。
    STANDALONE_TRANSFORM_MODE = 'TRI'


    # 矢量形变方向控制开关 (Mapping Direction Control)
    #
    # WARP_FROM_B_TO_A = True  (正向映射：B -> A) 【最常用】
    #   - 适用场景：你的 Shapefile 目前是和【待配准图 B】对齐的（比如刚飞完的无人机正射和矢量）。
    #   - 作用：计算从 B 指向 A 的形变场。把矢量和图 B 一起“纠正”到【基准图 A】的正确地理位置上。
    #
    # WARP_FROM_B_TO_A = False (逆向映射：A -> B)
    #   - 适用场景：你的 Shapefile 是绝对精准的基准数据（如 OSM路网，与【基准图 A】对齐），
    #               但你需要把它反向叠加到带有畸变的【未配准图 B】上（例如给未校正的原始卫星影像制作深度学习标签）。
    #   - 作用：计算从 A 指向 B 的形变场。把原本准确的矢量“扭曲”去匹配那张有畸变的图。
    WARP_FROM_B_TO_A = True


    # ==============================================================================
    # 运行模式智能判断
    # ==============================================================================
    if args.output_dir and os.path.exists(os.path.join(args.output_dir, "config_snapshot.py")):
        # ------------------ Pipeline 联动模式 ------------------
        print("==> 侦测到 output-dir 参数，进入 Pipeline 联动模式...")
        config_file = os.path.join(args.output_dir, "config_snapshot.py")
        from multi_model_registration.pipeline.cli_config import load_config_snapshot

        config = load_config_snapshot(config_file)
        print(f"[Config] 配置快照已加载 ({config_file})")

        if not config.SHP_PATH:
            print("==> SHP_PATH 参数为空，不执行矢量配准 (正常跳过)...")
            raise SystemExit(0)  # 代表正常跳过，而不是报错中止
        else:
            print("==> 矢量配准执行中...")

        INPUT_SHP_A = config.SHP_PATH
        p = Path(INPUT_SHP_A)
        OUTPUT_SHP_A = os.path.join(config.OUTPUT_DIR, "aligned_" + p.stem + p.suffix)

        reference_records = [
            (
                os.path.join(config.OUTPUT_DIR, "matches_global.npz"),
                config.IMG_A_PATH,
                config.IMG_B_PATH
            ),
        ]
        transform_mode = resolve_vector_transform_mode(
            getattr(config, "WARP_METHOD", "TRI"),
            getattr(config, "VECTOR_TRANSFORM_MODE", "AUTO"),
        )
    else:
        # ------------------ Standalone 独立运行模式 ------------------
        INPUT_SHP_A = STANDALONE_INPUT_SHP
        OUTPUT_SHP_A = STANDALONE_OUTPUT_SHP
        reference_records = STANDALONE_REFERENCE_RECORDS
        transform_mode = STANDALONE_TRANSFORM_MODE

        if not INPUT_SHP_A or not os.path.exists(INPUT_SHP_A):
            raise SystemExit(1)

    # ==============================================================================
    # 主程序执行逻辑
    # ==============================================================================
    # 1. 记录总任务开始时间
    start_time = time.time()
    start_time_str = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(start_time))
    print(f"================================================================")
    print(f"[*] Task Started at: {start_time_str}")
    print(f"[*] Mode: {transform_mode}")
    print(f"================================================================")

    # 执行主逻辑
    params = compute_global_transformation(WARP_FROM_B_TO_A, reference_records, transform_mode)

    apply_transformation_to_shp(params, INPUT_SHP_A, OUTPUT_SHP_A)

    # 2. 记录总任务结束时间，并计算耗时
    end_time = time.time()
    end_time_str = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(end_time))
    elapsed_seconds = end_time - start_time

    # 将总秒数换算为 时、分、秒
    m, s = divmod(elapsed_seconds, 60)
    h, m = divmod(m, 60)

    print(f"\n================================================================")
    print(f"[*] Task Completed at: {end_time_str}")
    print(f"[*] Total Execution Time: {int(h)} hours {int(m)} mins {s:.2f} secs")
    print(f"================================================================")
