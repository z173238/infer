import os
import cv2
import math
import numpy as np
from osgeo import gdal
import geopandas as gpd
from shapely.geometry import Point, LineString, Polygon, MultiPolygon
from scipy.interpolate import Rbf
from pyproj import CRS


# ==============================================================================
# 0. 空间均匀采样优化 (源自 warper_mix5)
# ==============================================================================
def smart_spatial_sampling(pts_src, pts_ref, target_points):
    """
    网格化空间均匀采样，消除控制点扎堆导致的局部过拟合。
    """
    original_count = len(pts_src)
    if original_count <= target_points:
        return pts_src, pts_ref

    print(f"               [Sampling] Optimizing point distribution: {original_count} -> target {target_points}")

    # 打乱顺序
    indices = np.arange(original_count)
    np.random.shuffle(indices)
    pts_src = pts_src[indices]
    pts_ref = pts_ref[indices]

    # 计算匹配点包围盒
    min_x, min_y = np.min(pts_ref, axis=0)
    max_x, max_y = np.max(pts_ref, axis=0)
    valid_w = max(10, max_x - min_x)
    valid_h = max(10, max_y - min_y)

    # 划分网格
    grid_size = int(math.sqrt((valid_w * valid_h) / target_points))
    grid_size = max(10, grid_size)

    grid_cols = (pts_ref[:, 0] // grid_size).astype(int)
    grid_rows = (pts_ref[:, 1] // grid_size).astype(int)
    grid_ids = grid_cols * 1000000 + grid_rows

    # 每个网格只保留一个点
    _, unique_indices = np.unique(grid_ids, return_index=True)

    # 如果去重后还是过多，再次随机下采样
    if len(unique_indices) > target_points * 1.1:
        np.random.shuffle(unique_indices)
        unique_indices = unique_indices[:int(target_points * 1.1)]

    print(f"               [Sampling] Maintained {len(unique_indices)} spatially uniform points.")
    return pts_src[unique_indices], pts_ref[unique_indices]


# ==============================================================================
# 1. 矢量对齐与模糊化 (支持线和多边形边界绘制)
# ==============================================================================
def rasterize_and_augment_shp(shp_path, ref_tif_path, output_tif_path):
    print(f"[Vector Tools] Rasterizing SHP using direct Pixel Mapping...")

    ref_ds = gdal.Open(ref_tif_path)
    gt = ref_ds.GetGeoTransform()
    proj_wkt = ref_ds.GetProjection()
    cols = ref_ds.RasterXSize
    rows = ref_ds.RasterYSize
    ref_ds = None

    inv_gt = gdal.InvGeoTransform(gt)

    def geo_to_pixel(geo_x, geo_y):
        px = int(round(inv_gt[0] + geo_x * inv_gt[1] + geo_y * inv_gt[2]))
        py = int(round(inv_gt[3] + geo_x * inv_gt[4] + geo_y * inv_gt[5]))
        return px, py

    gdf = gpd.read_file(shp_path)
    target_crs = CRS.from_wkt(proj_wkt)

    if gdf.crs != target_crs:
        print(f"               Reprojecting SHP from {gdf.crs} to TIF CRS...")
        gdf = gdf.to_crs(target_crs)

    img_arr = np.zeros((rows, cols), dtype=np.uint8)
    print(f"               Drawing vector boundaries on raster canvas (Size: {cols}x{rows})...")
    drawn_features = 0

    for geom in gdf.geometry:
        if geom is None: continue
        rings = []

        if geom.geom_type == 'LineString':
            rings.append(geom.coords)
        elif geom.geom_type == 'MultiLineString':
            for line in geom.geoms:
                rings.append(line.coords)
        elif geom.geom_type == 'Polygon':
            rings.append(geom.exterior.coords)
        elif geom.geom_type == 'MultiPolygon':
            for poly in geom.geoms:
                rings.append(poly.exterior.coords)

        for ring in rings:
            coords = np.array(ring)
            if len(coords) < 2: continue

            pts = []
            for x, y in coords[:, :2]:
                px, py = geo_to_pixel(x, y)
                pts.append([px, py])

            pts = np.array(pts, np.int32).reshape((-1, 1, 2))
            cv2.polylines(img_arr, [pts], isClosed=False, color=255, thickness=4, lineType=cv2.LINE_AA)
            drawn_features += 1

    print(f"               Successfully drawn {drawn_features} geometric boundaries.")

    if np.max(img_arr) == 0:
        print("[Error] 警告：绘制完成后画布依然全黑！")
    else:
        print("[Success] 边界线条已成功绘制在图像范围内。")

    print(f"[Vector Tools] Applying Gaussian Blur for smooth structural features...")
    blur_arr = cv2.GaussianBlur(img_arr, (11, 11), 0)

    out_drv = gdal.GetDriverByName('GTiff')
    out_ds = out_drv.Create(output_tif_path, cols, rows, 1, gdal.GDT_Byte)
    out_ds.SetGeoTransform(gt)
    out_ds.SetProjection(proj_wkt)
    out_ds.GetRasterBand(1).WriteArray(blur_arr)
    out_ds.FlushCache()
    out_ds = None

    print(f"[Vector Tools] Raster heatmap saved to: {output_tif_path}")
    return output_tif_path


# ==============================================================================
# 2. 矢量空间变形 (融入 TPS 空间采样与虚拟角点约束)
# ==============================================================================
def pixel_to_geo(x_pix, y_pix, gt):
    x_geo = gt[0] + x_pix * gt[1] + y_pix * gt[2]
    y_geo = gt[3] + x_pix * gt[4] + y_pix * gt[5]
    return x_geo, y_geo


def warp_shapefile_tps(input_shp, output_shp, matches_npz, ref_tif_path):
    print(f"\n[Vector Tools] Starting Vector Warping using Optimized TPS...")

    data = np.load(matches_npz)
    pts_ref_pix = data['pts_ref']
    pts_src_pix = data['pts_src']

    if len(pts_ref_pix) < 10:
        print("[Error] Not enough points for TPS warping.")
        return False

    # 【优化点1】：使用空间均匀采样替代盲目随机抽样
    # 【修正】：将 8000 改为 1500，防止 scipy.interpolate.Rbf 因为矩阵过大导致内存溢出或计算卡死
    MAX_TPS_POINTS = 8000
    pts_src_pix, pts_ref_pix = smart_spatial_sampling(pts_src_pix, pts_ref_pix, MAX_TPS_POINTS)

    # 读取底图元数据
    ds = gdal.Open(ref_tif_path)
    ref_w, ref_h = ds.RasterXSize, ds.RasterYSize
    gt = ds.GetGeoTransform()
    proj_wkt = ds.GetProjection()
    ds = None

    # 【优化点2】：虚拟角点约束 (防边缘扭曲发散)
    # 计算宏观的透视变换矩阵
    H_global, _ = cv2.findHomography(pts_ref_pix, pts_src_pix, cv2.RANSAC, 5.0)
    if H_global is not None:
        ext = 500  # 向外扩展 500 像素建立控制点
        corners_ref = np.array([
            [-ext, -ext],
            [ref_w + ext, -ext],
            [ref_w + ext, ref_h + ext],
            [-ext, ref_h + ext]
        ], dtype=np.float32).reshape(-1, 1, 2)

        # 利用宏观矩阵预测虚拟角点在 Src 图中的位置
        corners_src = cv2.perspectiveTransform(corners_ref, H_global).reshape(-1, 2)
        corners_ref = corners_ref.reshape(-1, 2)

        # 将稳固边角的 4 个“地桩”加入变形控制点序列
        pts_ref_pix = np.vstack([pts_ref_pix, corners_ref])
        pts_src_pix = np.vstack([pts_src_pix, corners_src])
        print(f"               [TPS Anchor] Added 4 virtual corner anchors to prevent edge distortion.")
    else:
        print(f"               [TPS Anchor Warning] Homography failed, skipping virtual corners.")

    # 坐标转换
    src_x_geo, src_y_geo, dst_x_geo, dst_y_geo = [], [], [], []
    for (src_pt, ref_pt) in zip(pts_src_pix, pts_ref_pix):
        sx, sy = pixel_to_geo(src_pt[0], src_pt[1], gt)
        rx, ry = pixel_to_geo(ref_pt[0], ref_pt[1], gt)
        src_x_geo.append(sx);
        src_y_geo.append(sy)
        dst_x_geo.append(rx);
        dst_y_geo.append(ry)

    src_x_geo, src_y_geo = np.array(src_x_geo), np.array(src_y_geo)
    dst_x_geo, dst_y_geo = np.array(dst_x_geo), np.array(dst_y_geo)

    print(f"               Initialized TPS solver with {len(src_x_geo)} control points.")

    # 偏移量拟合
    cx, cy = np.mean(src_x_geo), np.mean(src_y_geo)
    offset_x = dst_x_geo - src_x_geo
    offset_y = dst_y_geo - src_y_geo

    tps_x = Rbf(src_x_geo - cx, src_y_geo - cy, offset_x, function='thin_plate')
    tps_y = Rbf(src_x_geo - cx, src_y_geo - cy, offset_y, function='thin_plate')

    print(f"               Transforming vector geometries...")
    gdf = gpd.read_file(input_shp)
    original_crs = gdf.crs
    target_crs = CRS.from_wkt(proj_wkt)

    if original_crs != target_crs:
        gdf = gdf.to_crs(target_crs)

    def transform_coords(coords):
        c_arr = np.array(coords)
        if len(c_arr) == 0: return c_arr
        new_x = c_arr[:, 0] + tps_x(c_arr[:, 0] - cx, c_arr[:, 1] - cy)
        new_y = c_arr[:, 1] + tps_y(c_arr[:, 0] - cx, c_arr[:, 1] - cy)
        return np.column_stack((new_x, new_y))

    def transform_geometry(geom):
        if geom is None: return None
        if geom.geom_type == 'LineString':
            return LineString(transform_coords(geom.coords))
        elif geom.geom_type == 'MultiLineString':
            return geom.__class__([LineString(transform_coords(line.coords)) for line in geom.geoms])
        elif geom.geom_type == 'Polygon':
            new_ext = transform_coords(geom.exterior.coords)
            new_ints = [transform_coords(ring.coords) for ring in geom.interiors]
            return Polygon(new_ext, new_ints)
        elif geom.geom_type == 'MultiPolygon':
            new_polys = []
            for poly in geom.geoms:
                new_ext = transform_coords(poly.exterior.coords)
                new_ints = [transform_coords(ring.coords) for ring in poly.interiors]
                new_polys.append(Polygon(new_ext, new_ints))
            return geom.__class__(new_polys)
        return geom

    gdf.geometry = gdf.geometry.apply(transform_geometry)

    if original_crs != target_crs:
        gdf = gdf.to_crs(original_crs)

    gdf.to_file(output_shp)
    print(f"[Vector Tools] Successfully warped and saved to: {output_shp}")
    return True