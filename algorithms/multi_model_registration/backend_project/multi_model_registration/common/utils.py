import os
import sys
import cv2
import torch
import math
import numpy as np
from osgeo import gdal, osr
import shutil
from pathlib import Path
from multi_model_registration.pipeline.logging import SuppressPrints


# ==============================================================================
# 核心辅助函数
# ==============================================================================
def occupy_gpu_early(gpu_ids):
    """
    在进行耗时的 CPU 操作之前，
    在所有可见 GPU 上放置一个小张量，强制初始化 CUDA 上下文。
    这样在 nvidia-smi 中会显示该进程已占用显卡，防止被其他用户 OOM。
    """
    if not torch.cuda.is_available():
        return []

    print("\n[System]  Locking GPUs early to prevent resource theft...")
    gpu_ids = [int(device_id) for device_id in gpu_ids]
    placeholders = []

    try:
        for i in gpu_ids:
            # 在每张卡上创建一个 10MB 的张量
            # 这足以建立 CUDA Context (通常占用 500MB~1GB 显存)
            # 并让进程名出现在 nvidia-smi 列表中
            dummy = torch.ones(1024 * 1024 * 10, dtype=torch.float32, device=f'cuda:{i}')
            placeholders.append(dummy)

        torch.cuda.synchronize()
        print(f"[System]  Successfully locked {len(gpu_ids)} GPUs. (Context Initialized)")
    except Exception as e:
        print(f"[System]  Failed to lock GPUs: {e}")

    return placeholders  # 必须返回引用，释放显卡


# 快速读取元数据
def get_meta(path):
    if not os.path.exists(path): return None, None
    ds = gdal.Open(path)
    if ds is None: return None, None
    gt = ds.GetGeoTransform()
    proj = ds.GetProjection()
    ds = None
    return gt, proj


def print_real_tif_stats(path):
    """直接读取磁盘上的 TIF 统计信息，不进行任何拉伸"""
    ds = gdal.Open(path)
    if ds is None: return
    band = ds.GetRasterBand(1)
    min_val, max_val, mean_val, std_dev = band.GetStatistics(True, True)
    dtype_name = gdal.GetDataTypeName(band.DataType)
    print(f"\n[Real Stats] File: {os.path.basename(path)}")
    print(f"   Data Type : {dtype_name}")
    print(f"   Value Range: {min_val:.2f} - {max_val:.2f}")
    print(f"   Mean Value : {mean_val:.2f}")
    ds = None


def cleanup_temp_files(
    output_dir: str | Path,
    temporary_paths,
    keep_paths=(),
    dry_run: bool = False,
):
    """只清理调用方明确声明的临时产物，不按扩展名猜测有效文件。"""
    root = Path(output_dir).resolve()
    if not root.is_dir():
        return

    kept = {Path(path).resolve() for path in keep_paths if path}
    for raw_path in temporary_paths:
        if not raw_path:
            continue
        path = Path(raw_path).resolve()
        try:
            path.relative_to(root)
        except ValueError as exc:
            raise ValueError(f"Refusing to clean path outside output directory: {path}") from exc
        if path in kept or not path.exists():
            continue
        if dry_run:
            continue
        if path.is_dir():
            shutil.rmtree(path)
        else:
            path.unlink()
    print("\n==> cleanup_temp_files... done.")


def visualize_tile_pair(img0_tensor, img1_tensor, kpts0, kpts1, save_path):
    #可视化单个瓦片对

    def safe_convert(t):
        # 确保在 CPU 上
        t = t.detach().cpu()
        # 处理维度: [1, H, W] -> [H, W]
        if t.dim() == 3 and t.shape[0] == 1:
            t = t.squeeze(0)
        elif t.dim() == 3 and t.shape[2] == 1:  # [H, W, 1]
            t = t.squeeze(2)

        arr = t.numpy()
        return (arr * 255).astype(np.uint8)

    img0 = safe_convert(img0_tensor)
    img1 = safe_convert(img1_tensor)

    # 绘图
    h, w = img0.shape
    vis = np.hstack([img0, img1])

    # 确保是灰度转彩色
    if len(vis.shape) == 2:
        vis = cv2.cvtColor(vis, cv2.COLOR_GRAY2BGR)

    for i in range(len(kpts0)):
        pt0 = (int(kpts0[i][0]), int(kpts0[i][1]))
        pt1 = (int(kpts1[i][0]) + w, int(kpts1[i][1]))
        cv2.line(vis, pt0, pt1, (0, 255, 0), 1, cv2.LINE_AA)
        cv2.circle(vis, pt0, 2, (0, 0, 255), -1)
        cv2.circle(vis, pt1, 2, (0, 0, 255), -1)

    try:
        cv2.imwrite(save_path, vis)
    except Exception as e:
        print(f"[Vis Error] Could not save {save_path}: {e}")


def debug_batch_ordering(inp_batch, kpts_batch, pred_batch_ids, current_img_idx, start_idx, end_idx, save_dir, step):
    """
    实时可视化调试：检查切片是否纯净。
    """
    # 1. 获取当前切片内的点和 ID
    slice_kpts = kpts_batch[start_idx:end_idx]
    slice_ids = pred_batch_ids[start_idx:end_idx]  # 这些点实际上属于谁？

    if len(slice_kpts) == 0: return

    # 2. 获取当前底图 (注意：inp_batch 是 GPU tensor)
    # inp_batch shape: [B, 1, H, W]
    img_tensor = inp_batch[current_img_idx]
    img = (img_tensor.squeeze().cpu().numpy() * 255).astype(np.uint8)
    if img.ndim == 2: img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)

    # 3. 绘制点
    error_count = 0
    # 降采样绘制，防止点太多看不清 (每隔 2 个点画一个)
    step_vis = 1

    for kp, real_id in zip(slice_kpts[::step_vis], slice_ids[::step_vis]):
        x, y = int(kp[0]), int(kp[1])

        # 核心检查：如果点的真实 ID 不等于当前处理的图片 ID，就是红色警告
        # 注意：real_id 可能是 float，强转 int
        if int(real_id) == current_img_idx:
            color = (0, 255, 0)  # 绿色：正确 (属于这张图)
        else:
            color = (0, 0, 255)  # 红色：错误 (属于别的图，发生了索引错位)
            error_count += 1
            cv2.circle(img, (x, y), 6, color, 2)

        cv2.circle(img, (x, y), 2, color, -1)

    # 4. 绘制文字统计
    status = "OK" if error_count == 0 else f"FAIL (Errors: {error_count})"
    cv2.putText(img, f"Img {current_img_idx} | Pts {len(slice_kpts)}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                (0, 255, 255), 2)
    cv2.putText(img, f"Status: {status}", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                (0, 0, 255) if error_count > 0 else (0, 255, 0), 2)

    # 5. 保存
    fname = f"DEBUG_batch{step:03d}_img{current_img_idx}.jpg"
    os.makedirs(save_dir, exist_ok=True)
    cv2.imwrite(os.path.join(save_dir, fname), img)

    if error_count > 0:
        print(f"[DEBUG ALERT] Img {current_img_idx} has {error_count} alien points! Saved: {fname}")


def estimate_target_points_by_mask(src_A, src_B, meta_A, meta_B, path_A, path_B, target_density_per_km2=256,
                                   min_pts=10000, max_pts=100000000, io_workers=8):
    """
    利用 Mask 模块计算 A 和 B 的真实物理重叠面积。
    兼容 RAM 模式 和 DISK 模式 。
    """
    try:
        from multi_model_registration.io.mask import compute_intersection_mask
    except ImportError:
        print("[Area Calculator] mask module not found, unable to estimate accurately.")
        return None, None

    mode_str = "RAM Mode" if isinstance(src_A, np.ndarray) else "DISK Mode"
    print(f"\n[Area Calculator] Calculating overlapping physical area ({mode_str})...")

    gt_A, proj_A = meta_A
    gt_B, proj_B = meta_B

    if not gt_A or not gt_B:
        print("[Area Calculator] Unable to obtain geographic transformation parameters, estimation aborted.")
        return None, None

    # 从物理路径快速读取长宽和 NoData
    def get_nodata_and_size(path):
        ds = gdal.Open(path)
        if not ds: return None, 0, 0
        w, h = ds.RasterXSize, ds.RasterYSize
        nd = ds.GetRasterBand(1).GetNoDataValue()
        ds = None
        return nd, w, h

    nd_A, w_A, h_A = get_nodata_and_size(path_A)
    nd_B, w_B, h_B = get_nodata_and_size(path_B)

    try:
        with SuppressPrints():
            active_mask = compute_intersection_mask(
                src_A=src_A, src_B=src_B,
                gt_A=gt_A, proj_A=proj_A, nodata_A=nd_A,
                gt_B=gt_B, proj_B=proj_B, nodata_B=nd_B,
                io_workers=int(io_workers))

    except Exception as e:
        print(f"[Area Calculator] Mask 计算失败: {e}")
        return None, None

    if active_mask is None:
        return None, None

    ratio = getattr(active_mask, 'coverage_ratio', 0.25)
    total_overlap_pixels = w_A * h_A * ratio

    srs = osr.SpatialReference()
    if proj_A:
        srs.ImportFromWkt(proj_A)

    area_sq_km = 0.0
    if srs.IsGeographic():
        # 引入 geo_statistics 的球面积分计算总外包框面积
        R = 6371007.18
        d_lon_rad = math.radians(abs(gt_A[1]))

        row_indices = np.arange(h_A)
        lat_top = gt_A[3] + row_indices * gt_A[5]
        lat_bottom = lat_top + gt_A[5]

        lat_top_rad = np.radians(lat_top)
        lat_bottom_rad = np.radians(lat_bottom)
        area_per_pixel_row = (R ** 2) * d_lon_rad * np.abs(np.sin(lat_top_rad) - np.sin(lat_bottom_rad))
        total_bbox_area_m2 = np.sum(area_per_pixel_row) * w_A
        area_sq_km = (total_bbox_area_m2 / 1_000_000.0) * ratio

    else:
        # 投影坐标系 (例如 UTM, CGCS2000平面)
        pixel_area_m2 = abs(gt_A[1] * gt_A[5])
        total_bbox_area_m2 = w_A * h_A * pixel_area_m2
        area_sq_km = (total_bbox_area_m2 / 1_000_000.0) * ratio

    # 基于面积推断配额
    suggested_warp_pts = int(area_sq_km * target_density_per_km2)
    suggested_warp_pts = max(min_pts, min(suggested_warp_pts, max_pts))
    suggested_filter_pts = int(suggested_warp_pts * 1.5)

    print(f"[Area Calculator]: {area_sq_km:,.2f} km²")
    print(f"[Area Calculator] WARP_TARGET_POINTS  : {suggested_warp_pts}")
    print(f"[Area Calculator] MATCH_FILTER_TARGET : {suggested_filter_pts}")

    del active_mask

    return suggested_warp_pts, suggested_filter_pts
