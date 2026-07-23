import math
import os
import numpy as np
import cv2
import concurrent.futures
from osgeo import gdal

from multi_model_registration.common.geospatial import projections_match


# ==========================================
# 独立掩膜计算模块
# ==========================================

# 虚拟掩膜类 (内存优化核心)
class VirtualMask:
    def __init__(self, mask_array, full_shape, coverage=1.0):
        """
        mask_array: 低分辨率的二值掩膜 (如 4000x3000)
        full_shape: 原图的真实尺寸 (如 150000x90000)
        """
        self.mask = mask_array
        self.h_low, self.w_low = mask_array.shape
        self.h_real, self.w_real = full_shape
        self.coverage_ratio = coverage

        # 计算缩放因子
        self.scale_x = self.w_low / self.w_real
        self.scale_y = self.h_low / self.h_real

    def __getitem__(self, idx):
        # 支持 dataset[y, x] 这种调用方式
        if isinstance(idx, tuple):
            y_real, x_real = idx
            # 将真实的大坐标映射回低分辨坐标
            y_low = int(y_real * self.scale_y)
            x_low = int(x_real * self.scale_x)

            # 边界检查
            y_low = min(max(0, y_low), self.h_low - 1)
            x_low = min(max(0, x_low), self.w_low - 1)

            return self.mask[y_low, x_low]
        return 0

    @property
    def shape(self):
        return (self.h_real, self.w_real)


# ==========================================
# 基于内容的高性能掩膜生成
# ==========================================
def _global_worker_mask_read(task_dict):
    """
    [DISK模式专用] 独立进程读取函数，保持不变
    """
    path = task_dict['path']
    ds = gdal.Open(path)
    if ds is None:
        return task_dict['dst_y'], task_dict['dst_h'], None

    try:
        arr = ds.GetRasterBand(1).ReadAsArray(
            0, task_dict['src_y'], task_dict['src_w'], task_dict['src_h'],
            buf_xsize=task_dict['dst_w'], buf_ysize=task_dict['dst_h'],
            resample_alg=gdal.GRA_NearestNeighbour
        )
    except Exception:
        arr = np.zeros((task_dict['dst_h'], task_dict['dst_w']), dtype=np.uint8)
    finally:
        ds = None

    return task_dict['dst_y'], task_dict['dst_h'], arr


def _get_downsampled_data(source, target_w, target_h, workers=8):
    """
    智能获取降采样数据
    - 如果 source 是路径 (str): 启动多进程 GDAL 读取 (DISK模式)
    - 如果 source 是数组 (ndarray): 直接 cv2.resize (RAM模式)
    """
    # === 分支 1: RAM 模式 (极速) ===
    if isinstance(source, np.ndarray):
        # 确保数据是有效的
        if source.size == 0:
            return np.zeros((target_h, target_w), dtype=np.uint8)

        # 直接利用 OpenCV 进行最近邻降采样 (Nearest 保证 NoData 值不被平滑)
        # 注意: cv2.resize 接受 (width, height)
        try:
            small_arr = cv2.resize(source, (target_w, target_h), interpolation=cv2.INTER_NEAREST)
            return small_arr
        except Exception as e:
            print(f"[Mask Error] RAM resize failed: {e}")
            return np.zeros((target_h, target_w), dtype=np.uint8)

    # === 分支 2: DISK 模式 (并行IO) ===
    elif isinstance(source, str):
        # 复用原有的多进程读取逻辑
        # 限制 worker 数量，防止在已经高负载的情况下启动太多进程
        MAX_MASK_WORKERS = min(32, workers)

        def _generate_read_tasks(path, t_w, t_h):
            ds_info = gdal.Open(path)
            if ds_info is None: return []
            src_w, src_h = ds_info.RasterXSize, ds_info.RasterYSize
            ds_info = None

            chunk_height = math.ceil(t_h / MAX_MASK_WORKERS)
            if chunk_height < 16: chunk_height = 16

            tasks_list = []
            scale_y = t_h / src_h

            for i in range(0, t_h, chunk_height):
                dst_y = i
                dst_h_chunk = min(chunk_height, t_h - i)
                if dst_h_chunk <= 0: continue

                src_y_start = int(dst_y / scale_y)
                if (dst_y + dst_h_chunk) >= t_h:
                    src_y_end = src_h
                else:
                    src_y_end = int((dst_y + dst_h_chunk) / scale_y)

                src_h_chunk = src_y_end - src_y_start
                if src_h_chunk < 1: src_h_chunk = 1
                if src_y_start >= src_h: continue

                tasks_list.append({
                    'path': path, 'dst_y': dst_y, 'dst_h': dst_h_chunk, 'dst_w': t_w,
                    'src_y': src_y_start, 'src_h': src_h_chunk, 'src_w': src_w
                })
            return tasks_list

        tasks = _generate_read_tasks(source, target_w, target_h)
        result_arr = np.zeros((target_h, target_w), dtype=np.uint8)

        if not tasks: return result_arr

        with concurrent.futures.ProcessPoolExecutor(max_workers=MAX_MASK_WORKERS) as executor:
            futures = [executor.submit(_global_worker_mask_read, t) for t in tasks]
            for future in concurrent.futures.as_completed(futures):
                try:
                    dy, dh, data = future.result()
                    if data is not None:
                        result_arr[dy:dy + dh, :] = data
                except Exception:
                    pass
        return result_arr

    else:
        return np.zeros((target_h, target_w), dtype=np.uint8)


def _read_downsampled_dataset_mask(path, target_w, target_h):
    """按最近邻读取 Dataset mask；普通全有效影像不产生额外数组。"""
    ds = gdal.Open(path, gdal.GA_ReadOnly)
    if ds is None:
        raise RuntimeError(f"Cannot open raster mask source: {path}")

    try:
        band = ds.GetRasterBand(1)
        if band is None:
            raise RuntimeError(f"Raster has no readable first band: {path}")

        flags = int(band.GetMaskFlags())
        all_valid_flag = int(getattr(gdal, "GMF_ALL_VALID", 1))
        if flags & all_valid_flag:
            return None

        mask_band = band.GetMaskBand()
        if mask_band is None:
            raise RuntimeError(
                f"Raster declares a non-trivial mask but GetMaskBand failed: {path}"
            )

        mask = mask_band.ReadAsArray(
            0,
            0,
            ds.RasterXSize,
            ds.RasterYSize,
            buf_xsize=int(target_w),
            buf_ysize=int(target_h),
            resample_alg=gdal.GRA_NearestNeighbour,
        )
        if mask is None:
            raise RuntimeError(f"Failed to read raster mask: {path}")

        mask = np.asarray(mask)
        expected_shape = (int(target_h), int(target_w))
        if mask.shape != expected_shape:
            raise RuntimeError(
                "Downsampled dataset mask has an unexpected shape: "
                f"{mask.shape} != {expected_shape}"
            )
        return mask != 0
    finally:
        ds = None


def _downsample_ram_source_mask(
    source,
    source_mask,
    target_w,
    target_h,
    label,
):
    """把独立 RAM mask 以最近邻缩放到内容扫描网格。"""
    if source_mask is None:
        return None
    if not isinstance(source, np.ndarray):
        raise RuntimeError(
            f"RAM source mask {label} was provided for a non-array source"
        )

    mask = np.asarray(source_mask)
    if mask.ndim != 2 or tuple(mask.shape) != tuple(source.shape[:2]):
        raise RuntimeError(
            f"RAM source/mask {label} shape mismatch: "
            f"{source.shape[:2]} != {mask.shape}"
        )
    if mask.dtype not in (np.dtype(np.uint8), np.dtype(np.bool_)):
        raise RuntimeError(
            f"RAM source mask {label} must be uint8 or bool, got {mask.dtype}"
        )
    mask_u8 = mask if mask.dtype == np.uint8 else mask.view(np.uint8)
    resized = cv2.resize(
        mask_u8,
        (int(target_w), int(target_h)),
        interpolation=cv2.INTER_NEAREST,
    )
    return resized != 0


def compute_intersection_mask(src_A, src_B, H_matrix=None,
                              gt_A=None, proj_A=None, nodata_A=None,
                              gt_B=None, proj_B=None, nodata_B=None,
                              source_mask_A=None, source_mask_B=None,
                              io_workers=8, process_dim=4096):
    """
    计算 A 图上的有效重叠掩膜。
    修复了 Warp 分支缺少形态学膨胀导致边缘瓦片丢失的问题。
    """
    # =========================================================
    # 动态判断当前是 RAM 还是 DISK 模式，实现精准可视化打印
    # =========================================================
    if isinstance(src_A, np.ndarray) and isinstance(src_B, np.ndarray):
        run_mode = "RAM Mode"
    elif isinstance(src_A, str) and isinstance(src_B, str):
        run_mode = "DISK Mode"
    else:
        run_mode = "Hybrid Mode"

    print(f"[Mask] Computing intersection mask ({run_mode})...")

    # --- 1. 统一获取元数据 ---
    def resolve_meta(src, provided_gt, provided_proj, provided_nodata):
        if isinstance(src, str):
            if not os.path.exists(src): return 0, 0, None, None, None
            ds = gdal.Open(src)
            if ds is None:
                return 0, 0, None, None, None
            w, h = ds.RasterXSize, ds.RasterYSize
            gt = ds.GetGeoTransform()
            proj = ds.GetProjection()
            nd = ds.GetRasterBand(1).GetNoDataValue()
            ds = None
            return w, h, gt, proj, nd if nd is not None else provided_nodata
        elif isinstance(src, np.ndarray):
            h, w = src.shape[:2]
            return w, h, provided_gt, provided_proj, provided_nodata
        return 0, 0, None, None, None

    w_A, h_A, r_gt_A, r_proj_A, r_nodata_A = resolve_meta(src_A, gt_A, proj_A, nodata_A)
    w_B, h_B, r_gt_B, r_proj_B, r_nodata_B = resolve_meta(src_B, gt_B, proj_B, nodata_B)

    print(f"[Mask] Metadata -> A: {w_A}x{h_A} (ND={r_nodata_A}), B: {w_B}x{h_B} (ND={r_nodata_B})")

    def _make_validity_mask(arr, target_nodata, dataset_mask=None):
        if arr is None: return None
        # 未声明 NoData 时，合法的 0 值仍然有效；浮点 NoData 使用 isclose，
        # 避免 -9999.5 被 int() 截断后错误判断。
        finite = np.isfinite(arr)
        valid = finite.copy()
        if target_nodata is not None and np.isfinite(target_nodata):
            if np.issubdtype(arr.dtype, np.floating):
                valid &= ~np.isclose(arr, float(target_nodata), rtol=1e-6, atol=1e-8)
            else:
                valid &= arr != target_nodata
        if dataset_mask is not None:
            if dataset_mask.shape != valid.shape:
                raise RuntimeError(
                    "Dataset mask and image sample have different shapes: "
                    f"{dataset_mask.shape} != {valid.shape}"
                )
            valid &= dataset_mask
        return valid.astype(np.uint8)

    def _dilate_validity_mask(mask):
        if mask is None:
            return None
        # 只在最终目标网格膨胀一次，防止非对齐 B 掩膜在 Warp 前后重复扩张。
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7))
        return cv2.morphologyEx(mask, cv2.MORPH_DILATE, kernel, iterations=2)

    def _get_binary_mask(arr, target_nodata, dataset_mask=None):
        return _dilate_validity_mask(
            _make_validity_mask(arr, target_nodata, dataset_mask)
        )

    # --- 策略 1: 基于 Homography ---
    if H_matrix is not None:
        print("[Mask] Strategy: Using H-Matrix Geometry (Fastest).")
        try:
            corners_B = np.array([[0, 0], [w_B, 0], [w_B, h_B], [0, h_B]], dtype=np.float32).reshape(-1, 1, 2)
            corners_in_A = cv2.perspectiveTransform(corners_B, H_matrix).astype(np.int32)
            mask = np.zeros((h_A, w_A), dtype=np.uint8)
            cv2.fillConvexPoly(mask, corners_in_A, 255)
            if np.count_nonzero(mask) > 100:
                return VirtualMask(mask, (h_A, w_A))
        except Exception as e:
            print(f"[Mask Error] Geometric projection failed: {e}")

    # --- 策略 2: 基于内容扫描 ---
    print(f"[Mask] Strategy: Content-Based Scan...")

    # 匹配阶段默认使用 4096；评估只需定位抽样区域，可传较小尺寸减少扫描成本。
    PROCESS_DIM = max(256, int(process_dim))
    scale = PROCESS_DIM / max(w_A, h_A)
    w_small = int(w_A * scale)
    h_small = int(h_A * scale)

    # 1. 处理 A 图
    arr_A = _get_downsampled_data(src_A, w_small, h_small, workers=io_workers)
    dataset_mask_A = (
        _read_downsampled_dataset_mask(src_A, w_small, h_small)
        if isinstance(src_A, str)
        else _downsample_ram_source_mask(
            src_A, source_mask_A, w_small, h_small, "A"
        )
    )
    mask_A_small = _get_binary_mask(arr_A, r_nodata_A, dataset_mask_A)

    # 2. 处理 B 图
    mask_B_small = None

    is_aligned = False
    if (
        w_B == w_A and h_B == h_A and r_gt_A and r_gt_B
        and projections_match(r_proj_A, r_proj_B)
    ):
        gt_diff = sum([abs(r_gt_A[i] - r_gt_B[i]) for i in range(6)])
        if gt_diff < 1e-3: is_aligned = True

    if is_aligned:
        # 已对齐：直接读取并处理
        arr_B = _get_downsampled_data(src_B, w_small, h_small, workers=io_workers)
        dataset_mask_B = (
            _read_downsampled_dataset_mask(src_B, w_small, h_small)
            if isinstance(src_B, str)
            else _downsample_ram_source_mask(
                src_B, source_mask_B, w_small, h_small, "B"
            )
        )
        mask_B_small = _get_binary_mask(arr_B, r_nodata_B, dataset_mask_B)
    else:
        # 未对齐：Warp 模式
        print(f"[Mask] Strategy: Parallel Read -> Memory Warp...")

        # (1) 计算 B 的目标缩略尺寸
        scale_ratio = w_small / w_A
        w_B_small = max(256, int(w_B * scale_ratio))
        h_B_small = max(256, int(h_B * scale_ratio))

        # 卫星/无人机分辨率可能相差一个数量级。评估传入较小 PROCESS_DIM 时，
        # B 掩膜最终也只会 Warp 到该尺寸，超大中间数组不会增加覆盖判断精度。
        source_dim_cap = PROCESS_DIM * 2 if PROCESS_DIM < 4096 else None
        if source_dim_cap is not None and max(w_B_small, h_B_small) > source_dim_cap:
            shrink = source_dim_cap / float(max(w_B_small, h_B_small))
            w_B_small = max(32, int(round(w_B_small * shrink)))
            h_B_small = max(32, int(round(h_B_small * shrink)))
        print(f"[Mask] Source mask size: {w_B_small}x{h_B_small}")

        # (2) 读取 B 数据
        arr_B_small = _get_downsampled_data(src_B, w_B_small, h_B_small, workers=io_workers)
        dataset_mask_B = (
            _read_downsampled_dataset_mask(src_B, w_B_small, h_B_small)
            if isinstance(src_B, str)
            else _downsample_ram_source_mask(
                src_B, source_mask_B, w_B_small, h_B_small, "B"
            )
        )

        # (3) 创建 B 的 MEM Dataset
        mem_drv = gdal.GetDriverByName('MEM')
        ds_B_mem = mem_drv.Create('', w_B_small, h_B_small, 1, gdal.GDT_Byte)
        # Warp 的是显式有效性掩膜，而不是像元值。这样未声明 NoData 时，
        # 源影像中的合法 0 不会与目标画布的 0（无覆盖）混淆。
        source_valid_mask = _make_validity_mask(
            arr_B_small,
            r_nodata_B,
            dataset_mask_B,
        )
        ds_B_mem.GetRasterBand(1).WriteArray(source_valid_mask)

        if r_gt_B:
            scale_x = w_B / w_B_small
            scale_y = h_B / h_B_small
            new_gt_B = list(r_gt_B)
            new_gt_B[1] *= scale_x
            new_gt_B[5] *= scale_y
            ds_B_mem.SetGeoTransform(new_gt_B)

        if r_proj_B: ds_B_mem.SetProjection(r_proj_B)
        ds_B_mem.GetRasterBand(1).SetNoDataValue(0)

        # (4) 创建 Target MEM Dataset
        ds_mem_target = mem_drv.Create('', w_small, h_small, 1, gdal.GDT_Byte)

        if r_gt_A:
            scale_A_factor = w_A / w_small
            new_gt_A = list(r_gt_A)
            new_gt_A[1] *= scale_A_factor
            new_gt_A[5] *= scale_A_factor
            ds_mem_target.SetGeoTransform(new_gt_A)

        if r_proj_A: ds_mem_target.SetProjection(r_proj_A)

        # (5) 执行 Warp
        warp_opts = gdal.WarpOptions(
            resampleAlg=gdal.GRA_NearestNeighbour,
            dstSRS=r_proj_A,  # 显式加上 dstSRS 更稳妥
            warpOptions=["NUM_THREADS=ALL_CPUS"],
            multithread=True,
            srcBands=[1], dstBands=[1],
            srcNodata=0, dstNodata=0
        )
        gdal.Warp(ds_mem_target, ds_B_mem, options=warp_opts)

        arr_warped = ds_mem_target.GetRasterBand(1).ReadAsArray()

        # Warp 后在 A 的目标网格只膨胀一次。
        mask_B_small = _dilate_validity_mask(
            _make_validity_mask(arr_warped, 0)
        )

        ds_B_mem = None
        ds_mem_target = None

    # 求交集
    final_mask_small = cv2.bitwise_and(mask_A_small, mask_B_small)
    valid_pixels = np.count_nonzero(final_mask_small)

    coverage = valid_pixels / (w_small * h_small) * 100
    print(f"[Mask] Metadata Intersection Coverage: {coverage:.2f}%")
    print(f"[Mask] Final Mask Ready. Active Tiles: {valid_pixels}")

    return VirtualMask(final_mask_small, (h_A, w_A), coverage=coverage / 100.0)
