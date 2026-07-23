import os
import cv2
import math
import random
import threading
import time
from dataclasses import dataclass
from enum import Enum
from functools import lru_cache
import numpy as np
from osgeo import gdal, gdal_array
from tqdm import tqdm
import concurrent.futures
from scipy.interpolate import LinearNDInterpolator
from multi_model_registration.common.gdal_env import fix_proj_path, gdal_error_handler, setup_gdal_single_thread
from multi_model_registration.common.geospatial import estimate_gsd_m, projections_match
from multi_model_registration.common.image_features import build_eval_feature as _build_eval_feature
from multi_model_registration.common.image_features import compute_structure_confidence_map as _compute_structure_confidence_map
from multi_model_registration.common.image_features import eval_patch_quality as _eval_patch_quality
from multi_model_registration.pipeline.logging import SuppressPrints
from multi_model_registration.evaluation.bounded_executor import iter_bounded_results

try:
    from multi_model_registration.io.mask import compute_intersection_mask
except ImportError:
    compute_intersection_mask = None


# ==========================================
# 0. 环境配置
# ==========================================
gdal.PushErrorHandler(gdal_error_handler)
fix_proj_path()

# 全局设为 1，完全依靠 Python 的 ThreadPool 进行并行
setup_gdal_single_thread()


# 每个评估线程复用自己打开的 GDAL 句柄，避免每个窗口重复 Open/Close 大文件。
_EVAL_THREAD_LOCAL = threading.local()


class _ReadStatus(str, Enum):
    OK = "OK"
    NODATA = "NODATA"
    IO_ERROR = "IO_ERROR"


@dataclass(frozen=True)
class _WindowReadResult:
    """内部窗口读取结果；异常与真实无数据窗口分开记录。"""

    status: _ReadStatus
    array: object = None
    source: str = ""
    window: tuple = ()
    error_type: str = ""
    message: str = ""


class _WorkerStatus(str, Enum):
    OK = "OK"
    NODATA = "NODATA"
    LOW_TEXTURE = "LOW_TEXTURE"
    WORKER_ERROR = "WORKER_ERROR"


@dataclass(frozen=True)
class _EvaluationWorkerResult:
    """冻结评估 worker 的四类顶层状态，不改变各状态的计入规则。"""

    status: _WorkerStatus
    metrics: object = None
    coords: tuple = ()
    error_category: str = ""
    error_stage: str = ""
    error_type: str = ""
    message: str = ""
    source: str = ""
    window: tuple = ()


def _source_description(source):
    return os.path.abspath(source) if isinstance(source, str) else type(source).__name__


def _read_result(array, source, window):
    return _WindowReadResult(
        status=_ReadStatus.OK if array is not None else _ReadStatus.NODATA,
        array=array,
        source=_source_description(source),
        window=tuple(window),
    )


def _read_error(source, window, exc):
    return _WindowReadResult(
        status=_ReadStatus.IO_ERROR,
        source=_source_description(source),
        window=tuple(window),
        error_type=type(exc).__name__,
        message=str(exc),
    )


def _worker_error_from_read(coords, stage, read_result):
    return _EvaluationWorkerResult(
        status=_WorkerStatus.WORKER_ERROR,
        coords=tuple(coords),
        error_category="io",
        error_stage=stage,
        error_type=read_result.error_type,
        message=read_result.message,
        source=read_result.source,
        window=read_result.window,
    )


@lru_cache(maxsize=16)
def _get_hanning_window(width, height):
    """按窗口尺寸缓存 Hanning 窗，供相位相关和 LDI 频域计算复用。"""
    return cv2.createHanningWindow((int(width), int(height)), cv2.CV_32F)


def _resize_pair_for_max_size(image_a, image_b, max_size):
    """等比例缩小一对同尺寸窗口，并返回从缩小尺寸恢复到原尺寸的比例。"""
    height, width = image_a.shape
    max_size = int(max_size or 0)
    if max_size <= 0 or max(height, width) <= max_size:
        return image_a, image_b, 1.0, 1.0

    scale = max_size / float(max(height, width))
    dst_width = max(32, int(round(width * scale)))
    dst_height = max(32, int(round(height * scale)))
    resized_a = cv2.resize(image_a, (dst_width, dst_height), interpolation=cv2.INTER_AREA)
    resized_b = cv2.resize(image_b, (dst_width, dst_height), interpolation=cv2.INTER_AREA)
    return resized_a, resized_b, width / dst_width, height / dst_height


# ==========================================
# 1. 核心辅助函数
# ==========================================
def compute_structure_confidence_map(img_np, blur_ksize=5, eps=1e-6):
    return _compute_structure_confidence_map(
        img_np,
        blur_ksize=blur_ksize,
        eps=eps,
        gradient_operator="scharr"
    )


def build_eval_feature(img_np, method="STRUCTURE_GRAD", blur_ksize=5, eps=1e-6):
    return _build_eval_feature(
        img_np,
        method=method,
        blur_ksize=blur_ksize,
        eps=eps
    )


def eval_patch_quality(img_np, blur_ksize=5):
    return _eval_patch_quality(img_np, blur_ksize=blur_ksize)


def calculate_patch_metrics(img_ref, img_res, img_orig=None,
                            feature_method="STRUCTURE_GRAD",
                            structure_blur=5,
                            pcr_thresh=0.05,
                            correlation_max_size=512,
                            ldi_max_size=256,
                            raise_on_error=False):
    """
    综合评估 (终极区分版)：
    引入 EPR (信息熵保留率) 和 G-SSIM (梯度结构相似度)，对撕裂极度敏感。
    """
    if img_ref.shape != img_res.shape: return None

    i_ref = img_ref.astype(np.float32)
    i_res = img_res.astype(np.float32)

    # TDI (梯度各向异性)
    def compute_tdi(img_res, img_ref):
        # 提取有效区域 (排除纯黑的 NoData 区域)
        mask_ref = img_ref > 1e-3
        mask_res = img_res > 1e-3

        area_ref = np.sum(mask_ref)
        area_res = np.sum(mask_res)

        loss_score = 0.0
        if area_ref > 500:
            loss_ratio = max(0.0, (area_ref - area_res) / area_ref)
            if loss_ratio > 0.05:
                loss_score = min(100.0, loss_ratio * 100.0)

        ani_score = 0.0
        if area_res > 500:
            # 仅在有数据的区域算梯度
            dx = np.abs(cv2.Sobel(img_res, cv2.CV_32F, 1, 0, ksize=3)[mask_res])
            dy = np.abs(cv2.Sobel(img_res, cv2.CV_32F, 0, 1, ksize=3)[mask_res])

            mean_dx, mean_dy = np.mean(dx), np.mean(dy)
            if mean_dx > 1e-3 and mean_dy > 1e-3:
                ratio = max(mean_dx / (mean_dy + 1e-5), mean_dy / (mean_dx + 1e-5))
                if ratio > 3.0:
                    ani_score = min(100.0, (ratio - 3.0) / 5.0 * 100.0)

        # TDI 取两者中最严重的情况（只要丢图了或者拉扯了，都算撕裂）
        return max(loss_score, ani_score)

    tdi_score = compute_tdi(i_res, i_ref)

    # 只要 TDI 分数超过 20%，就判定这个窗口已经被撕裂 (Torn)
    torn_flag = bool(tdi_score > 20.0)

    # 相位相关只需要保留主要结构。对卫星大窗口先缩到有界尺寸，再把位移按比例
    # 换算回原始参考影像像素，可避免 1024/2048 窗口反复执行超大 FFT。
    corr_ref, corr_res, corr_scale_x, corr_scale_y = _resize_pair_for_max_size(
        i_ref, i_res, correlation_max_size
    )
    g_ref = build_eval_feature(corr_ref, method=feature_method, blur_ksize=structure_blur)
    g_res = build_eval_feature(corr_res, method=feature_method, blur_ksize=structure_blur)

    h, w = g_ref.shape
    hann = _get_hanning_window(w, h)

    try:
        shift, pcr_geo = cv2.phaseCorrelate(g_ref, g_res, window=hann)
        if pcr_geo > pcr_thresh:
            shift_err = math.sqrt(
                (shift[0] * corr_scale_x) ** 2
                + (shift[1] * corr_scale_y) ** 2
            )
            failed_corr = False
        else:
            shift_err = None
            failed_corr = True

        # --- 3. 结构完整性评估 (EPR & LDI) ---
        epr = 1.0
        ldi_score = 0.0

        if img_orig is not None and img_orig.shape == img_res.shape:
            i_orig = img_orig.astype(np.float32)

            # EPR: 香农信息熵保留率
            def entropy(img):
                valid_pixels = img[(img > 0) & (img < 255)]
                if len(valid_pixels) < 100: return 0.0
                hist = np.bincount(valid_pixels.astype(np.uint8).ravel(), minlength=256)
                p = hist[hist > 0] / np.sum(hist)
                return -np.sum(p * np.log2(p))

            ent_orig, ent_res = entropy(i_orig), entropy(i_res)
            if ent_orig < 0.5:
                epr = 0.0 if ent_res > 0.5 else 1.0
            else:
                epr = min(1.0, ent_res / ent_orig)

            # LDI 只关心频谱形状，不需要和相位相关使用同样大的窗口。独立限制到
            # 较小尺寸可显著减少两次二维 FFT，同时保留对撕裂/拉伸的敏感性。
            ldi_orig, ldi_res, _, _ = _resize_pair_for_max_size(
                i_orig, i_res, ldi_max_size
            )
            ldi_h, ldi_w = ldi_orig.shape
            ldi_hann = _get_hanning_window(ldi_w, ldi_h)
            f_orig = np.log1p(
                np.abs(np.fft.fftshift(np.fft.fft2(ldi_orig * ldi_hann)))
            ).astype(np.float32)
            f_res = np.log1p(
                np.abs(np.fft.fftshift(np.fft.fft2(ldi_res * ldi_hann)))
            ).astype(np.float32)
            ncc_fft = cv2.matchTemplate(f_orig, f_res, cv2.TM_CCOEFF_NORMED)[0][0]
            ldi_score = max(0.0, (1.0 - ncc_fft) * 100.0)

        return {
            "torn": torn_flag,
            "failed_corr": failed_corr,
            "shift_err": shift_err,
            "pcr_geo": pcr_geo,
            "tdi": tdi_score,
            "epr": epr,
            "ldi": ldi_score
        }
    except Exception:
        if raise_on_error:
            raise
        return {"torn": torn_flag, "failed_corr": True, "shift_err": None, "tdi": tdi_score}


# ==========================================
# 地理窗口快速读取
# ==========================================
def _open_thread_local_dataset(path):
    """在当前评估线程中复用只读 GDAL Dataset。"""
    cache = getattr(_EVAL_THREAD_LOCAL, "datasets", None)
    if cache is None:
        cache = {}
        _EVAL_THREAD_LOCAL.datasets = cache
    key = os.path.abspath(path)
    dataset = cache.get(key)
    if dataset is None:
        dataset = gdal.Open(path)
        if dataset is not None:
            cache[key] = dataset
    return dataset


def _first_band_view(image):
    """从二维或常见 CHW/HWC 数组中取得第一波段，且尽量避免复制。"""
    image = np.asarray(image)
    if image.ndim == 2:
        return image
    if image.ndim != 3:
        return None
    if image.shape[0] <= 4 and image.shape[0] < image.shape[-1]:
        return image[0]
    return image[..., 0]


def _normalize_warp_patch(image):
    """保持原 Warp 读取行为：非 uint8 窗口按局部动态范围压缩到 8 bit。"""
    if image is None:
        return None
    image = np.nan_to_num(image)
    if image.dtype == np.uint8:
        return image
    minimum = np.min(image)
    maximum = np.max(image)
    if maximum > minimum:
        return ((image - minimum) / (maximum - minimum) * 255).astype(np.uint8)
    return image.astype(np.uint8)


# 保留原私有名称，兼容外部脚本和旧测试；实现统一来自 common.geospatial。
_projections_match = projections_match
_estimate_gsd_m = estimate_gsd_m


def can_direct_geo_read(source_meta, target_srs):
    """同投影、无旋转的栅格可跳过逐窗口 gdal.Warp。"""
    if not source_meta or not source_meta[0]:
        return False
    geotransform = source_meta[0]
    source_proj = source_meta[1] if len(source_meta) > 1 else None
    north_up = abs(geotransform[2]) < 1e-12 and abs(geotransform[4]) < 1e-12
    return north_up and _projections_match(source_proj, target_srs)


def _resolve_eval_source_meta(source, provided_meta):
    """优先使用调用方元数据；路径输入缺失时只读取一次文件头。"""
    if provided_meta and provided_meta[0]:
        return provided_meta
    if not isinstance(source, str):
        return provided_meta
    dataset = gdal.Open(source)
    if dataset is None:
        return provided_meta
    try:
        return dataset.GetGeoTransform(), dataset.GetProjection()
    finally:
        dataset = None


def fast_read_geospatial(
    source,
    geo_bounds,
    target_size,
    source_meta,
    normalize=False,
    structured=False,
):
    """按地理边界直接读取并重采样窗口，避免为每个样本创建 gdal.Warp。"""
    window = tuple(geo_bounds) + tuple(target_size)

    def finish(array):
        return _read_result(array, source, window) if structured else array

    if not source_meta or not source_meta[0]:
        return finish(None)
    try:
        geotransform = source_meta[0]
        inv_gt = gdal.InvGeoTransform(geotransform)
        if inv_gt is None:
            return finish(None)

        def geo2pix(gx, gy):
            return (
                inv_gt[0] + gx * inv_gt[1] + gy * inv_gt[2],
                inv_gt[3] + gx * inv_gt[4] + gy * inv_gt[5],
            )

        corners = (
            geo2pix(geo_bounds[0], geo_bounds[1]),
            geo2pix(geo_bounds[2], geo_bounds[1]),
            geo2pix(geo_bounds[2], geo_bounds[3]),
            geo2pix(geo_bounds[0], geo_bounds[3]),
        )
        min_px = int(math.floor(min(point[0] for point in corners)))
        max_px = int(math.ceil(max(point[0] for point in corners)))
        min_py = int(math.floor(min(point[1] for point in corners)))
        max_py = int(math.ceil(max(point[1] for point in corners)))
        req_w = max_px - min_px
        req_h = max_py - min_py
        if req_w <= 0 or req_h <= 0:
            return finish(None)

        if isinstance(source, np.ndarray):
            array = _first_band_view(source)
            if array is None:
                return finish(None)
            full_h, full_w = array.shape
            dataset = None
        elif isinstance(source, str):
            dataset = _open_thread_local_dataset(source)
            if dataset is None:
                if structured:
                    return _read_error(
                        source,
                        window,
                        RuntimeError("GDAL failed to open raster"),
                    )
                return None
            full_w, full_h = dataset.RasterXSize, dataset.RasterYSize
            array = None
        elif hasattr(source, "GetRasterBand"):
            dataset = source
            full_w, full_h = dataset.RasterXSize, dataset.RasterYSize
            array = None
        else:
            return finish(None)

        act_x1 = max(0, min_px)
        act_y1 = max(0, min_py)
        act_x2 = min(full_w, max_px)
        act_y2 = min(full_h, max_py)
        act_w = act_x2 - act_x1
        act_h = act_y2 - act_y1
        if act_w <= 0 or act_h <= 0:
            return finish(None)

        target_w, target_h = int(target_size[0]), int(target_size[1])
        scale_x = target_w / float(req_w)
        scale_y = target_h / float(req_h)
        buf_w = max(1, int(round(act_w * scale_x)))
        buf_h = max(1, int(round(act_h * scale_y)))

        if array is not None:
            chunk = array[act_y1:act_y2, act_x1:act_x2]
            resized = cv2.resize(chunk, (buf_w, buf_h), interpolation=cv2.INTER_LINEAR)
        else:
            band = dataset.GetRasterBand(1)
            try:
                resized = band.ReadAsArray(
                    act_x1, act_y1, act_w, act_h,
                    buf_xsize=buf_w, buf_ysize=buf_h,
                    resample_alg=gdal.GRA_Bilinear,
                )
            except TypeError:
                resized = band.ReadAsArray(
                    act_x1, act_y1, act_w, act_h,
                    buf_xsize=buf_w, buf_ysize=buf_h,
                )
        if resized is None:
            return finish(None)

        output = np.zeros((target_h, target_w), dtype=resized.dtype)
        paste_x = max(0, int(round((act_x1 - min_px) * scale_x)))
        paste_y = max(0, int(round((act_y1 - min_py) * scale_y)))
        copy_w = min(resized.shape[1], target_w - paste_x)
        copy_h = min(resized.shape[0], target_h - paste_y)
        if copy_w <= 0 or copy_h <= 0:
            return finish(None)
        output[paste_y:paste_y + copy_h, paste_x:paste_x + copy_w] = resized[:copy_h, :copy_w]
        result = _normalize_warp_patch(output) if normalize else output
        return finish(result)
    except Exception as exc:
        return _read_error(source, window, exc) if structured else None


def fast_read_unwarped(src_path, geo_bounds, target_size, mov_meta):
    """兼容旧调用：在同一投影下直接读取未变形影像窗口。"""
    return fast_read_geospatial(src_path, geo_bounds, target_size, mov_meta)


def array_to_mem_ds(img_array, gt, proj, block_ysize=1024):
    """
    将数组转为 MEM Dataset
    1. 尝试使用 OpenNumPyArray 实现零拷贝加载（毫秒级）。
    2. 如果失败，回退到分块写入模式（降低内存峰值）。
    """
    if img_array is None: return None

    # --- 1. 维度标准化 ---
    # 统一转换为 (bands, rows, cols) 或 (rows, cols)
    if img_array.ndim == 2:
        rows, cols = img_array.shape
        bands = 1
        final_array = img_array
    elif img_array.ndim == 3:
        if img_array.shape[0] < img_array.shape[2]:
            bands, rows, cols = img_array.shape
            final_array = img_array
        else:
            rows, cols, bands = img_array.shape
            final_array = img_array.transpose(2, 0, 1)
    else:
        return None

    # --- 2. 尝试零拷贝 (Zero-Copy) ---
    # 这是最快的方法，直接让 GDAL 包装 Numpy 内存，不进行复制
    try:
        # gdal_array.OpenNumPyArray 要求输入必须是 (bands, y, x) 或 (y, x)
        # 且内存必须是 C-contiguous 的（transpose后的数组可能不是，需要以此判断）
        if final_array.flags['C_CONTIGUOUS']:
            ds = gdal_array.OpenNumPyArray(final_array, False)  # False =不仅只读，允许后续操作
            if ds is not None:
                if gt: ds.SetGeoTransform(gt)
                if proj: ds.SetProjection(proj)
                return ds
    except:
        pass  # 如果失败，回退到传统方法

    # --- 3. 传统方法：创建 MEM 并分块写入 (Block-wise Write) ---

    # 获取 GDAL 类型
    try:
        gdal_type = gdal_array.NumericTypeCodeToGDALTypeCode(final_array.dtype)
    except:
        gdal_type = gdal.GDT_Byte

    if gdal_type is None:
        gdal_type = gdal.GDT_Byte
        final_array = final_array.astype(np.uint8)

    mem_driver = gdal.GetDriverByName('MEM')
    ds = mem_driver.Create('', cols, rows, bands, gdal_type)

    if gt: ds.SetGeoTransform(gt)
    if proj: ds.SetProjection(proj)

    # 分块写入逻辑
    for b in range(bands):
        gdal_band = ds.GetRasterBand(b + 1)
        if bands == 1 and final_array.ndim == 2:
            band_data = final_array
        else:
            band_data = final_array[b]

        # 写入数据
        gdal_band.WriteArray(band_data)

    return ds


def get_crop_from_array(img_arr, x, y, w, h):
    """ 内存切片 (不涉及 GDAL) """
    full_h, full_w = img_arr.shape
    req_x, req_y = int(x), int(y)
    act_x1, act_y1 = max(0, min(req_x, full_w)), max(0, min(req_y, full_h))
    act_x2, act_y2 = max(0, min(req_x + w, full_w)), max(0, min(req_y + h, full_h))

    if (act_x2 - act_x1) <= 0 or (act_y2 - act_y1) <= 0: return np.zeros((h, w), dtype=np.uint8)
    chunk = img_arr[act_y1:act_y2, act_x1:act_x2]

    if chunk.shape[0] != h or chunk.shape[1] != w:
        out_arr = np.zeros((h, w), dtype=np.uint8)
        px, py = act_x1 - req_x, act_y1 - req_y
        out_arr[py:py + chunk.shape[0], px:px + chunk.shape[1]] = chunk
        return out_arr
    return chunk


# ==========================================
# 2. 健壮的 IO 函数
# ==========================================
def robust_read_ref(src_ref, rx, ry, rw, rh, ref_meta, structured=False):
    """
    src_ref: 可能是 gdal.Dataset, np.ndarray, 或 str (Path)
    """
    window = (int(rx), int(ry), int(rw), int(rh))

    def finish(array):
        return _read_result(array, src_ref, window) if structured else array

    # 1. Dataset 对象 (共享内存模式 )
    if hasattr(src_ref, 'ReadAsArray') or isinstance(src_ref, gdal.Dataset):
        try:
            return finish(src_ref.GetRasterBand(1).ReadAsArray(*window))
        except Exception as exc:
            return _read_error(src_ref, window, exc) if structured else None

    if isinstance(src_ref, np.ndarray):
        try:
            return finish(get_crop_from_array(src_ref, rx, ry, rw, rh))
        except Exception as exc:
            return _read_error(src_ref, window, exc) if structured else None

    if isinstance(src_ref, str):
        ds = _open_thread_local_dataset(src_ref)
        if ds is None:
            error = RuntimeError("GDAL failed to open raster")
            return _read_error(src_ref, window, error) if structured else None
        try:
            return finish(ds.GetRasterBand(1).ReadAsArray(*window))
        except Exception as exc:
            return _read_error(src_ref, window, exc) if structured else None

    return finish(None)


def _open_thread_local_array_dataset(image, geotransform, projection):
    """每个线程只为同一内存影像创建一次 GDAL MEM 包装。"""
    cache = getattr(_EVAL_THREAD_LOCAL, "array_datasets", None)
    if cache is None:
        cache = {}
        _EVAL_THREAD_LOCAL.array_datasets = cache
    key = (
        id(image),
        tuple(geotransform) if geotransform is not None else None,
        projection or "",
    )
    dataset = cache.get(key)
    if dataset is None:
        dataset = array_to_mem_ds(image, geotransform, projection)
        if dataset is not None:
            cache[key] = dataset
    return dataset


def robust_warp_read_mov(src_mov, geo_bounds, target_size, target_srs,
                         specific_gt=None, specific_proj=None, fallback_gt=None,
                         structured=False):
    """
    执行 Warp 读取。关键：不使用全局锁，而是确保 input handle 是线程局部的。
    """
    ds_src = None
    should_close = False
    window = tuple(geo_bounds) + tuple(target_size)

    def finish(array):
        return _read_result(array, src_mov, window) if structured else array

    # --- A. 确定输入源 (在每个线程内部创建 Handle) ---

    # 1. 如果传入的是 Dataset 对象 (共享句柄)
    #  evaluate 模块尽量不传 Dataset，只传 Array 或 Path
    if hasattr(src_mov, 'GetGeoTransform') or isinstance(src_mov, gdal.Dataset):
        ds_src = src_mov
        should_close = False

        # 2. 如果是 Numpy 数组 (纯数据，线程安全)
    elif isinstance(src_mov, np.ndarray):
        use_gt = specific_gt if specific_gt else fallback_gt
        use_proj = specific_proj if specific_proj else target_srs
        # 同一线程复用 MEM 包装，避免每个采样窗口重新包装甚至复制整幅大图。
        ds_src = _open_thread_local_array_dataset(src_mov, use_gt, use_proj)
        should_close = False

    # 3. 如果是 路径 (字符串，线程安全)
    elif isinstance(src_mov, str):
        ds_raw = _open_thread_local_dataset(src_mov)
        if ds_raw:
            curr_gt = ds_raw.GetGeoTransform()
            is_bad = (curr_gt is None) or (curr_gt == (0, 1, 0, 0, 0, 1))
            if is_bad and fallback_gt:
                w, h = ds_raw.RasterXSize, ds_raw.RasterYSize
                vrt_opts = gdal.TranslateOptions(
                    format="VRT",
                    outputSRS=target_srs,
                    outputBounds=[
                        fallback_gt[0],
                        fallback_gt[3] + h * fallback_gt[5],
                        fallback_gt[0] + w * fallback_gt[1],
                        fallback_gt[3]
                    ]
                )
                ds_src = gdal.Translate('', ds_raw, options=vrt_opts)
                should_close = True

            else:
                ds_src = ds_raw
                # 路径 Dataset 属于当前线程缓存，在整个评估阶段复用。
                should_close = False

    if ds_src is None:
        error = RuntimeError("GDAL failed to prepare warp source")
        return _read_error(src_mov, window, error) if structured else None

    # --- B. 执行 Warp (无锁并行) ---
    arr = None
    try:
        warp_opts = gdal.WarpOptions(
            format='MEM',
            outputBounds=geo_bounds,
            width=target_size[0], height=target_size[1],
            dstSRS=target_srs,
            resampleAlg=gdal.GRA_Bilinear,
            srcNodata=0, dstNodata=0,
            warpOptions=["NUM_THREADS=1"],
            multithread=False
        )

        ds_res = gdal.Warp('', ds_src, options=warp_opts)

        if ds_res:
            arr = ds_res.GetRasterBand(1).ReadAsArray()
            arr = _normalize_warp_patch(arr)
    except Exception as exc:
        if should_close:
            ds_src = None
        return _read_error(src_mov, window, exc) if structured else None

    if should_close:
        ds_src = None

    return finish(arr)


def compute_academic_rmse(pts_ref, pts_src, split_ratio=0.8, seed=42):
    """计算匹配控制点场的留出插值一致性，不代表独立检查点绝对精度。"""
    num_pts = len(pts_ref)
    if num_pts < 10:
        return None

    indices = np.arange(num_pts)
    np.random.seed(seed)
    np.random.shuffle(indices)

    train_size = int(num_pts * split_ratio)
    ctrl_idx, check_idx = indices[:train_size], indices[train_size:]

    pts_ctrl_ref, pts_ctrl_src = pts_ref[ctrl_idx], pts_src[ctrl_idx]
    pts_check_ref, pts_check_src = pts_ref[check_idx], pts_src[check_idx]

    try:
        # 使用 80% 的控制点构建局部 Delaunay 形变场
        interp_x = LinearNDInterpolator(pts_ctrl_src, pts_ctrl_ref[:, 0])
        interp_y = LinearNDInterpolator(pts_ctrl_src, pts_ctrl_ref[:, 1])

        # 预测 20% 检查点变形后的坐标
        pred_x = interp_x(pts_check_src)
        pred_y = interp_y(pts_check_src)

        # 过滤掉由于处在凸包外部而导致插值出 NaN 的点
        valid_mask = ~np.isnan(pred_x)
        pts_check_pred = np.column_stack((pred_x[valid_mask], pred_y[valid_mask]))
        pts_check_ref_valid = pts_check_ref[valid_mask]

        if len(pts_check_ref_valid) == 0:
            return None

        # 计算残差
        errors = np.sqrt(np.sum((pts_check_ref_valid - pts_check_pred) ** 2, axis=1))

        return {
            "rmse": np.sqrt(np.mean(errors ** 2)),
            "mae": np.mean(errors),
            "max_err": np.max(errors),
            "num_ctrl": len(pts_ctrl_src),
            "num_check": len(pts_check_src)
        }
    except Exception as e:
        print(f"[Academic Error] Delaunay Interpolation failed: {e}")
        return None


# ==========================================
# 3. 主评估逻辑
# ==========================================
def evaluate_registration_quality(stage_name, src_ref, src_mov_warped,
                                  src_mov_unwarped=None,
                                  ref_meta=None, mov_meta=None, unwarped_meta=None,
                                  sample_num=1024,
                                  physical_window_m=None,
                                  fallback_window_px=1024,
                                  strict_thresh=5.0,
                                  loose_thresh=10.0,
                                  io_workers=16,
                                  seed=42,
                                  feature_method="STRUCTURE_GRAD",
                                  structure_blur=5,
                                  low_texture_thresh=0.05,
                                  pcr_thresh=0.05,
                                  return_metric="mean",
                                  mask_max_dim=1024,
                                  correlation_max_size=512,
                                  ldi_max_size=256,
                                  max_pending_factor=2,
                                  attempt_factor=32,
                                  use_direct_read=True):
    evaluation_started = time.perf_counter()
    print(f"[{stage_name}] Initializing Evaluation Pipeline...")
    rng = random.Random(seed)
    print(f"[{stage_name}] Evaluation random seed: {seed}")
    io_workers = max(1, int(io_workers))

    W_ref, H_ref = 0, 0
    ref_gt, ref_proj = None, None

    if isinstance(src_ref, str):
        ds_tmp = gdal.Open(src_ref)
        if ds_tmp is None:
            print(f"[{stage_name}] 无法打开参考影像: {src_ref}")
            return None
        W_ref, H_ref = ds_tmp.RasterXSize, ds_tmp.RasterYSize
        ref_gt, ref_proj = ds_tmp.GetGeoTransform(), ds_tmp.GetProjection()
        ds_tmp = None
        ref_source = src_ref
    elif isinstance(src_ref, np.ndarray):
        ref_source = src_ref
        W_ref, H_ref = src_ref.shape[1], src_ref.shape[0]
        ref_gt, ref_proj = ref_meta
    else:
        return None

    mov_meta = _resolve_eval_source_meta(src_mov_warped, mov_meta)
    if src_mov_unwarped is not None:
        unwarped_meta = _resolve_eval_source_meta(src_mov_unwarped, unwarped_meta)

    # 与 3c825088 保持一致：EVAL_WINDOW_SIZE 表示物理米数。对于投影坐标影像，
    # 使用 GeoTransform 的米制分辨率换算成像素窗口，并取最接近的 2 次幂；
    # 经纬度影像的原始分辨率是度，沿用历史逻辑使用 fallback_window_px。
    window_size = fallback_window_px
    if physical_window_m is not None and ref_gt is not None:
        gsd_m = abs(ref_gt[1])
        if gsd_m > 0.001:
            base_px = physical_window_m / gsd_m
            calc_win = 2 ** round(math.log2(base_px))
            window_size = max(128, min(2048, calc_win))
            print(
                f"[{stage_name}] Standardized Window: {window_size} px (Target: {physical_window_m}m, GSD: {gsd_m:.2f}m)")

    total_attempts = max(256, int(sample_num) * max(1, int(attempt_factor)))

    margin = window_size // 2

    if W_ref <= window_size or H_ref <= window_size:
        print(f"[{stage_name}] 错误: 图像尺寸 ({W_ref}x{H_ref}) 小于或等于评估窗口大小 ({window_size})。无法切片。")
        return None

    active_mask = None
    mask_error = None
    mask_status = "ok"
    if compute_intersection_mask is not None:
        mask_started = time.perf_counter()
        try:
            gt_B = mov_meta[0] if mov_meta else None
            proj_B = mov_meta[1] if mov_meta else None
            with SuppressPrints():
                active_mask = compute_intersection_mask(
                    src_A=ref_source, src_B=src_mov_warped,
                    gt_A=ref_gt, proj_A=ref_proj, nodata_A=0,
                    gt_B=gt_B, proj_B=proj_B, nodata_B=0,
                    io_workers=io_workers,
                    process_dim=mask_max_dim,
                )
        except Exception as exc:
            mask_error = f"{type(exc).__name__}: {exc}"
        if active_mask is None and mask_error is None:
            mask_error = "mask builder returned no mask"
        mask_elapsed = time.perf_counter() - mask_started
        if mask_error is None:
            print(
                f"[{stage_name}] Intersection mask: mask_status=ok, stage={stage_name}; ready in "
                f"{mask_elapsed:.2f}s (max_dim={mask_max_dim})."
            )
        else:
            mask_status = "fallback_full_extent"
            print(
                f"[{stage_name}] Warning: Intersection mask: "
                f"mask_status=fallback_full_extent, stage={stage_name}, "
                f"failure_reason={mask_error}; continuing without mask after "
                f"{mask_elapsed:.2f}s."
            )
    else:
        mask_status = "fallback_full_extent"
        mask_error = "intersection mask module unavailable"
        print(
            f"[{stage_name}] Warning: Intersection mask: "
            f"mask_status=fallback_full_extent, stage={stage_name}, "
            f"failure_reason={mask_error}; continuing without mask."
        )
    mask_fallback_count = int(mask_status == "fallback_full_extent")

    max_cx = max(margin, W_ref - margin - 1)
    max_cy = max(margin, H_ref - margin - 1)

    def _candidate_coords():
        """按 3c825088 的顺序均匀抽样；仅将任务生成改为惰性以控制内存。"""
        yielded = 0
        searched = 0
        max_search_attempts = total_attempts * 10
        while yielded < total_attempts and searched < max_search_attempts:
            searched += 1
            cx = rng.randint(margin, max_cx)
            cy = rng.randint(margin, max_cy)
            if active_mask is not None and active_mask[cy, cx] == 0:
                continue
            yielded += 1
            yield cx, cy

    direct_mov_read = bool(
        use_direct_read and can_direct_geo_read(mov_meta, ref_proj)
    )
    direct_orig_read = bool(
        use_direct_read
        and src_mov_unwarped is not None
        and can_direct_geo_read(unwarped_meta, ref_proj)
    )
    print(
        f"[{stage_name}] Window reader: warped={'direct' if direct_mov_read else 'GDAL Warp'}, "
        f"original={'direct' if direct_orig_read else 'GDAL Warp' if src_mov_unwarped is not None else 'disabled'}"
    )

    def _worker(coords):
        try:
            cx, cy = coords
            rx, ry = cx - window_size // 2, cy - window_size // 2
            rw, rh = window_size, window_size

            ref_read = robust_read_ref(
                ref_source, rx, ry, rw, rh, None, structured=True
            )
            if ref_read.status is _ReadStatus.IO_ERROR:
                return _worker_error_from_read(coords, "reference_read", ref_read)
            p_ref = ref_read.array
            if p_ref is None or np.mean(p_ref) < 1:
                return _EvaluationWorkerResult(status=_WorkerStatus.NODATA)
            if low_texture_thresh > 0:
                patch_quality = eval_patch_quality(p_ref, blur_ksize=structure_blur)
                if patch_quality < low_texture_thresh:
                    return _EvaluationWorkerResult(status=_WorkerStatus.LOW_TEXTURE)

            ulx = ref_gt[0] + rx * ref_gt[1] if ref_gt else rx
            uly = ref_gt[3] + ry * ref_gt[5] if ref_gt else ry

            if ref_gt:
                geo_bounds = [min(ulx, ulx + rw * ref_gt[1]), min(uly, uly + rh * ref_gt[5]),
                              max(ulx, ulx + rw * ref_gt[1]), max(uly, uly + rh * ref_gt[5])]
            else:
                geo_bounds = [rx, ry, rx + rw, ry + rh]

            if direct_mov_read:
                warped_read = fast_read_geospatial(
                    src_mov_warped,
                    geo_bounds,
                    (rw, rh),
                    mov_meta,
                    normalize=True,
                    structured=True,
                )
            else:
                warped_read = robust_warp_read_mov(
                    src_mov_warped, geo_bounds, (rw, rh), ref_proj,
                    specific_gt=mov_meta[0] if mov_meta else None,
                    specific_proj=mov_meta[1] if mov_meta else None,
                    fallback_gt=ref_gt,
                    structured=True,
                )
            if warped_read.status is _ReadStatus.IO_ERROR:
                return _worker_error_from_read(coords, "warped_read", warped_read)
            p_mov_warp = warped_read.array
            if p_mov_warp is None or np.mean(p_mov_warp) < 1:
                return _EvaluationWorkerResult(status=_WorkerStatus.NODATA)

            p_mov_orig = None
            if src_mov_unwarped is not None:
                if direct_orig_read:
                    original_read = fast_read_geospatial(
                        src_mov_unwarped,
                        geo_bounds,
                        (rw, rh),
                        source_meta=unwarped_meta,
                        normalize=True,
                        structured=True,
                    )
                else:
                    original_read = robust_warp_read_mov(
                        src_mov_unwarped, geo_bounds, (rw, rh), ref_proj,
                        specific_gt=unwarped_meta[0] if unwarped_meta else None,
                        specific_proj=unwarped_meta[1] if unwarped_meta else None,
                        fallback_gt=None,
                        structured=True,
                    )
                if original_read.status is _ReadStatus.IO_ERROR:
                    return _worker_error_from_read(coords, "original_read", original_read)
                p_mov_orig = original_read.array

            try:
                metrics = calculate_patch_metrics(
                    p_ref, p_mov_warp, p_mov_orig,
                    feature_method=feature_method,
                    structure_blur=structure_blur,
                    pcr_thresh=pcr_thresh,
                    correlation_max_size=correlation_max_size,
                    ldi_max_size=ldi_max_size,
                    raise_on_error=True,
                )
                if metrics is None:
                    raise ValueError("metric calculator returned no result")
                return _EvaluationWorkerResult(
                    status=_WorkerStatus.OK,
                    metrics=metrics,
                )
            except Exception as exc:
                return _EvaluationWorkerResult(
                    status=_WorkerStatus.WORKER_ERROR,
                    coords=tuple(coords),
                    error_category="calculation",
                    error_stage="patch_metrics",
                    error_type=type(exc).__name__,
                    message=str(exc),
                )
        except Exception as e:
            return _EvaluationWorkerResult(
                status=_WorkerStatus.WORKER_ERROR,
                coords=tuple(coords),
                error_category="implementation",
                error_stage="worker",
                error_type=type(e).__name__,
                message=str(e),
            )

    valid_shift_results = []
    structural_results = []
    torn_count = 0
    failed_corr_count = 0
    low_texture_count = 0
    nodata_count = 0
    worker_error_count = 0
    io_error_count = 0
    first_worker_errors = []
    attempted_count = 0

    max_pending = max(io_workers, io_workers * max(1, int(max_pending_factor)))
    print(
        f"[{stage_name}] Scheduler: workers={io_workers}, max_pending={max_pending}, "
        f"attempt_limit={total_attempts}."
    )
    with concurrent.futures.ThreadPoolExecutor(max_workers=io_workers) as executor:
        results = iter_bounded_results(
            executor,
            _worker,
            _candidate_coords(),
            max_pending=max_pending,
        )
        pbar = tqdm(total=sample_num, desc=f"[{stage_name}] Evaluating", unit="patch")
        try:
            for res in results:
                attempted_count += 1
                if res.status is _WorkerStatus.LOW_TEXTURE:
                    low_texture_count += 1
                    continue
                if res.status is _WorkerStatus.NODATA:
                    nodata_count += 1
                    continue
                if res.status is _WorkerStatus.WORKER_ERROR:
                    worker_error_count += 1
                    if res.error_category == "io":
                        io_error_count += 1
                    if len(first_worker_errors) < 5:
                        first_worker_errors.append(res)
                    continue

                res = res.metrics
                structural_results.append(res)
                if res.get("torn"): torn_count += 1
                if res.get("failed_corr"): failed_corr_count += 1
                if res.get("shift_err") is not None: valid_shift_results.append(res)

                pbar.update(1)
                if len(structural_results) >= sample_num:
                    break
        finally:
            results.close()
            pbar.close()

    print(
        f"[{stage_name}] Evaluation work finished in "
        f"{time.perf_counter() - evaluation_started:.2f}s: "
        f"attempted={attempted_count}, accepted={len(structural_results)}, "
        f"nodata={nodata_count}, low_texture={low_texture_count}, "
        f"worker_errors={worker_error_count}, io_errors={io_error_count}, "
        f"mask_status={mask_status}, mask_fallbacks={mask_fallback_count}."
    )
    if first_worker_errors:
        print(
            f"[{stage_name}] Warning: evaluation encountered {worker_error_count} "
            f"implementation/I/O error(s), including {io_error_count} reader error(s); "
            f"showing first {len(first_worker_errors)}:"
        )
        for error in first_worker_errors:
            location = f", source={error.source}, window={error.window}" if error.source else ""
            print(
                f"[{stage_name}]   coords={error.coords}, stage={error.error_stage}, "
                f"category={error.error_category}{location}: "
                f"{error.error_type}: {error.message}"
            )

    count_geo = len(valid_shift_results)
    count_struct = len(structural_results)
    if count_struct == 0:
        print(f"[{stage_name}] Status: Unreliable / No valid structural samples ❌")
        return None

    shift_errors = np.array([r["shift_err"] for r in valid_shift_results])
    avg_error = np.mean(shift_errors) if count_geo > 0 else float('inf')
    median_error = np.median(shift_errors) if count_geo > 0 else float('inf')
    p90_error = np.percentile(shift_errors, 90) if count_geo > 0 else float('inf')
    rmse_error = np.sqrt(np.mean(shift_errors ** 2)) if count_geo > 0 else float('inf')
    if count_geo > 0:
        sorted_errors = np.sort(shift_errors)
        keep_count = max(1, int(len(sorted_errors) * 0.9))
        trimmed_mean = np.mean(sorted_errors[:keep_count])
    else:
        trimmed_mean = float('inf')
    pass_rate_s = (np.sum(shift_errors < strict_thresh) / count_geo * 100) if count_geo > 0 else 0.0
    pass_rate_l = (np.sum(shift_errors < loose_thresh) / count_geo * 100) if count_geo > 0 else 0.0

    tdis = np.array([r["tdi"] for r in structural_results])
    eprs = np.array([r["epr"] for r in structural_results if r.get("epr") is not None])
    ldis = np.array([r["ldi"] for r in structural_results if r.get("ldi") is not None])
    mean_tdi = np.mean(tdis) if len(tdis) > 0 else 0.0
    mean_ldi = np.mean(ldis) if len(ldis) > 0 else 0.0
    mean_epr = np.mean(eprs) if len(eprs) > 0 else 1.0

    csr = (count_geo / count_struct) * 100
    tear_rate = (torn_count / count_struct) * 100

    print(f"\n[{stage_name}] >>> Comprehensive Result Summary <<<")
    print(f"--- Geometric Accuracy (Ref vs Result, PCR > {pcr_thresh:.2f}) ---")
    print(f"   Valid Geo-Matches: {count_geo} / Attempted: {count_struct}")
    print(f"   Low Texture Skip : {low_texture_count}")
    print(f"   Mean Error    : {avg_error:.4f} px")
    print(f"   Median Error  : {median_error:.4f} px")
    print(f"   P90 Error     : {p90_error:.4f} px")
    print(f"   RMSE          : {rmse_error:.4f} px")
    print(f"   Trimmed Mean  : {trimmed_mean:.4f} px")
    print(f"   Pass Rate     : {pass_rate_s:.1f}% (< {strict_thresh} px)")
    print(f"   Pass Rate     : {pass_rate_l:.1f}% (< {loose_thresh} px)")
    print(f"--- Structural Integrity ---")
    print(f"   CSR (Success) : {csr:.1f}%   <-- (Ratio of reliable matching areas)")
    print(f"   Tear Rate     : {tear_rate:.1f}%   <-- (Ratio destroyed by tearing)")
    print(f"   TDI Score     : {mean_tdi:.2f}%   <-- (Tearing Anisotropy, Lower is better)")

    if src_mov_unwarped is not None and len(ldis) > 0:
        print(f"   Mean LDI      : {mean_ldi:.2f}%   <-- (Local Distortion Index, Lower is better)")
        print(f"   Mean EPR      : {mean_epr:.4f}  <-- (Entropy Preservation Ratio, Higher is better)")

    minimum_geo_count = max(32, int(math.ceil(count_struct * 0.1)))
    if count_geo < minimum_geo_count:
        print(
            f"[{stage_name}] Status: Unreliable / Insufficient valid geometric "
            f"samples ❌ ({count_geo} < {minimum_geo_count})"
        )
    elif mean_tdi > 10.0 or tear_rate > 10.0 or mean_ldi > 25.0 or mean_epr < 0.6:
        print(f"[{stage_name}] Status: Severely Torn / Distorted ❌ (Overfitted Baseline Detected)")
    elif avg_error < strict_thresh:
        print(f"[{stage_name}] Status: Excellent & Topologically Safe ✅")
    else:
        print(f"[{stage_name}] Status: Acceptable ⚠️")

    metric_map = {
        "mean": avg_error,
        "median": median_error,
        "p90": p90_error,
        "rmse": rmse_error,
        "trimmed_mean": trimmed_mean,
    }
    return metric_map.get(return_metric, avg_error)


# ==========================================
# 4. 测试入口
# ==========================================
if __name__ == "__main__":
    IO_WORKERS = 224
    EVAL_SAMPLE_NUM = 1024
    EVAL_WINDOW_SIZE = 512 #meter
    EVAL_SUCCESS_THRESH_STRICT = 5.0
    EVAL_SUCCESS_THRESH_LOOSE = 10.0

    REF_PATH = r"reference.tif"
    IMG_B_PATH = r"source.tif"
    MOV_PATH = r"output_warped.tif"

    if os.path.exists(REF_PATH) and os.path.exists(MOV_PATH):
        # 测试 Disk 模式
        evaluate_registration_quality("FINAL-TEST-DISK", REF_PATH, MOV_PATH,src_mov_unwarped=IMG_B_PATH, sample_num=EVAL_SAMPLE_NUM, physical_window_m=EVAL_WINDOW_SIZE,
                                      io_workers=IO_WORKERS)

    else:
        print("Files not found.")
