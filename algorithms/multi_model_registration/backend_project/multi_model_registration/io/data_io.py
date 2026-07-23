import concurrent.futures
import math
import os

import numpy as np
from osgeo import gdal

from multi_model_registration.common.image_types import ImgType
from multi_model_registration.io.ram_loader import (
    _read_full_resolution_to_ram,
)
from multi_model_registration.io.standardize import _is_high_bit_gdal_dtype, _normalize_img_type, _resolve_img_type
from multi_model_registration.io.stats import get_robust_stats
from multi_model_registration.io.vrt import create_normalized_vrt


def read_geotiff_standardized(path, img_type, num_threads=8, runtime_config=None):
    """
    1. 使用 np.empty 极速分配内存。
    2. 自动检测位深，8-bit 走极速通道。
    3. High-Bit 走原位运算通道，防止内存峰值翻倍。
    4. 新增 STRIPE_DIRECT RAM loader：GDAL 直接写入预分配数组，减少 Python 调度和二次 copy。
    """
    if not os.path.exists(path):
        print(f"[Error] File not found: {path}")
        return None
    img_type = _resolve_img_type(path, img_type)

    try:
        # 1. 预读取元数据
        ds_info = gdal.Open(path)
        w, h = ds_info.RasterXSize, ds_info.RasterYSize
        band = ds_info.GetRasterBand(1)
        gdal_dtype = band.DataType

        # 判断是否为高位深
        is_high_bit_source = (gdal_dtype != gdal.GDT_Byte)
        ds_info = None

        pixel_bytes = 4 if is_high_bit_source else 1
        mem_gb = (w * h * pixel_bytes) / (1024 ** 3)
        dtype_str = "Float32" if is_high_bit_source else "Uint8"

        print(f"[IO] Allocating {mem_gb:.2f} GB RAM ({dtype_str}) for image: {os.path.basename(path)} | Size: {w}x{h}")

        # 2. 内存分配
        if is_high_bit_source:
            raw_image = np.empty((h, w), dtype=np.float32)
            out_gdal_type = gdal.GDT_Float32
        else:
            raw_image = np.empty((h, w), dtype=np.uint8)
            out_gdal_type = gdal.GDT_Byte

        # 3. 全量读取：默认使用 STRIPE_DIRECT，真实 I/O 错误直接失败。
        _read_full_resolution_to_ram(
            path=path,
            raw_image=raw_image,
            out_gdal_type=out_gdal_type,
            num_threads=max(1, int(num_threads)),
            desc=img_type,
            runtime_config=runtime_config,
        )

        # 4. 后处理分支
        if not is_high_bit_source:
            # === 分支 A: 8-bit (极速返回) ===
            print(f"[Standardizer] Low-Bit Source. Keeping original values.")
            return raw_image

        else:
            # === 分支 B: High-Bit (原位运算优化内存) ===
            print(f"[Standardizer] High-Bit Source detected. Calculating robust stats...")
            p_min, p_max = get_robust_stats(raw_image, img_type)
            print(f"[Standardizer] RAM Stretch: [{p_min:.1f}, {p_max:.1f}] -> [0, 255]")

            # 使用原位运算 (In-Place) 避免产生临时大数组
            # 1. 减法: raw_image -= p_min
            np.subtract(raw_image, p_min, out=raw_image)

            # 2. 乘法: raw_image *= scale
            scale = 255.0 / (p_max - p_min + 1e-6)
            np.multiply(raw_image, scale, out=raw_image)

            # 3. 截断: raw_image = clip(raw_image, 0, 255)
            np.clip(raw_image, 0, 255, out=raw_image)

            # 4. 转换: 这一步无法原位，必须申请新内存，但这是最后一步
            img_8bit = raw_image.astype(np.uint8)

            del raw_image
            return img_8bit

    except Exception as e:
        print(f"[Error] RAM Load Failed: {e}")
        return None


def read_geotiff_dataset_mask(path):
    """一次性把非平凡 Dataset mask 读入 RAM；全有效影像返回 ``None``。

    mask 保持 GDAL 的 Byte 表示（0=无效，非零=有效），不转换为 bool，
    避免产生第二份全尺寸临时数组。读取失败必须终止 RAM 路径，不能在丢失
    有效性信息后继续匹配。
    """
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
        mask = mask_band.ReadAsArray()
        if mask is None:
            raise RuntimeError(f"Failed to read raster mask into RAM: {path}")

        mask = np.asarray(mask)
        expected_shape = (int(ds.RasterYSize), int(ds.RasterXSize))
        if mask.shape != expected_shape:
            raise RuntimeError(
                "RAM dataset mask has an unexpected shape: "
                f"{mask.shape} != {expected_shape}"
            )
        if mask.dtype != np.uint8:
            raise RuntimeError(
                f"GDAL dataset mask must be Byte, got dtype={mask.dtype}"
            )
        if not mask.flags.c_contiguous:
            mask = np.ascontiguousarray(mask)

        print(
            f"[IO] Loaded dataset mask to RAM "
            f"({mask.nbytes / 1024 ** 3:.2f} GB): {os.path.basename(path)}"
        )
        return mask
    finally:
        ds = None


def get_vis_thumb_from_array(img, img_type=ImgType.RGB, max_dim=2000):
    # Build visualization thumbnail from an already-loaded RAM image.
    # Sparse nearest sampling avoids scanning the whole 10+ GB array again.
    try:
        if img is None:
            return np.zeros((512, 512), dtype=np.uint8)

        arr = img
        if not isinstance(arr, np.ndarray):
            return np.zeros((512, 512), dtype=np.uint8)

        # Accept HxW, HxWxC, or CxHxW.
        if arr.ndim == 3 and arr.shape[0] <= 4 and arr.shape[1] > 16 and arr.shape[2] > 16:
            arr = np.transpose(arr, (1, 2, 0))

        h, w = arr.shape[:2]
        if h <= 0 or w <= 0:
            return np.zeros((512, 512), dtype=np.uint8)

        max_dim_cfg = max(256, int(max_dim))
        scale = min(1.0, float(max_dim_cfg) / float(max(h, w)))
        target_w = max(1, int(round(w * scale)))
        target_h = max(1, int(round(h * scale)))

        print(
            f"[Vis] RAM sparse thumbnail "
            f"({w}x{h} -> {target_w}x{target_h}); no full-image re-read"
        )

        if target_w == w and target_h == h:
            thumb = arr
        else:
            ys = np.linspace(0, h - 1, target_h).astype(np.int64)
            xs = np.linspace(0, w - 1, target_w).astype(np.int64)
            if arr.ndim == 2:
                thumb = arr[ys[:, None], xs[None, :]]
            else:
                thumb = arr[ys[:, None], xs[None, :], :]

        thumb = np.nan_to_num(thumb)

        if thumb.ndim == 3:
            if thumb.dtype == np.uint8:
                return np.ascontiguousarray(thumb)
            out = np.empty(thumb.shape, dtype=np.uint8)
            for c in range(thumb.shape[2]):
                ch = thumb[:, :, c].astype(np.float32, copy=False)
                mn, mx = np.percentile(ch, [1, 99]) if ch.size > 100 else (np.min(ch), np.max(ch))
                if mx > mn:
                    out[:, :, c] = np.clip((ch - mn) * (255.0 / (mx - mn)), 0, 255).astype(np.uint8)
                else:
                    out[:, :, c] = 0
            return np.ascontiguousarray(out)

        if thumb.dtype == np.uint8:
            return np.ascontiguousarray(thumb)

        if img_type == ImgType.SAR:
            valid_mask = thumb > 0
            if valid_mask.sum() > 0:
                p_max = np.percentile(thumb[valid_mask], 99)
                if p_max <= 0:
                    p_max = 255.0
                return np.ascontiguousarray(np.clip((thumb / p_max) * 255.0, 0, 255).astype(np.uint8))
            return np.ascontiguousarray(thumb.astype(np.uint8))

        mn, mx = np.percentile(thumb, [1, 99]) if thumb.size > 100 else (np.min(thumb), np.max(thumb))
        if mx > mn:
            thumb = np.clip((thumb - mn) * (255.0 / (mx - mn)), 0, 255).astype(np.uint8)
        else:
            thumb = thumb.astype(np.uint8)
        return np.ascontiguousarray(thumb)

    except Exception as e:
        print(f"[Vis Error] RAM thumbnail failed: {e}")
        return np.zeros((512, 512), dtype=np.uint8)

# ==========================================
# 可视化专用缩略图读取
# ==========================================
def get_vis_thumb(path, img_type=ImgType.RGB, max_dim=2000, io_workers=8):
    """
    并行分块降采样缩略图读取函数。
    利用多线程并行读取+降采样，解决大图单线程解压卡顿问题。
    """
    if not os.path.exists(path):
        return np.zeros((512, 512), dtype=np.uint8)
    img_type = _resolve_img_type(path, img_type)

    try:
        # 1. 获取基础信息
        ds_info = gdal.Open(path)
        w, h = ds_info.RasterXSize, ds_info.RasterYSize

        # 检查是否有金字塔 (Overviews)
        # 如果有金字塔，GDAL 原生读取极快，不需要并行hack
        if ds_info.GetRasterBand(1).GetOverviewCount() > 0:
            print(f"[Vis] Overviews detected. Using native fast read.")
            scale = max_dim / max(w, h)
            tw, th = max(1, int(w * scale)), max(1, int(h * scale))
            arr = ds_info.GetRasterBand(1).ReadAsArray(
                buf_xsize=tw, buf_ysize=th, resample_alg=gdal.GRA_NearestNeighbour
            )
            ds_info = None
        else:
            # 2. 无金字塔，启动并行降采样
            ds_info = None  # 释放句柄

            # 计算缩放比例
            scale = max_dim / max(w, h)
            target_w, target_h = max(1, int(w * scale)), max(1, int(h * scale))

            # 预分配结果内存
            full_thumb = np.zeros((target_h, target_w), dtype=np.float32)

            # 定义并行块的大小 (原图尺寸)
            # 建议切分为 16x16 或更多，取决于你的核数
            global_workers = max(1, int(io_workers))

            # 1. 限制线程数为全局的 1/4，且建议上限不超过 16
            # 过多的线程对于单文件读取不仅无益，反而会导致 IO 拥堵
            max_th = max(1, min(16, global_workers // 4))

            # 可选：进一步限制上限，通常 8-16线程读一个文件已是物理极限
            # max_th = min(max_th, 16)

            # 2. 根据新的线程数计算分块数量
            # 这里的逻辑是：分块数稍微多于线程数即可，不用太多
            num_chunks_axis = int(math.sqrt(max_th * 4))
            if num_chunks_axis < 2:
                num_chunks_axis = 2

            step_w = math.ceil(w / num_chunks_axis)
            step_h = math.ceil(h / num_chunks_axis)

            # 生成任务列表
            tasks = []
            for y in range(0, h, step_h):
                for x in range(0, w, step_w):
                    # 计算当前块在原图的宽高
                    curr_w = min(step_w, w - x)
                    curr_h = min(step_h, h - y)

                    # 计算当前块在 缩略图 中的位置和宽高 (映射坐标)
                    # 关键：使用同样的 scale 映射
                    out_x = int(x * scale)
                    out_y = int(y * scale)
                    out_w = int(curr_w * scale)
                    out_h = int(curr_h * scale)

                    # 只有当输出尺寸 > 0 时才处理
                    if out_w > 0 and out_h > 0:
                        tasks.append((x, y, curr_w, curr_h, out_x, out_y, out_w, out_h))

            # 定义并行 Worker
            def _worker_downsample(args):
                ix, iy, iw, ih, ox, oy, ow, oh = args
                try:
                    ds = gdal.Open(path)
                    # 核心：ReadAsArray 时直接传入 buf_size 实现降采样
                    # GDAL 会只解压这一块的数据，多线程同时解压不同块，速度倍增
                    chunk = ds.GetRasterBand(1).ReadAsArray(
                        ix, iy, iw, ih,
                        buf_xsize=ow, buf_ysize=oh,
                        resample_alg=gdal.GRA_NearestNeighbour
                    )
                    ds = None
                    return ox, oy, ow, oh, chunk
                except:
                    return None

            # 执行并行读取；沿用上面由任务配置计算出的线程数。
            print(
                f"[Vis] Parallel resampling {os.path.basename(path)} ({w}x{h} -> {target_w}x{target_h}) with {max_th} threads...")

            with concurrent.futures.ThreadPoolExecutor(max_workers=max_th) as executor:
                futures = [executor.submit(_worker_downsample, t) for t in tasks]
                for future in concurrent.futures.as_completed(futures):
                    res = future.result()
                    if res:
                        ox, oy, ow, oh, chunk = res
                        # 安全边界检查，防止计算舍入导致的越界
                        valid_h = min(oh, target_h - oy)
                        valid_w = min(ow, target_w - ox)
                        if valid_h > 0 and valid_w > 0:
                            full_thumb[oy:oy + valid_h, ox:ox + valid_w] = chunk[:valid_h, :valid_w]

            arr = full_thumb

        # 多波段转单波段 (均值) - 这一步在上面只读了 Band1，如果原逻辑需要多波段需调整，
        # 但通常可视化只看结构，Band1足够。为了兼容旧代码逻辑：
        if arr.ndim == 3:
            arr = np.mean(arr, axis=0)

        arr = np.nan_to_num(arr)

        # 1. 去除白边 (针对 RGB Nodata=255)
        if arr.size > 100 and img_type == ImgType.RGB:
            mask_white = arr > 253
            if np.mean(mask_white) > 0.1:
                arr[mask_white] = 0

        # 2. 拉伸逻辑
        if img_type == ImgType.SAR:
            valid_mask = arr > 0
            if valid_mask.sum() > 0:
                p_max = np.percentile(arr[valid_mask], 99)
                if p_max <= 0:
                    p_max = 255.0
                arr = np.clip((arr / p_max) * 255.0, 0, 255).astype(np.uint8)
            else:
                arr = arr.astype(np.uint8)
        else:
            mn, mx = np.min(arr), np.max(arr)
            if mx - mn > 0:
                arr = ((arr - mn) / (mx - mn) * 255.0).astype(np.uint8)
            else:
                arr = arr.astype(np.uint8)

        return arr

    except Exception as e:
        print(f"[Vis Error] {e}")
        return np.zeros((512, 512), dtype=np.uint8)
