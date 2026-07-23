import os

import numpy as np
from osgeo import gdal

from multi_model_registration.common.image_types import ImgType
from multi_model_registration.io.standardize import _resolve_img_type


def get_robust_stats(path_or_arr, img_type):
    """
    计算鲁棒的 (1%, 99%) 分位点。
    1. 强制只读取 Band 1 (与 create_normalized_vrt 的 bandList=[1] 保持一致)。
    2. 使用全局降采样 (Thumbnail) 替代中心裁剪，统计更准确。
    3. 增加对 Nodata=255 (白底) 的过滤。
    """
    sample_arr = None

    # 1. 获取采样数据 (全局降采样)
    if isinstance(path_or_arr, str):
        if not os.path.exists(path_or_arr):
            return 0, 255
        img_type = _resolve_img_type(path_or_arr, img_type)
        try:
            ds = gdal.Open(path_or_arr)
            w, h = ds.RasterXSize, ds.RasterYSize

            # 计算缩放比例，将长边限制在 2048 像素以内
            # 比读中心切片更准，因为它覆盖了全图
            max_dim = 2048
            scale = max_dim / max(w, h)
            tw, th = int(w * scale), int(h * scale)
            tw, th = max(1, tw), max(1, th)

            # 只读 Band 1确保与 VRT 逻辑一致
            # GDAL 的 ReadAsArray 支持自动重采样 (Nearest/Average)
            sample_arr = ds.GetRasterBand(1).ReadAsArray(
                buf_xsize=tw, buf_ysize=th,
                resample_alg=gdal.GRA_NearestNeighbour
            )
            ds = None
        except Exception as e:
            print(f"[Stats Error] {e}")
            return 0, 255
    else:
        # RAM 模式
        img_type = _resolve_img_type(path_or_arr, img_type)
        arr = path_or_arr
        # 降采样以加速计算
        if arr.shape[0] > 2048 or arr.shape[1] > 2048:
            sample_arr = arr[::4, ::4].copy()
        else:
            sample_arr = arr.copy()

        # 如果是多波段 (C, H, W)，只取第一个波段
        if sample_arr.ndim == 3:
            sample_arr = sample_arr[0]  # 取 Band 1

    if sample_arr is None:
        return 0, 255

    # 2. 数据清理
    sample_arr = np.nan_to_num(sample_arr)

    # 3. 智能掩膜 (排除 0 和 255)
    # 建立 Valid Mask
    # 排除绝对黑边
    valid_mask = (sample_arr > 1e-5)

    # 排除绝对白边 (针对 RGB)
    # 如果是非 SAR 数据 (即 RGB)，且图像中存在大量 255，我们认为那是 Nodata
    if img_type != ImgType.SAR:
        # 如果 255 的数量超过了有效像素的 5%，则认为 255 是背景，将其排除
        pixel_count = sample_arr.size
        white_count = np.sum(sample_arr > 254)
        if white_count > (pixel_count * 0.05):
            valid_mask = valid_mask & (sample_arr < 254)

    if valid_mask.sum() == 0:
        return 0, 255

    valid_pix = sample_arr[valid_mask]

    # 4. 计算分位数
    try:
        # SAR 数据通常动态范围极大，使用 2% - 98% 去除噪点
        # RGB 数据相对平滑，使用 1% - 99% 保留细节
        lower = 2.0
        upper = 98.0

        p_min = float(np.percentile(valid_pix, lower))
        p_max = float(np.percentile(valid_pix, upper))
    except:
        return 0, 255

    # 防止除零
    if p_max <= p_min:
        p_max = p_min + 255.0

    return p_min, p_max
