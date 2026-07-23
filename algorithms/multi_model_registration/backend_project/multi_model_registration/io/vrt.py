import os
import random

from osgeo import gdal

from multi_model_registration.io.standardize import _resolve_img_type
from multi_model_registration.io.stats import get_robust_stats


def create_normalized_vrt(src_path, img_type):
    """
    [DISK模式核心] 创建一个虚拟的、标准化的单波段灰度 VRT。
    如果检测到数值范围本身就在 uint8 内，则不进行拉伸。
    """
    if not os.path.exists(src_path):
        raise FileNotFoundError(src_path)
    vrt_path = f"/vsimem/norm_{random.randint(0, 999999)}.vrt"
    img_type = _resolve_img_type(src_path, img_type)

    # 计算拉伸参数
    p_min, p_max = get_robust_stats(src_path, img_type)

    # 判断是否需要拉伸
    # 如果统计出的最大值 <= 255，说明不需要把 [p_min, p_max] 强行拉大
    scale_params = []

    if p_max > 255.0:
        print(f"[Standardizer] VRT ({img_type}): High-Bit stretch [{p_min:.1f}, {p_max:.1f}] -> [0, 255]")
        scale_params = [[p_min, p_max, 0, 255]]
    else:
        print(f"[Standardizer] VRT ({img_type}): Low-Bit detected (Max={p_max:.1f}). Keeping original values.")
        # 映射 [0, 255] -> [0, 255] (即不做改变)
        scale_params = [[0, 255, 0, 255]]

    band_list = [1]

    gdal.Translate(
        vrt_path,
        src_path,
        format="VRT",
        outputType=gdal.GDT_Byte,
        bandList=band_list,
        scaleParams=scale_params,  # 使用判断后的参数
        noData=0
    )
    return vrt_path
