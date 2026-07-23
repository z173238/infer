import numpy as np
from osgeo import gdal

from multi_model_registration.common.image_types import ImageTypeDetectionError, ImgType


def _normalize_img_type(img_type):
    if img_type is None:
        return ImgType.AUTO
    if isinstance(img_type, str):
        return img_type.upper()
    return img_type


def _is_high_bit_gdal_dtype(gdal_dtype):
    return gdal_dtype not in (gdal.GDT_Byte,)


def _resolve_img_type(path_or_arr, img_type):
    """
    将 ImgType.AUTO 解析为实际处理策略。

    这里的策略名保持兼容旧代码：
    - SAR 表示高位深/高动态范围拉伸策略，不再等同于传感器类型。
    - RGB 表示低位深多波段影像策略。
    - GRAY 表示低位深单波段影像策略。
    """
    img_type = _normalize_img_type(img_type)
    if img_type != ImgType.AUTO:
        return img_type

    try:
        if isinstance(path_or_arr, str):
            ds = gdal.Open(path_or_arr)
            if ds is None:
                raise ImageTypeDetectionError(
                    f"AUTO cannot open image {path_or_arr!r}: "
                    f"{gdal.GetLastErrorMsg() or 'GDAL returned no dataset'}. "
                    "Fix the file/driver or explicitly set TYPE_A/TYPE_B."
                )
            band_count = int(ds.RasterCount)
            if band_count <= 0:
                ds = None
                raise ImageTypeDetectionError(
                    f"AUTO image {path_or_arr!r} has RasterCount={band_count}; "
                    "fix the dataset or explicitly set TYPE_A/TYPE_B"
                )
            band = ds.GetRasterBand(1)
            if band is None:
                ds = None
                raise ImageTypeDetectionError(
                    f"AUTO image {path_or_arr!r} has no readable first band; "
                    "fix the dataset or explicitly set TYPE_A/TYPE_B"
                )
            dtype = int(band.DataType)
            ds = None
            if dtype == int(gdal.GDT_Unknown):
                raise ImageTypeDetectionError(
                    f"AUTO image {path_or_arr!r} has unknown GDAL data type; "
                    "fix the dataset or explicitly set TYPE_A/TYPE_B"
                )

            if _is_high_bit_gdal_dtype(dtype):
                resolved = ImgType.SAR
            elif band_count >= 3:
                resolved = ImgType.RGB
            else:
                resolved = ImgType.GRAY

        else:
            if not isinstance(path_or_arr, np.ndarray) or path_or_arr.ndim not in {2, 3}:
                raise ImageTypeDetectionError(
                    "AUTO array input must be a 2D/3D numpy.ndarray; "
                    f"got {type(path_or_arr).__name__}"
                )
            arr = path_or_arr
            if arr.dtype != np.uint8:
                resolved = ImgType.SAR
            elif arr.ndim == 3 and min(arr.shape) <= 4:
                resolved = ImgType.RGB
            else:
                resolved = ImgType.GRAY

        print(f"[Standardizer] AUTO resolved -> {resolved}")
        return resolved

    except ImageTypeDetectionError:
        raise
    except Exception as e:
        source = path_or_arr if isinstance(path_or_arr, str) else type(path_or_arr).__name__
        raise ImageTypeDetectionError(
            f"AUTO type detection failed for {source!r}: {e}. "
            "Fix the input metadata or explicitly set TYPE_A/TYPE_B."
        ) from e
