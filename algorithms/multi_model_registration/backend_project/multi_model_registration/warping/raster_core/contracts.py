"""Warp 异常、数据类与输出契约。"""

from dataclasses import dataclass

class WarpModelError(RuntimeError):
    """控制点无法形成经过验证的全局变形模型。"""

class WarpBlockReadError(RuntimeError):
    """TRI block 的源影像读取失败超过任务允许上限。"""

@dataclass(frozen=True)
class _TriBlockResult:
    status: str
    block_id: int
    x: int
    y: int
    width: int
    height: int
    data: object = None
    mask: object = None
    exception_type: str = ""
    message: str = ""

@dataclass(frozen=True)
class _WarpGridSpec:
    mode: str
    output_x_res: float
    output_y_res: float
    ref_pixel_scale_x: float
    ref_pixel_scale_y: float

@dataclass(frozen=True)
class RasterOutputSpec:
    """变形方法承诺的最终栅格结构，用于发布前严格复核。"""

    width: int
    height: int
    bands: int
    dtype: int
    projection: str
    geotransform: tuple
    nodata: tuple
    mask_flags: tuple = ()
    expected_valid_fraction_min: float = None
    bounds_contract: object = None
    color_interpretations: tuple = ()
    warp_model_fingerprint: str = ""

@dataclass(frozen=True)
class _SourceValidityPlan:
    shared_mask_band_index: int = None
    per_band_mask_indices: tuple = ()
    alpha_band_index: int = None
