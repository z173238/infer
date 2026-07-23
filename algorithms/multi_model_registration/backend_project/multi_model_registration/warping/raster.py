"""向后兼容的栅格变形 API 门面。"""

# GDAL 环境必须在任何 osgeo 导入之前完成初始化。
from .raster_core import gdal_runtime as _gdal_runtime
from .raster_core.contracts import (
    RasterOutputSpec,
    WarpBlockReadError,
    WarpModelError,
)
from .raster_core.geometry import (
    GdalProgress,
    pixel2world,
    smart_spatial_sampling,
)
from .raster_core.gdal_warp import warp_with_geocoords
from .raster_core.pipeline import main_warp_process
from .raster_core.tri_warp import warp_with_triangulation

__all__ = [
    "main_warp_process",
    "warp_with_geocoords",
    "warp_with_triangulation",
    "smart_spatial_sampling",
    "pixel2world",
    "GdalProgress",
    "RasterOutputSpec",
    "WarpModelError",
    "WarpBlockReadError",
]
