"""任务级不可变配置。

流水线可能在同一 Python 进程内连续执行多个任务。配置必须随调用显式传递，不能
通过 ``from config import *`` 或修改模块全局变量传播，否则后一次任务会继承前一次
任务的阈值、线程数或设备选择。
"""

from __future__ import annotations

import copy
import math
import re
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any


def _validate_choice(values, name, allowed):
    if name not in values:
        return
    value = values[name]
    if not isinstance(value, str) or value not in allowed:
        choices = ", ".join(sorted(allowed))
        raise ValueError(f"{name} must be one of: {choices}; got {value!r}")


def _validate_public(values):
    """在模型、大图内存和线程池初始化前拒绝非规范配置。"""

    _validate_choice(values, "MATCHER_BACKEND", {"AUTO", "SINGLE", "ASYNC_THREAD", "DATAPARALLEL"})
    _validate_choice(values, "MATCHER_CRS_POLICY", {"transform", "assume_same", "pixel"})
    _validate_choice(values, "IO_RAM_LOAD_BACKEND", {"auto", "stripe_direct", "block_legacy"})
    _validate_choice(values, "FAST_TILE_BATCH_MODE", {"auto", "native", "python"})
    _validate_choice(values, "SPATIAL_NMS_BACKEND", {"auto", "native", "python"})
    _validate_choice(values, "VECTOR_TRANSFORM_MODE", {"AUTO", "TRI", "TPS", "AFFINE", "TRANSLATE"})
    _validate_choice(values, "ROMA_GP_SOLVE_BACKEND", {"AUTO", "CPU", "GPU"})
    _validate_choice(
        values,
        "WARP_OUTPUT_GRID_MODE",
        {"auto", "source_gsd_in_reference_crs", "reference_grid"},
    )
    _validate_choice(values, "TRI_NATIVE_BACKEND", {"auto", "native", "scipy"})
    _validate_choice(
        values,
        "WARP_RASTER_SEMANTICS",
        {"auto", "continuous", "categorical", "complex", "identifier"},
    )
    _validate_choice(
        values,
        "WARP_RESAMPLING",
        {"auto", "nearest", "bilinear", "cubic"},
    )
    _validate_choice(
        values,
        "GLOBAL_RANSAC_MODE",
        {"dynamic_topk", "usac_prosac_single", "usac_magsac_single"},
    )
    if "DEVICE" in values:
        device = values["DEVICE"]
        if not isinstance(device, str) or not re.fullmatch(
            r"(?:auto|cpu|cuda|rocm|cuda:[0-9]+)", device
        ):
            raise ValueError(
                "DEVICE must be auto/cpu/cuda/rocm/cuda:N; "
                f"got {device!r}"
            )
    if "WARP_BOUNDS_RANSAC_THRESHOLD_PX" in values:
        threshold = values["WARP_BOUNDS_RANSAC_THRESHOLD_PX"]
        if (
            isinstance(threshold, bool)
            or not isinstance(threshold, (int, float))
            or not math.isfinite(float(threshold))
            or float(threshold) <= 0.0
        ):
            raise ValueError(
                "WARP_BOUNDS_RANSAC_THRESHOLD_PX must be a positive finite number"
            )
    for name in (
        "WARP_SOURCE_CONFLICT_TOLERANCE_PX",
        "POLY3_BOUNDS_MARGIN_PX",
        "TRI_BOUNDS_MARGIN_PX",
    ):
        if name in values:
            value = values[name]
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(float(value))
                or float(value) < 0.0
            ):
                raise ValueError(f"{name} must be a finite non-negative number")
    if "POLY3_BOUNDS_CONVERGENCE_PX" in values:
        value = values["POLY3_BOUNDS_CONVERGENCE_PX"]
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(float(value))
            or float(value) <= 0.0
        ):
            raise ValueError("POLY3_BOUNDS_CONVERGENCE_PX must be finite and positive")
    if "POLY3_MAX_DESIGN_CONDITION" in values:
        value = values["POLY3_MAX_DESIGN_CONDITION"]
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(float(value))
            or float(value) <= 1.0
        ):
            raise ValueError("POLY3_MAX_DESIGN_CONDITION must be finite and greater than 1")
    if "TRI_LOCAL_AFFINE_MAX_CONDITION" in values:
        value = values["TRI_LOCAL_AFFINE_MAX_CONDITION"]
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(float(value))
            or float(value) <= 1.0
        ):
            raise ValueError(
                "TRI_LOCAL_AFFINE_MAX_CONDITION must be finite and greater than 1"
            )
    for name in (
        "TRI_LOCAL_MIN_ABS_AREA",
        "TRI_LOCAL_AREA_RATIO_MIN",
        "TRI_LOCAL_AREA_RATIO_MAX",
    ):
        if name in values:
            value = values[name]
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(float(value))
                or float(value) <= 0.0
            ):
                raise ValueError(f"{name} must be a positive finite number")
    if (
        "TRI_LOCAL_AREA_RATIO_MIN" in values
        and "TRI_LOCAL_AREA_RATIO_MAX" in values
        and float(values["TRI_LOCAL_AREA_RATIO_MIN"])
        >= float(values["TRI_LOCAL_AREA_RATIO_MAX"])
    ):
        raise ValueError(
            "TRI_LOCAL_AREA_RATIO_MIN must be less than TRI_LOCAL_AREA_RATIO_MAX"
        )
    if "WARP_BLOCK_SIZE" in values:
        value = values["WARP_BLOCK_SIZE"]
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise ValueError("WARP_BLOCK_SIZE must be a positive integer")
    for name in (
        "TRI_NATIVE_BIN_SIZE",
        "WARP_WORKERS",
        "WARP_INFLIGHT_FACTOR",
        "WARP_GPU_SLOTS_PER_DEVICE",
        "WARP_CUDA_STREAMS_PER_DEVICE",
        "WARP_GTIFF_THREADS",
        "WARP_GDAL_CACHE_MB",
    ):
        if name in values:
            value = values[name]
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
    if (
        "WARP_GPU_SLOTS_PER_DEVICE" in values
        and values["WARP_GPU_SLOTS_PER_DEVICE"] > 4
    ):
        raise ValueError("WARP_GPU_SLOTS_PER_DEVICE must be <= 4")
    if (
        "WARP_CUDA_STREAMS_PER_DEVICE" in values
        and values["WARP_CUDA_STREAMS_PER_DEVICE"] > 2
    ):
        raise ValueError("WARP_CUDA_STREAMS_PER_DEVICE must be <= 2")
    if "WARP_MAX_INFLIGHT" in values:
        value = values["WARP_MAX_INFLIGHT"]
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ValueError("WARP_MAX_INFLIGHT must be a non-negative integer")
    for name in (
        "WARP_PIN_MEMORY",
        "WARP_REUSE_DEVICE_BUFFERS",
        "WARP_PHYSICAL_SAMPLING_STRICT",
        "WARP_EXTENDED_BUNDLE",
        "WARP_STRICT_SOURCE_NODATA",
    ):
        if name in values and not isinstance(values[name], bool):
            raise ValueError(f"{name} must be boolean")
    if "POLY3_BOUNDS_MAX_LEVEL" in values:
        value = values["POLY3_BOUNDS_MAX_LEVEL"]
        if isinstance(value, bool) or not isinstance(value, int) or not 5 <= value <= 10:
            raise ValueError("POLY3_BOUNDS_MAX_LEVEL must be an integer within [5, 10]")


def _freeze_value(value):
    """递归复制并冻结容器，切断任务快照与原配置之间的可变引用。"""

    if isinstance(value, Mapping):
        return MappingProxyType({
            copy.deepcopy(key): _freeze_value(item)
            for key, item in value.items()
        })
    if isinstance(value, (list, tuple)):
        return tuple(_freeze_value(item) for item in value)
    if isinstance(value, (set, frozenset)):
        return frozenset(_freeze_value(item) for item in value)
    return copy.deepcopy(value)


def _pickle_value(value):
    """把 MappingProxyType 转回可 pickle 容器；序列仍保持不可变 tuple。"""

    if isinstance(value, Mapping):
        return {key: _pickle_value(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return tuple(_pickle_value(item) for item in value)
    if isinstance(value, frozenset):
        return frozenset(_pickle_value(item) for item in value)
    return value


@dataclass(frozen=True)
class RuntimeConfig(Mapping[str, Any]):
    """只读的任务配置快照。"""

    _values: Mapping[str, Any]

    @classmethod
    def from_source(cls, source) -> "RuntimeConfig":
        if isinstance(source, cls):
            return source
        values = dict(source) if isinstance(source, Mapping) else vars(source)
        # 项目配置项统一使用大写名；过滤导入模块、辅助类和临时变量，确保快照可
        # 安全传给 Windows spawn DataLoader worker。
        public = {
            key: value
            for key, value in values.items()
            if not key.startswith("_") and str(key).isupper()
        }
        _validate_public(public)
        return cls(_freeze_value(public))

    def __reduce__(self):
        # MappingProxyType 本身不可 pickle；重建时重新包成只读映射。
        return RuntimeConfig.from_source, (_pickle_value(self._values),)

    def __getitem__(self, name: str):
        return self._values[name]

    def __iter__(self) -> Iterator[str]:
        return iter(self._values)

    def __len__(self) -> int:
        return len(self._values)

    def get(self, name: str, default=None):
        return self._values.get(name, default)

    def require(self, name: str):
        if name not in self._values:
            raise ValueError(f"Active config must define {name}")
        return self._values[name]

    def with_overrides(self, **updates) -> "RuntimeConfig":
        values = _pickle_value(self._values)
        values.update(updates)
        return RuntimeConfig.from_source(values)
