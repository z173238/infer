import atexit
import ctypes
import os
import threading
import weakref
from dataclasses import dataclass
from typing import Iterable, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from osgeo import gdal

from multi_model_registration.io.fast_tile_batch import get_native_error, get_native_path, load_library


_REGISTER_LOCK = threading.Lock()
_REGISTERED = False
_NATIVE = None
_NATIVE_DISABLED = False
_NATIVE_LOCK = threading.Lock()
_PRINTED_NATIVE_PATH = False
_PRINTED_NATIVE_FALLBACK = False

# Context 只能在实际执行 __getitems__ 的进程内创建。父进程的 preload_native()
# 只编译/加载共享库，不会启动线程，也不会打开 GDAL Dataset。
_CONTEXT_LOCK = threading.RLock()
_CONTEXT_PID = os.getpid()
_CONTEXTS = {}


@dataclass
class FastTileBatch:
    image0: torch.Tensor
    image1: torch.Tensor
    x_A: torch.Tensor
    y_A: torch.Tensor
    valid: torch.Tensor
    x_B: torch.Tensor
    y_B: torch.Tensor
    parent_id: torch.Tensor
    candidate_id: torch.Tensor
    candidate_prior: torch.Tensor

    def __post_init__(self):
        batch_size = int(self.image0.shape[0])
        for name in ("parent_id", "candidate_id", "candidate_prior"):
            value = getattr(self, name)
            if value is None or int(value.numel()) != batch_size:
                raise ValueError(
                    f"FastTileBatch requires {name} metadata for every sample "
                    f"({0 if value is None else value.numel()} != {batch_size})"
                )

    def as_tuple(self):
        return (
            self.image0,
            self.image1,
            self.x_A,
            self.y_A,
            self.valid,
            self.x_B,
            self.y_B,
            self.parent_id,
            self.candidate_id,
            self.candidate_prior,
        )

    def sample_tuple(self, i):
        return (
            self.image0[i],
            self.image1[i],
            int(self.x_A[i].item()),
            int(self.y_A[i].item()),
            bool(self.valid[i].item()),
            int(self.x_B[i].item()),
            int(self.y_B[i].item()),
            int(self.parent_id[i].item()),
            int(self.candidate_id[i].item()),
            float(self.candidate_prior[i].item()),
        )


def _cat_batches(batch: List[FastTileBatch]):
    if len(batch) == 1:
        return batch[0].as_tuple()
    return (
        torch.cat([b.image0 for b in batch], dim=0),
        torch.cat([b.image1 for b in batch], dim=0),
        torch.cat([b.x_A for b in batch], dim=0),
        torch.cat([b.y_A for b in batch], dim=0),
        torch.cat([b.valid for b in batch], dim=0),
        torch.cat([b.x_B for b in batch], dim=0),
        torch.cat([b.y_B for b in batch], dim=0),
        torch.cat([b.parent_id for b in batch], dim=0),
        torch.cat([b.candidate_id for b in batch], dim=0),
        torch.cat([b.candidate_prior for b in batch], dim=0),
    )


def _collate_fast_tile_batch(batch, *, collate_fn_map=None):
    return _cat_batches(batch)


def register_fast_tile_batch_collate():
    global _REGISTERED
    if _REGISTERED:
        return
    with _REGISTER_LOCK:
        if _REGISTERED:
            return
        from torch.utils.data._utils.collate import default_collate_fn_map

        default_collate_fn_map.update({FastTileBatch: _collate_fast_tile_batch})
        _REGISTERED = True


def _native_allowed(mode="auto") -> bool:
    mode = str(mode).strip().lower()
    if mode == "python":
        return False
    if mode not in {"auto", "native"}:
        raise ValueError(
            f"FAST_TILE_BATCH_MODE must be auto/native/python, got {mode!r}"
        )
    return True


def _fallback_allowed(mode="auto") -> bool:
    return str(mode).strip().lower() == "auto"


def _print_native_fallback_once(reason):
    global _PRINTED_NATIVE_FALLBACK
    if _PRINTED_NATIVE_FALLBACK:
        return
    print("[Dataset] Fast C++ batch maker unavailable; falling back to Python batch maker.")
    print(f"          Reason: {reason}")
    print("          This is slower but keeps Windows/CPU/local runs functional.")
    _PRINTED_NATIVE_FALLBACK = True


def _get_native(mode="auto"):
    global _NATIVE, _NATIVE_DISABLED, _PRINTED_NATIVE_PATH
    if not _native_allowed(mode):
        if not _fallback_allowed(mode):
            raise RuntimeError(
                "FAST_TILE_BATCH_MODE requires the native batch maker, but native "
                "loading is disabled by FAST_TILE_BATCH_MODE"
            )
        return None
    if _NATIVE_DISABLED:
        if not _fallback_allowed(mode):
            reason = get_native_error() or "a previous native load attempt failed"
            raise RuntimeError(f"Native fast tile batch maker unavailable: {reason}")
        return None
    if _NATIVE is not None:
        return _NATIVE
    with _NATIVE_LOCK:
        if _NATIVE is None and not _NATIVE_DISABLED:
            try:
                _NATIVE = load_library()
                if not _PRINTED_NATIVE_PATH:
                    native_path = get_native_path()
                    if native_path is not None:
                        print(f"[Dataset] Fast ctypes C++ batch maker loaded: {native_path}")
                    _PRINTED_NATIVE_PATH = True
            except Exception as exc:
                _NATIVE_DISABLED = True
                if not _fallback_allowed(mode):
                    raise
                _print_native_fallback_once(get_native_error() or exc)
                return None
        return _NATIVE


def preload_native(mode="auto"):
    """只在父进程预编译/加载共享库；native context 延迟到 worker 首个 batch。"""
    return _get_native(mode)


def _stats_pair(stats):
    if stats is None:
        return False, 0.0, 1.0
    mn, mx = stats
    return True, float(mn), float(mx)


def _normalize_indices(indices: Iterable[int]):
    arr = np.asarray(list(indices), dtype=np.int64)
    if arr.ndim != 1:
        arr = arr.reshape(-1)
    return np.ascontiguousarray(arr, dtype=np.int64)


def _ram_meta(src):
    if src is None:
        return None, 0, 0, 0, 0
    arr = np.asarray(src)
    if arr.dtype != np.uint8:
        raise TypeError(f"Fast RAM tile source must be uint8 after standardization, got {arr.dtype}")
    if arr.ndim != 2:
        raise ValueError(f"Fast RAM tile source must be 2D grayscale uint8, got shape {arr.shape}")
    if arr.strides[1] != 1:
        raise ValueError("Fast RAM tile source must have pixel stride 1. Use a C-contiguous grayscale array.")
    return arr, int(arr.shape[0]), int(arr.shape[1]), int(arr.strides[0]), int(arr.strides[1])


def _ram_mask_meta(source_mask):
    if source_mask is None:
        return None, 0, 0
    mask = np.asarray(source_mask)
    if mask.dtype not in (np.dtype(np.uint8), np.dtype(np.bool_)):
        raise TypeError(
            f"Fast RAM source mask must be uint8 or bool, got {mask.dtype}"
        )
    if mask.ndim != 2:
        raise ValueError(
            f"Fast RAM source mask must be 2D, got shape {mask.shape}"
        )
    if mask.strides[1] != 1:
        raise ValueError(
            "Fast RAM source mask must have contiguous pixel stride"
        )
    return mask, int(mask.strides[0]), int(mask.strides[1])


def _ptr_np(arr):
    if arr is None:
        return None
    return ctypes.c_void_p(int(arr.__array_interface__["data"][0]))


def _ptr_tensor(tensor: torch.Tensor):
    return ctypes.c_void_p(int(tensor.data_ptr()))


def _ptr_np_array(arr: np.ndarray):
    return ctypes.c_void_p(int(arr.ctypes.data))


def _dataset_nodata(dataset, source_index):
    """优先读取 Dataset 显式元数据；DISK 模式只在 context 创建时查询一次。"""
    cache_name = f"_fast_tile_nodata_cache_{source_index}"
    cached = getattr(dataset, cache_name, None)
    if cached is not None:
        return cached

    suffixes = ("0", "A") if source_index == 0 else ("1", "B")
    value = None
    for suffix in suffixes:
        for name in (f"nodata{suffix}", f"nodata_{suffix}"):
            if hasattr(dataset, name):
                candidate = getattr(dataset, name)
                if candidate is not None:
                    value = float(candidate)
                    break
        if value is not None:
            break

    is_ram = bool(getattr(dataset, f"is_ram{source_index}"))
    source = getattr(dataset, f"source{source_index}")
    if value is None and not is_ram:
        ds = gdal.Open(str(source), gdal.GA_ReadOnly)
        try:
            if ds is not None and ds.GetRasterBand(1) is not None:
                candidate = ds.GetRasterBand(1).GetNoDataValue()
                if candidate is not None:
                    value = float(candidate)
        finally:
            ds = None

    if value is None:
        runtime_config = getattr(dataset, "runtime_config", None)
        if runtime_config is not None and runtime_config.get("IMPLICIT_ZERO_NODATA", False):
            value = 0.0

    result = (value is not None, float(value or 0.0))
    setattr(dataset, cache_name, result)
    return result


def _dataset_mask_info(dataset, source_index):
    """缓存 DISK 数据源的 mask 状态；RAM ndarray 不携带 GDAL mask。"""
    cache_name = f"_fast_tile_mask_cache_{source_index}"
    cached = getattr(dataset, cache_name, None)
    if cached is not None:
        return cached

    is_ram = bool(getattr(dataset, f"is_ram{source_index}"))
    if is_ram:
        source_mask = getattr(dataset, f"source_mask{source_index}", None)
        result = (source_mask is not None, 0)
        setattr(dataset, cache_name, result)
        return result

    source = getattr(dataset, f"source{source_index}")
    ds = gdal.Open(str(source), gdal.GA_ReadOnly)
    if ds is None:
        raise RuntimeError(f"Cannot inspect source mask: {source}")

    try:
        band = ds.GetRasterBand(1)
        if band is None:
            raise RuntimeError(f"Source has no first band: {source}")
        flags = int(band.GetMaskFlags())
        all_valid = bool(flags & int(getattr(gdal, "GMF_ALL_VALID", 1)))
        result = (not all_valid, flags)
    finally:
        ds = None

    setattr(dataset, cache_name, result)
    return result


def _quality_thresholds(dataset):
    min_coverage = float(
        getattr(dataset, "fast_tile_min_coverage", 0.05)
    )
    min_std = float(
        getattr(dataset, "fast_tile_min_std", 2.0)
    )
    return max(0.0, min(1.0, min_coverage)), max(0.0, min_std)


def _native_threads_per_worker(dataset):
    """按全局预算推导每个 DataLoader worker 的持久 native 线程数。"""
    cpu_count = max(1, int(os.cpu_count() or 1))
    loader_workers = max(1, int(getattr(dataset, "inference_workers", 0) or 1))
    default_budget = min(cpu_count, 32)
    total_budget = int(
        getattr(dataset, "fast_tile_total_thread_budget", default_budget)
        or default_budget
    )
    total_budget = max(1, total_budget)

    budget_cap = max(1, total_budget // loader_workers)
    requested = getattr(dataset, "fast_tile_threads_per_worker", None)
    if requested is None or int(requested or 0) <= 0:
        requested = getattr(dataset, "fast_tile_threads_per_worker", 0)
    requested = int(requested or 0)
    if requested <= 0:
        requested = budget_cap
    return max(1, min(requested, budget_cap))


def _four_column_tasks(dataset):
    """验证固定的 ``yA,xA,yB,xB`` 任务契约。"""
    tasks = np.asarray(dataset.tasks_np, dtype=np.int64)
    if tasks.ndim != 2 or tasks.shape[1] < 4:
        raise ValueError(
            "Tile tasks must use the four-column yA,xA,yB,xB contract, "
            f"got {tasks.shape}"
        )
    return np.ascontiguousarray(tasks[:, :4], dtype=np.int64)


def _task_candidate_metadata(dataset, indices_np):
    """读取 Python 侧候选元数据，不改变 native 四列任务 ABI。"""

    task_count = int(np.asarray(dataset.tasks_np).shape[0])

    def take(name, dtype):
        values = getattr(dataset, name, None)
        if values is None:
            raise ValueError(
                f"Production tile batches require explicit {name} metadata"
            )
        values = np.asarray(values, dtype=dtype).reshape(-1)
        if values.shape[0] != task_count:
            raise ValueError(
                f"{name} length must match tile task count: "
                f"{values.shape[0]} != {task_count}"
            )
        return np.ascontiguousarray(values[indices_np], dtype=dtype)

    parent_ids = take("task_parent_ids_np", np.int64)
    candidate_ids = take("task_candidate_ids_np", np.int32)
    candidate_priors = take("task_candidate_priors_np", np.float32)
    return (
        torch.from_numpy(parent_ids),
        torch.from_numpy(candidate_ids),
        torch.from_numpy(candidate_priors),
    )


def _normalize_float_array(raw: np.ndarray, stats, valid_mask=None) -> np.ndarray:
    raw = raw.astype(np.float32, copy=False)
    if valid_mask is None:
        valid_mask = np.isfinite(raw)
    if stats is not None:
        mn, mx = float(stats[0]), float(stats[1])
    else:
        selected = raw[valid_mask]
        mn = float(np.min(selected)) if selected.size else 0.0
        mx = float(np.max(selected)) if selected.size else 1.0
        if not (mx > mn):
            mx = mn + 1.0
    denom = max(mx - mn, 1e-6)
    output = np.zeros(raw.shape, dtype=np.float32)
    output[valid_mask] = np.clip((raw[valid_mask] - mn) / denom, 0.0, 1.0)
    return output


def _read_ram_window_float(
    src: np.ndarray,
    source_mask: Optional[np.ndarray],
    req_x: int,
    req_y: int,
    req_w: int,
    req_h: int,
    tile_size: int,
    nodata=None,
) -> Tuple[torch.Tensor, bool, torch.Tensor]:
    tile = torch.zeros((tile_size, tile_size), dtype=torch.float32)
    tile_valid = torch.zeros((tile_size, tile_size), dtype=torch.bool)
    if src is None or src.size == 0 or req_w <= 0 or req_h <= 0:
        return tile, False, tile_valid

    h, w = src.shape[:2]
    act_x1 = max(0, min(int(req_x), w))
    act_y1 = max(0, min(int(req_y), h))
    act_x2 = max(0, min(int(req_x + req_w), w))
    act_y2 = max(0, min(int(req_y + req_h), h))
    act_w = act_x2 - act_x1
    act_h = act_y2 - act_y1
    if act_w <= 0 or act_h <= 0:
        return tile, False, tile_valid

    scale_x = float(tile_size) / float(req_w)
    scale_y = float(tile_size) / float(req_h)
    buf_w = max(1, int(act_w * scale_x))
    buf_h = max(1, int(act_h * scale_y))
    paste_x = max(0, int(round((act_x1 - req_x) * scale_x)))
    paste_y = max(0, int(round((act_y1 - req_y) * scale_y)))

    crop = np.ascontiguousarray(src[act_y1:act_y2, act_x1:act_x2])
    valid_np = np.ones(crop.shape, dtype=bool)
    if source_mask is not None:
        mask_crop = np.asarray(
            source_mask[act_y1:act_y2, act_x1:act_x2]
        )
        if mask_crop.shape != crop.shape:
            raise RuntimeError(
                "RAM source data/mask window shape mismatch: "
                f"{crop.shape} != {mask_crop.shape}"
            )
        valid_np &= mask_crop != 0
    if nodata is not None:
        valid_np &= crop != nodata
    crop_t = torch.from_numpy(crop.astype(np.float32, copy=False)).unsqueeze(0).unsqueeze(0)
    valid_t = torch.from_numpy(valid_np.astype(np.float32)).unsqueeze(0).unsqueeze(0)
    weighted = crop_t * valid_t
    if crop_t.shape[-2:] != (buf_h, buf_w):
        weighted = F.interpolate(weighted, size=(buf_h, buf_w), mode="area")
        valid_t = F.interpolate(valid_t, size=(buf_h, buf_w), mode="area")
    valid_resized = valid_t[0, 0] > 1e-12
    crop_resized = torch.zeros_like(valid_t[0, 0])
    crop_resized[valid_resized] = weighted[0, 0][valid_resized] / valid_t[0, 0][valid_resized]
    # native 输出先量化为 uint8 再写 float tensor；fallback 保持同一语义。
    crop_resized = torch.floor(torch.clamp(crop_resized, 0.0, 255.0) + 0.5) / 255.0

    copy_h = min(buf_h, tile_size - paste_y)
    copy_w = min(buf_w, tile_size - paste_x)
    if copy_h > 0 and copy_w > 0:
        tile[paste_y:paste_y + copy_h, paste_x:paste_x + copy_w] = crop_resized[:copy_h, :copy_w]
        tile_valid[paste_y:paste_y + copy_h, paste_x:paste_x + copy_w] = valid_resized[:copy_h, :copy_w]
    return tile, True, tile_valid


def _read_disk_window_float(
    path: str,
    full_w: int,
    full_h: int,
    stats,
    req_x: int,
    req_y: int,
    req_w: int,
    req_h: int,
    tile_size: int,
    nodata=None,
    use_dataset_mask=False,
) -> Tuple[torch.Tensor, bool, torch.Tensor]:
    tile = torch.zeros((tile_size, tile_size), dtype=torch.float32)
    tile_valid = torch.zeros((tile_size, tile_size), dtype=torch.bool)
    if req_w <= 0 or req_h <= 0:
        return tile, False, tile_valid

    act_x1 = max(0, min(int(req_x), int(full_w)))
    act_y1 = max(0, min(int(req_y), int(full_h)))
    act_x2 = max(0, min(int(req_x + req_w), int(full_w)))
    act_y2 = max(0, min(int(req_y + req_h), int(full_h)))
    act_w = act_x2 - act_x1
    act_h = act_y2 - act_y1
    if act_w <= 0 or act_h <= 0:
        return tile, False, tile_valid

    scale_x = float(tile_size) / float(req_w)
    scale_y = float(tile_size) / float(req_h)
    buf_w = max(1, int(act_w * scale_x))
    buf_h = max(1, int(act_h * scale_y))
    paste_x = max(0, int(round((act_x1 - req_x) * scale_x)))
    paste_y = max(0, int(round((act_y1 - req_y) * scale_y)))

    ds = gdal.Open(path, gdal.GA_ReadOnly)
    if ds is None:
        return tile, False, tile_valid
    try:
        band = ds.GetRasterBand(1)
        if band is None:
            return tile, False, tile_valid
        raw = band.ReadAsArray(act_x1, act_y1, act_w, act_h, buf_w, buf_h)
        if raw is None:
            return tile, False, tile_valid
        valid_np = np.isfinite(raw)
        if nodata is not None:
            valid_np &= ~np.isclose(raw, nodata, rtol=1e-12, atol=max(1e-12, abs(float(nodata)) * 1e-12))
        if use_dataset_mask:
            mask_band = band.GetMaskBand()
            if mask_band is None:
                raise RuntimeError(
                    f"Source requires a mask but GetMaskBand failed: {path}"
                )
            mask_raw = mask_band.ReadAsArray(
                act_x1,
                act_y1,
                act_w,
                act_h,
                buf_xsize=buf_w,
                buf_ysize=buf_h,
                resample_alg=gdal.GRA_NearestNeighbour,
            )
            if mask_raw is None:
                raise RuntimeError(
                    f"Failed to read source validity mask: {path}"
                )
            mask_raw = np.asarray(mask_raw)
            if mask_raw.shape != raw.shape:
                raise RuntimeError(
                    "Source data/mask shape mismatch: "
                    f"data={raw.shape}, mask={mask_raw.shape}"
                )
            valid_np &= mask_raw != 0
        normalized = _normalize_float_array(raw, stats, valid_np)
        normalized = np.floor(np.clip(normalized, 0.0, 1.0) * 255.0 + 0.5).astype(np.float32) / 255.0
        crop_t = torch.from_numpy(np.ascontiguousarray(normalized))
        valid_t = torch.from_numpy(np.ascontiguousarray(valid_np))
        copy_h = min(buf_h, tile_size - paste_y)
        copy_w = min(buf_w, tile_size - paste_x)
        if copy_h > 0 and copy_w > 0:
            tile[paste_y:paste_y + copy_h, paste_x:paste_x + copy_w] = crop_t[:copy_h, :copy_w]
            tile_valid[paste_y:paste_y + copy_h, paste_x:paste_x + copy_w] = valid_t[:copy_h, :copy_w]
        return tile, True, tile_valid
    finally:
        ds = None


def _patch_quality(tile, valid_mask):
    quality_mask = valid_mask
    valid_count = int(quality_mask.sum().item())
    coverage = float(valid_count) / float(max(1, tile.numel()))
    if valid_count == 0:
        return coverage, 0.0
    values_u8 = tile[quality_mask] * 255.0
    std_u8 = float(values_u8.std(unbiased=False).item())
    return coverage, std_u8


def _make_tile_batch_python(dataset, indices, tasks_np=None):
    indices_np = _normalize_indices(indices)
    parent_id, candidate_id, candidate_prior = _task_candidate_metadata(
        dataset, indices_np
    )
    tasks_np = _four_column_tasks(dataset) if tasks_np is None else tasks_np
    batch_size = int(indices_np.shape[0])
    tile_size = int(dataset.tile_size)

    image0 = torch.empty((batch_size, 1, tile_size, tile_size), dtype=torch.float32)
    image1 = torch.empty((batch_size, 1, tile_size, tile_size), dtype=torch.float32)
    x_A = torch.empty((batch_size,), dtype=torch.int64)
    y_A = torch.empty((batch_size,), dtype=torch.int64)
    valid = torch.empty((batch_size,), dtype=torch.bool)
    x_B = torch.empty((batch_size,), dtype=torch.int64)
    y_B = torch.empty((batch_size,), dtype=torch.int64)

    read_w_A = max(1, int(float(tile_size) * float(dataset.rf0)))
    read_w_B = max(1, int(float(tile_size) * float(dataset.rf1)))
    has_nodata0, nodata0 = _dataset_nodata(dataset, 0)
    has_nodata1, nodata1 = _dataset_nodata(dataset, 1)
    has_mask0, _mask_flags0 = _dataset_mask_info(dataset, 0)
    has_mask1, _mask_flags1 = _dataset_mask_info(dataset, 1)
    min_coverage, min_std = _quality_thresholds(dataset)

    for out_i, task_idx in enumerate(indices_np.tolist()):
        task_idx = int(task_idx)
        if task_idx < 0 or task_idx >= tasks_np.shape[0]:
            raise IndexError(f"tile task index out of range: {task_idx}")
        y0, x0, yb, xb = (int(v) for v in tasks_np[task_idx, :4])

        if dataset.is_ram0:
            patch0, read_ok0, mask0 = _read_ram_window_float(
                dataset.source0, dataset.source_mask0,
                x0, y0, read_w_A, read_w_A, tile_size,
                nodata0 if has_nodata0 else None,
            )
        else:
            patch0, read_ok0, mask0 = _read_disk_window_float(
                dataset.source0, dataset.w_A, dataset.h_A, dataset.stats0,
                x0, y0, read_w_A, read_w_A, tile_size,
                nodata0 if has_nodata0 else None,
                use_dataset_mask=has_mask0,
            )
        if dataset.is_ram1:
            patch1, read_ok1, mask1 = _read_ram_window_float(
                dataset.source1, dataset.source_mask1,
                xb, yb, read_w_B, read_w_B, tile_size,
                nodata1 if has_nodata1 else None,
            )
        else:
            patch1, read_ok1, mask1 = _read_disk_window_float(
                dataset.source1, dataset.w_B, dataset.h_B, dataset.stats1,
                xb, yb, read_w_B, read_w_B, tile_size,
                nodata1 if has_nodata1 else None,
                use_dataset_mask=has_mask1,
            )

        coverage0, std0 = _patch_quality(patch0, mask0)
        coverage1, std1 = _patch_quality(patch1, mask1)
        quality_ok = (
            coverage0 >= min_coverage and coverage1 >= min_coverage
            and std0 >= min_std and std1 >= min_std
        )

        image0[out_i, 0] = patch0
        image1[out_i, 0] = patch1
        x_A[out_i], y_A[out_i] = x0, y0
        x_B[out_i], y_B[out_i] = xb, yb
        valid[out_i] = bool(read_ok0 and read_ok1 and quality_ok)

    return FastTileBatch(
        image0,
        image1,
        x_A,
        y_A,
        valid,
        x_B,
        y_B,
        parent_id,
        candidate_id,
        candidate_prior,
    )


class _NativeContext:
    def __init__(self, native, pointer, source_refs):
        self.native = native
        self.pointer = pointer
        # context 保存 RAM 裸指针时，必须让底层 ndarray 至少活到 context 销毁。
        self.source_refs = source_refs
        self._lock = threading.Lock()

    def close(self):
        with self._lock:
            pointer, self.pointer = self.pointer, None
        if pointer:
            try:
                self.native.mair_fast_tile_destroy_context(pointer)
            except Exception:
                pass

    def abandon_after_fork(self):
        # fork 后原线程不存在，不能在子进程 join 父进程复制来的 std::thread。
        with self._lock:
            self.pointer = None
            self.source_refs = ()


def _ensure_context_process():
    global _CONTEXT_PID
    pid = os.getpid()
    if pid == _CONTEXT_PID:
        return pid
    with _CONTEXT_LOCK:
        if pid != _CONTEXT_PID:
            for context in _CONTEXTS.values():
                context.abandon_after_fork()
            _CONTEXTS.clear()
            _CONTEXT_PID = pid
    return pid


def _release_context_key(pid, key):
    if pid != os.getpid():
        return
    with _CONTEXT_LOCK:
        context = _CONTEXTS.pop(key, None)
    if context is not None:
        context.close()


def _destroy_all_contexts():
    pid = os.getpid()
    with _CONTEXT_LOCK:
        if pid != _CONTEXT_PID:
            return
        contexts = list(_CONTEXTS.values())
        _CONTEXTS.clear()
    for context in contexts:
        context.close()


atexit.register(_destroy_all_contexts)


def _source_signature(source, is_ram, source_mask=None):
    if is_ram:
        arr = np.asarray(source)
        mask_signature = None
        if source_mask is not None:
            mask = np.asarray(source_mask)
            mask_signature = (
                int(mask.__array_interface__["data"][0]),
                mask.shape,
                mask.strides,
                str(mask.dtype),
            )
        return (
            "ram",
            int(arr.__array_interface__["data"][0]),
            arr.shape,
            arr.strides,
            str(arr.dtype),
            mask_signature,
        )
    return ("disk", os.path.abspath(os.fspath(source)))


def _context_key(
    dataset,
    threads,
    min_coverage,
    min_std,
    nodata0,
    nodata1,
    mask_info0,
    mask_info1,
):
    return (
        os.getpid(),
        id(dataset),
        _source_signature(
            dataset.source0, dataset.is_ram0, dataset.source_mask0
        ),
        _source_signature(
            dataset.source1, dataset.is_ram1, dataset.source_mask1
        ),
        int(dataset.tile_size),
        float(dataset.rf0),
        float(dataset.rf1),
        int(dataset.w_A), int(dataset.h_A), int(dataset.w_B), int(dataset.h_B),
        tuple(dataset.stats0) if dataset.stats0 is not None else None,
        tuple(dataset.stats1) if dataset.stats1 is not None else None,
        nodata0, nodata1, mask_info0, mask_info1,
        int(threads), float(min_coverage), float(min_std),
    )


def _native_context_for(dataset, native):
    pid = _ensure_context_process()
    threads = _native_threads_per_worker(dataset)
    min_coverage, min_std = _quality_thresholds(dataset)
    has_nodata0, nodata_value0 = _dataset_nodata(dataset, 0)
    has_nodata1, nodata_value1 = _dataset_nodata(dataset, 1)
    has_mask0, mask_flags0 = _dataset_mask_info(dataset, 0)
    has_mask1, mask_flags1 = _dataset_mask_info(dataset, 1)
    nodata0 = (has_nodata0, nodata_value0)
    nodata1 = (has_nodata1, nodata_value1)
    mask_info0 = (has_mask0, mask_flags0)
    mask_info1 = (has_mask1, mask_flags1)
    key = _context_key(
        dataset,
        threads,
        min_coverage,
        min_std,
        nodata0,
        nodata1,
        mask_info0,
        mask_info1,
    )

    with _CONTEXT_LOCK:
        existing = _CONTEXTS.get(key)
        if existing is not None and existing.pointer:
            return existing

    arr0, h0, w0, s00, s01 = _ram_meta(dataset.source0) if dataset.is_ram0 else (None, 0, 0, 0, 0)
    arr1, h1, w1, s10, s11 = _ram_meta(dataset.source1) if dataset.is_ram1 else (None, 0, 0, 0, 0)
    ram_mask0, ms00, ms01 = _ram_mask_meta(dataset.source_mask0)
    ram_mask1, ms10, ms11 = _ram_mask_meta(dataset.source_mask1)
    has_stats0, stats0_min, stats0_max = _stats_pair(dataset.stats0)
    has_stats1, stats1_min, stats1_max = _stats_pair(dataset.stats1)
    path0 = b"" if dataset.is_ram0 else os.fsencode(os.fspath(dataset.source0))
    path1 = b"" if dataset.is_ram1 else os.fsencode(os.fspath(dataset.source1))
    errbuf = ctypes.create_string_buffer(4096)
    pointer = native.mair_fast_tile_create_context(
        _ptr_np(arr0), h0, w0, s00, s01, int(bool(dataset.is_ram0)), path0,
        _ptr_np(ram_mask0), ms00, ms01,
        _ptr_np(arr1), h1, w1, s10, s11, int(bool(dataset.is_ram1)), path1,
        _ptr_np(ram_mask1), ms10, ms11,
        int(dataset.tile_size), float(dataset.rf0), float(dataset.rf1),
        int(dataset.w_A), int(dataset.h_A), int(dataset.w_B), int(dataset.h_B),
        int(has_stats0), float(stats0_min), float(stats0_max),
        int(has_stats1), float(stats1_min), float(stats1_max),
        int(has_nodata0), float(nodata_value0),
        int(has_nodata1), float(nodata_value1),
        int(has_mask0), int(mask_flags0),
        int(has_mask1), int(mask_flags1),
        int(threads), float(min_coverage), float(min_std),
        errbuf, ctypes.sizeof(errbuf),
    )
    if not pointer:
        message = errbuf.value.decode("utf-8", errors="replace") or "native tile context creation failed"
        raise RuntimeError(message)

    created = _NativeContext(
        native, pointer, (arr0, arr1, ram_mask0, ram_mask1)
    )
    with _CONTEXT_LOCK:
        existing = _CONTEXTS.get(key)
        if existing is not None and existing.pointer:
            created.close()
            return existing
        _CONTEXTS[key] = created
        try:
            weakref.finalize(dataset, _release_context_key, pid, key)
        except TypeError:
            # 少数测试桩/扩展类型不支持 weakref，仍由进程级 atexit 兜底。
            pass
    return created


def make_tile_batch(dataset, indices):
    tasks_np = _four_column_tasks(dataset)
    mode = getattr(dataset, "fast_tile_batch_mode", "auto")
    native = _get_native(mode)
    if native is None:
        # 防御性复核：即使 native 状态由前一个任务写入进程缓存，严格模式也
        # 不能悄然退化为 Python 路径，否则同进程任务的性能语义会发生漂移。
        if not _fallback_allowed(mode):
            reason = get_native_error() or "native loader returned no library"
            raise RuntimeError(f"Native fast tile batch maker unavailable: {reason}")
        return _make_tile_batch_python(dataset, indices, tasks_np=tasks_np)

    try:
        context = _native_context_for(dataset, native)
    except Exception as exc:
        if not _fallback_allowed(mode):
            raise
        _print_native_fallback_once(exc)
        return _make_tile_batch_python(dataset, indices, tasks_np=tasks_np)

    indices_np = _normalize_indices(indices)
    parent_id, candidate_id, candidate_prior = _task_candidate_metadata(
        dataset, indices_np
    )
    batch_size = int(indices_np.shape[0])
    tile_size = int(dataset.tile_size)
    image0 = torch.empty((batch_size, 1, tile_size, tile_size), dtype=torch.float32)
    image1 = torch.empty((batch_size, 1, tile_size, tile_size), dtype=torch.float32)
    x_A = torch.empty((batch_size,), dtype=torch.int64)
    y_A = torch.empty((batch_size,), dtype=torch.int64)
    valid = torch.empty((batch_size,), dtype=torch.bool)
    x_B = torch.empty((batch_size,), dtype=torch.int64)
    y_B = torch.empty((batch_size,), dtype=torch.int64)

    errbuf = ctypes.create_string_buffer(4096)
    ret = native.mair_fast_tile_make_batch_ctx(
        context.pointer,
        _ptr_np_array(tasks_np), int(tasks_np.shape[0]),
        _ptr_np_array(indices_np), batch_size,
        _ptr_tensor(image0), _ptr_tensor(image1),
        _ptr_tensor(x_A), _ptr_tensor(y_A), _ptr_tensor(valid),
        _ptr_tensor(x_B), _ptr_tensor(y_B),
        errbuf, ctypes.sizeof(errbuf),
    )
    if ret != 0:
        message = errbuf.value.decode("utf-8", errors="replace") or f"native tile batch maker failed with code {ret}"
        raise RuntimeError(message)
    return FastTileBatch(
        image0,
        image1,
        x_A,
        y_A,
        valid,
        x_B,
        y_B,
        parent_id,
        candidate_id,
        candidate_prior,
    )
