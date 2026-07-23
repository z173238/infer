"""栅格 dtype、NoData、mask 与重采样语义。"""

import math
import numpy as np
import torch
from .gdal_runtime import gdal, gdal_array
from .contracts import (
    WarpModelError,
    _SourceValidityPlan,
)

def _is_explicit_preallocated_read_compatibility_error(exc):
    """只识别旧 GDAL binding 明确报告的参数/API 不兼容错误。

    普通磁盘、解码和数据集读取错误不能进入兼容回退，否则会把损坏输入伪装成
    “旧版 GDAL 不支持 buf_obj”。
    """
    if isinstance(exc, (TypeError, ValueError)):
        return True
    if not isinstance(exc, RuntimeError):
        return False
    message = str(exc).strip().lower()
    parameter_named = "buf_obj" in message or "interleave" in message
    unsupported_marker = any(
        marker in message
        for marker in (
            "not supported",
            "unsupported",
            "unexpected keyword",
            "invalid keyword",
            "invalid argument",
            "no matching",
            "signature",
        )
    )
    return parameter_named and unsupported_marker

def _probe_preallocated_multiband_read(
    dataset, band_count, buffer_dtype=np.float32
):
    """在启动 worker 前探测一次 GDAL 预分配多波段读取能力。

    返回 True 时 block 热路径直接使用 ``buf_obj``，任何异常都按真实读取失败处理；
    返回 False 时整个任务固定使用普通多波段读取后复制，不在每个 block 内反复
    try/except。RuntimeError 只有被明确识别为 binding 参数不兼容时才允许回退。
    """
    width = max(1, min(8, int(dataset.RasterXSize)))
    height = max(1, min(8, int(dataset.RasterYSize)))
    band_count = int(band_count)
    target = np.empty(
        (height, width) if band_count == 1 else (band_count, height, width),
        dtype=np.dtype(buffer_dtype),
    )
    band_list = list(range(1, band_count + 1))
    try:
        result = dataset.ReadAsArray(
            0,
            0,
            width,
            height,
            buf_xsize=width,
            buf_ysize=height,
            buf_obj=target,
            band_list=band_list,
            interleave="band",
        )
    except Exception as exc:
        if not _is_explicit_preallocated_read_compatibility_error(exc):
            raise RuntimeError(
                "GDAL preallocated multiband read probe failed with a real or "
                "ambiguous I/O error"
            ) from exc
        # 用最基础的单波段读取确认输入本身可读；该读取也失败时必须 fail-closed。
        try:
            fallback_probe = dataset.GetRasterBand(1).ReadAsArray(
                0, 0, width, height
            )
        except Exception as fallback_exc:
            raise RuntimeError(
                "GDAL read failed while verifying preallocated-read compatibility"
            ) from fallback_exc
        if fallback_probe is None or np.asarray(fallback_probe).shape != (
            height,
            width,
        ):
            raise RuntimeError(
                "GDAL compatibility probe returned invalid fallback data"
            ) from exc
        return False
    if result is None:
        raise RuntimeError(
            "GDAL preallocated multiband read probe returned None"
        )
    result_array = np.asarray(result)
    expected_shape = (
        (height, width)
        if band_count == 1
        else (band_count, height, width)
    )
    if result_array.shape != expected_shape:
        raise RuntimeError(
            "GDAL preallocated multiband read probe returned an unexpected shape: "
            f"{result_array.shape}, expected {expected_shape}"
        )
    return True

def _read_multiband_window(
    dataset,
    xoff,
    yoff,
    width,
    height,
    band_count,
    out_float32=None,
    *,
    preallocated_read_supported=True,
):
    """一次调用读取全部波段，返回 ``[C, H, W]`` 连续数组。

    GPU 路径传入资源槽的 float32 NumPy view，GDAL 会直接写入 pinned host storage；
    旧 GDAL 若不支持 ``buf_obj``，则仍保持一次多波段读取，再复制到预分配 view。
    """
    band_list = list(range(1, int(band_count) + 1))
    target = None
    if out_float32 is not None:
        target = out_float32[0] if int(band_count) == 1 else out_float32

    if target is not None and preallocated_read_supported:
        result = dataset.ReadAsArray(
            int(xoff), int(yoff), int(width), int(height),
            buf_xsize=int(width), buf_ysize=int(height),
            buf_obj=target,
            band_list=band_list,
            interleave="band",
        )
        if result is None:
            return None
        result_array = np.asarray(result)
        expected_shape = (
            (int(height), int(width))
            if int(band_count) == 1
            else (int(band_count), int(height), int(width))
        )
        if result_array.shape != expected_shape:
            return None
        return out_float32

    try:
        data = dataset.ReadAsArray(
            int(xoff), int(yoff), int(width), int(height),
            band_list=band_list,
            interleave="band",
        )
    except TypeError:
        # 极旧 binding 仍可通过 Dataset.ReadAsArray 一次读取所有波段。
        data = dataset.ReadAsArray(int(xoff), int(yoff), int(width), int(height))
    if data is None:
        return None

    data = np.asarray(data)
    if int(band_count) == 1 and data.ndim == 2:
        data = data[np.newaxis, ...]
    if data.shape != (int(band_count), int(height), int(width)):
        return None
    if out_float32 is not None:
        np.copyto(out_float32, data, casting="unsafe")
        return out_float32
    return np.ascontiguousarray(data)

def _copy_warp_result_to_owned_numpy(host_output, orig_dtype):
    """复制成写线程独占的原始 dtype 数组，保持旧版整数 round/cast 语义。"""
    output = host_output.detach().numpy()
    if output.dtype == np.dtype(orig_dtype):
        return np.array(output, dtype=orig_dtype, copy=True, order="C")
    if np.issubdtype(orig_dtype, np.integer):
        output = np.round(output)
    # copy=True 是资源槽安全性的关键：返回后 pinned host buffer 可立即复用。
    return output.astype(orig_dtype, copy=True)

def _native_transfer_torch_dtype(numpy_dtype):
    """Return a compact lossless host/device transfer dtype when supported."""
    mapping = {
        np.dtype(np.uint8): torch.uint8,
        np.dtype(np.int8): torch.int8,
        np.dtype(np.uint16): getattr(torch, "uint16", None),
        np.dtype(np.int16): torch.int16,
        np.dtype(np.float16): torch.float16,
        np.dtype(np.float32): torch.float32,
    }
    return mapping.get(np.dtype(numpy_dtype))

def _validated_nodata_for_dtype(value, numpy_dtype, label):
    if value is None:
        return None
    numeric = float(value)
    if np.issubdtype(numpy_dtype, np.integer):
        limits = np.iinfo(numpy_dtype)
        if (
            not math.isfinite(numeric)
            or not numeric.is_integer()
            or numeric < limits.min
            or numeric > limits.max
        ):
            raise ValueError(
                f"{label}={value!r} cannot be represented by dtype {numpy_dtype}"
            )
    elif not math.isfinite(numeric) and not math.isnan(numeric):
        raise ValueError(f"{label} must be finite or NaN for dtype {numpy_dtype}")
    return numeric

def _sanitize_source_nodata_values(
    source_nodata,
    numpy_dtype,
    *,
    strict=False,
):
    """清洗继承的源 NoData 元数据，绝不猜测或制造替代值。

    可由源像素 dtype 表示的值原样保留。非法继承值在生产模式下替换为
    ``None`` 并返回审计记录；严格模式下立即报错。这里禁止钳制、回绕、
    取整、强制转换或替换数值，以免改变源像素语义。
    """
    raw_values = tuple(source_nodata or ())
    sanitized_values = []
    ignored_values = []

    for band_index, value in enumerate(raw_values, start=1):
        if value is None:
            sanitized_values.append(None)
            continue

        try:
            validated = _validated_nodata_for_dtype(
                value,
                numpy_dtype,
                f"Source band {band_index} NoData",
            )
        except (TypeError, ValueError, OverflowError) as exc:
            if strict:
                raise ValueError(
                    f"Invalid source NoData metadata at band {band_index}: "
                    f"value={value!r}, dtype={numpy_dtype}"
                ) from exc

            sanitized_values.append(None)
            ignored_values.append(
                (
                    int(band_index),
                    value,
                    str(exc),
                )
            )
        else:
            sanitized_values.append(validated)

    return tuple(sanitized_values), tuple(ignored_values)

def _log_source_nodata_sanitization(
    raw_source_nodata,
    effective_source_nodata,
    ignored_source_nodata,
    numpy_dtype,
    *,
    strict,
):
    """每张源影像至多输出一次 NoData 清洗警告。"""
    if not ignored_source_nodata:
        return

    ignored_text = ", ".join(
        f"band={band_index}, raw={raw_value!r}"
        for band_index, raw_value, _reason in ignored_source_nodata
    )
    print(
        "[Warper Raster Warning] Ignoring unrepresentable inherited source "
        f"NoData metadata: {ignored_text}; dtype={numpy_dtype}. "
        "No replacement value was invented; source pixels are preserved. "
        f"policy={'strict' if strict else 'sanitize'}"
    )

def _format_nodata_metadata_value(value):
    """把 NoData 审计值格式化为稳定、可读的 TIFF metadata 文本。"""
    if value is None:
        return "NONE"

    try:
        numeric = float(value)
    except (TypeError, ValueError, OverflowError):
        return repr(value)

    if math.isnan(numeric):
        return "NaN"
    if math.isinf(numeric):
        return "+Inf" if numeric > 0 else "-Inf"
    return repr(value)

def _set_source_nodata_audit_metadata(
    dataset,
    raw_source_nodata,
    effective_source_nodata,
    ignored_source_nodata,
    *,
    strict,
):
    """写入源 NoData 决策；任何 metadata 写入失败都终止发布。"""
    raw_values = tuple(raw_source_nodata or ())
    effective_values = tuple(effective_source_nodata or ())
    ignored_bands = {
        int(band_index)
        for band_index, _value, _reason in ignored_source_nodata
    }

    metadata = {
        "MAIR_SOURCE_NODATA_POLICY": (
            "strict" if strict else "sanitize_unrepresentable"
        ),
        "MAIR_SOURCE_NODATA_REPAIRED": (
            "YES" if ignored_source_nodata else "NO"
        ),
        "MAIR_SOURCE_NODATA_IGNORED_BANDS": (
            ",".join(str(index) for index in sorted(ignored_bands))
            if ignored_bands
            else "NONE"
        ),
    }

    max_band_count = max(len(raw_values), len(effective_values))
    for band_index in range(1, max_band_count + 1):
        raw_value = (
            raw_values[band_index - 1]
            if band_index <= len(raw_values)
            else None
        )
        effective_value = (
            effective_values[band_index - 1]
            if band_index <= len(effective_values)
            else None
        )
        metadata[f"MAIR_SOURCE_NODATA_RAW_BAND_{band_index}"] = (
            _format_nodata_metadata_value(raw_value)
        )
        metadata[f"MAIR_SOURCE_NODATA_EFFECTIVE_BAND_{band_index}"] = (
            _format_nodata_metadata_value(effective_value)
        )

    for key, value in metadata.items():
        result = dataset.SetMetadataItem(key, str(value))
        if result not in (None, 0):
            raise RuntimeError(
                f"Failed to set source NoData audit metadata {key}"
            )

def _common_source_nodata(
    source_nodata,
    numpy_dtype,
    band_count,
    *,
    strict=False,
):
    """仅在所有波段具有同一个可表示的源 NoData 时返回该值。"""
    values = tuple(source_nodata or ())
    if len(values) != int(band_count) or not values or values[0] is None:
        return None
    common = values[0]
    for value in values[1:]:
        if value is None:
            return None
        try:
            both_nan = math.isnan(float(value)) and math.isnan(float(common))
        except (TypeError, ValueError):
            both_nan = False
        if not both_nan and float(value) != float(common):
            return None
    try:
        return _validated_nodata_for_dtype(
            common, numpy_dtype, "Inherited common source NoData"
        )
    except (TypeError, ValueError, OverflowError):
        if strict:
            raise
        return None

def _resolve_output_nodata_values(
    runtime_config,
    source_nodata,
    numpy_dtype,
    band_count,
    *,
    strict_source_nodata=False,
):
    """显式配置优先；否则只继承各波段一致且可表示的源 NoData。"""
    configured = runtime_config.get("WARP_OUTPUT_NODATA")
    if configured is not None:
        value = _validated_nodata_for_dtype(
            configured, numpy_dtype, "Explicit output NoData"
        )
        return tuple(value for _ in range(int(band_count)))
    inherited = _common_source_nodata(
        source_nodata,
        numpy_dtype,
        band_count,
        strict=strict_source_nodata,
    )
    if inherited is None:
        return tuple(None for _ in range(int(band_count)))
    return tuple(inherited for _ in range(int(band_count)))

def _resolve_raster_semantics(dataset, runtime_config, *, for_tri):
    """在读像素前确定数据语义和重采样方式，拒绝可能悄悄改值的组合。"""
    first_band = dataset.GetRasterBand(1)
    numpy_type = gdal_array.GDALTypeCodeToNumericTypeCode(first_band.DataType)
    numpy_dtype = np.dtype(numpy_type) if numpy_type is not None else None
    requested = str(runtime_config.get("WARP_RASTER_SEMANTICS", "auto")).lower()
    has_palette = any(
        dataset.GetRasterBand(index).GetColorTable() is not None
        for index in range(1, dataset.RasterCount + 1)
    )
    if requested == "auto":
        if numpy_dtype is not None and np.issubdtype(numpy_dtype, np.complexfloating):
            semantics = "complex"
        elif numpy_dtype in (np.dtype(np.int64), np.dtype(np.uint64)):
            semantics = "identifier"
        elif has_palette:
            semantics = "categorical"
        elif (
            numpy_dtype is not None
            and np.issubdtype(numpy_dtype, np.integer)
            and int(dataset.RasterCount) == 1
        ):
            raise WarpModelError(
                "Single-band integer raster semantics are ambiguous; set "
                "WARP_RASTER_SEMANTICS explicitly to continuous, categorical, "
                "or identifier"
            )
        else:
            semantics = "continuous"
    else:
        semantics = requested
    requested_resampling = str(runtime_config.get("WARP_RESAMPLING", "auto")).lower()
    if requested_resampling == "auto":
        if semantics in {"categorical", "identifier"}:
            resampling = "nearest"
        else:
            resampling = "bilinear" if for_tri else "cubic"
    else:
        resampling = requested_resampling
    if resampling not in {"nearest", "bilinear", "cubic"}:
        raise ValueError("WARP_RESAMPLING must be auto, nearest, bilinear, or cubic")
    if semantics in {"categorical", "identifier"} and resampling != "nearest":
        raise WarpModelError(
            f"Raster semantics {semantics!r} requires nearest-neighbour resampling"
        )
    if semantics == "complex":
        raise WarpModelError(
            "Complex raster warping is not implemented safely; split real/imaginary "
            "bands explicitly before registration"
        )
    if for_tri and resampling == "cubic":
        raise WarpModelError(
            "TRI cubic resampling is not implemented; use bilinear for continuous "
            "rasters or nearest for categorical/identifier rasters"
        )
    if (
        numpy_dtype in (np.dtype(np.int64), np.dtype(np.uint64))
        and not (semantics == "identifier" and resampling == "nearest")
    ):
        raise WarpModelError(
            f"{numpy_dtype} rasters require identifier semantics with nearest resampling"
        )
    algorithms = {
        "nearest": gdal.GRA_NearestNeighbour,
        "bilinear": gdal.GRA_Bilinear,
        "cubic": gdal.GRA_Cubic,
    }
    print(f"[Warper Raster] semantics={semantics}, resampling={resampling}")
    return semantics, resampling, algorithms[resampling]

def _build_source_validity_plan(dataset):
    """解析 GDAL dataset/per-band mask、外部 .msk 和 alpha 的读取计划。"""
    alpha_indices = [
        index
        for index in range(1, dataset.RasterCount + 1)
        if dataset.GetRasterBand(index).GetColorInterpretation()
        == getattr(gdal, "GCI_AlphaBand", 6)
    ]
    if len(alpha_indices) > 1:
        raise WarpModelError("Source raster contains multiple alpha bands")
    alpha_index = alpha_indices[0] if alpha_indices else None
    all_valid_flag = int(getattr(gdal, "GMF_ALL_VALID", 1))
    per_dataset_flag = int(getattr(gdal, "GMF_PER_DATASET", 2))
    alpha_flag = int(getattr(gdal, "GMF_ALPHA", 4))
    nodata_flag = int(getattr(gdal, "GMF_NODATA", 8))
    shared_mask_index = None
    per_band_indices = []
    for band_index in range(1, dataset.RasterCount + 1):
        flags = int(dataset.GetRasterBand(band_index).GetMaskFlags())
        if flags & all_valid_flag:
            continue
        # NoData 和 alpha 已从源数组本身构造有效性，不重复读取 GDAL 派生 mask。
        if flags & alpha_flag and alpha_index is not None:
            continue
        if flags & nodata_flag and not (flags & per_dataset_flag):
            continue
        if flags & per_dataset_flag:
            shared_mask_index = shared_mask_index or band_index
        else:
            per_band_indices.append(band_index)
    return _SourceValidityPlan(
        shared_mask_band_index=shared_mask_index,
        per_band_mask_indices=tuple(per_band_indices),
        alpha_band_index=alpha_index,
    )

def _read_source_validity_masks(dataset, xoff, yoff, width, height, band_count, plan):
    """按计划读取 mask；共享 dataset mask 只读取一次。"""
    if plan.shared_mask_band_index is None and not plan.per_band_mask_indices:
        return None
    mask_channels = int(band_count) if plan.per_band_mask_indices else 1
    masks = np.ones(
        (mask_channels, int(height), int(width)), dtype=np.uint8
    )
    if plan.shared_mask_band_index is not None:
        shared = dataset.GetRasterBand(
            int(plan.shared_mask_band_index)
        ).GetMaskBand().ReadAsArray(int(xoff), int(yoff), int(width), int(height))
        if shared is None or np.asarray(shared).shape != (int(height), int(width)):
            raise RuntimeError("GDAL shared mask window read failed")
        masks[:] = (np.asarray(shared) > 0).astype(np.uint8)
    for band_index in plan.per_band_mask_indices:
        mask = dataset.GetRasterBand(int(band_index)).GetMaskBand().ReadAsArray(
            int(xoff), int(yoff), int(width), int(height)
        )
        if mask is None or np.asarray(mask).shape != (int(height), int(width)):
            raise RuntimeError(f"GDAL mask read failed for band {band_index}")
        masks[int(band_index) - 1] &= (np.asarray(mask) > 0).astype(np.uint8)
    return masks

def _prepare_source_nodata(
    source_array,
    source_nodata,
    *,
    source_masks=None,
    alpha_band_index=None,
    check_finite=True,
    validity_out=None,
):
    """合并 finite/NoData/mask/alpha，并返回归一化插值权重。"""
    has_declared_nodata = any(value is not None for value in source_nodata)
    has_masks = source_masks is not None
    has_alpha = alpha_band_index is not None
    if not has_declared_nodata and not check_finite and not has_masks and not has_alpha:
        return source_array, None
    values = np.asarray(source_array)
    alpha_valid = None
    if has_alpha:
        alpha_valid = values[int(alpha_band_index) - 1] > 0.0
    masks_all_valid = not has_masks or bool(np.all(np.asarray(source_masks) > 0))
    alpha_all_valid = alpha_valid is None or bool(np.all(alpha_valid))
    invalid_by_band = []
    any_invalid = False
    if has_declared_nodata or check_finite:
        for band_index, nodata_value in enumerate(source_nodata):
            invalid = (
                ~np.isfinite(values[band_index])
                if check_finite
                else np.zeros(values[band_index].shape, dtype=bool)
            )
            if nodata_value is not None:
                if math.isnan(float(nodata_value)):
                    invalid |= np.isnan(values[band_index])
                else:
                    invalid |= values[band_index] == float(nodata_value)
            invalid_by_band.append(invalid)
            any_invalid = any_invalid or bool(np.any(invalid))
    if not any_invalid and masks_all_valid and alpha_all_valid:
        return source_array, None
    mask_array = np.asarray(source_masks) if source_masks is not None else None
    per_band_validity = bool(
        has_declared_nodata
        or check_finite
        or (
            mask_array is not None
            and mask_array.shape[0] == values.shape[0]
            and values.shape[0] > 1
        )
    )
    validity_shape = values.shape if per_band_validity else (1, *values.shape[1:])
    if validity_out is None or np.asarray(validity_out).shape != validity_shape:
        validity = np.ones(validity_shape, dtype=np.float32)
    else:
        validity = np.asarray(validity_out, dtype=np.float32)
        validity.fill(1.0)
    if per_band_validity:
        for band_index, invalid in enumerate(invalid_by_band):
            validity[band_index, invalid] = 0.0
            values[band_index, invalid] = 0.0
    if source_masks is not None:
        validity *= (mask_array > 0).astype(np.float32)
    if alpha_valid is not None:
        validity *= alpha_valid[np.newaxis, ...].astype(np.float32)
    values *= (validity > 0.0).astype(values.dtype, copy=False)
    if np.all(validity == 1.0):
        return source_array, None
    return values, validity

def _normalize_masked_interpolation(
    warped_tensor,
    sampled_validity,
    *,
    alpha_band_index=None,
):
    """普通数据执行 masked normalization，alpha 保持普通双线性插值。

    alpha 可以作为有效性来源，但不能再除以采样后的 validity；否则半透明边缘会
    被归一化回接近不透明。该函数只在 validity second pass 中使用，不进入
    aa9299b1 的 all-valid common path。
    """
    if sampled_validity is None:
        return warped_tensor
    normalized = warped_tensor / sampled_validity.clamp_min(1e-6)
    if alpha_band_index is None:
        return normalized
    alpha_offset = int(alpha_band_index) - 1
    if alpha_offset < 0 or alpha_offset >= int(warped_tensor.shape[1]):
        raise WarpModelError(
            f"Invalid alpha band index {alpha_band_index} for "
            f"{int(warped_tensor.shape[1])} bands"
        )
    normalized[:, alpha_offset : alpha_offset + 1] = warped_tensor[
        :, alpha_offset : alpha_offset + 1
    ]
    return normalized
