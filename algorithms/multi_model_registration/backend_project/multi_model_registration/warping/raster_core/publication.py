"""栅格校验、事务恢复、fsync、文件锁与原子发布。"""

import os
import json
import math
import socket
import shutil
import time
import uuid
from contextlib import contextmanager
from pathlib import Path
import numpy as np
from multi_model_registration.common.geospatial import projections_match
from .gdal_runtime import gdal
from .contracts import RasterOutputSpec

_RASTER_SIDECAR_SUFFIXES = (".aux.xml", ".ovr", ".msk", ".bounds.json")

def _temporary_raster_path(output_path):
    output_path = Path(output_path)
    return output_path.with_name(
        f".{output_path.stem}.partial-{uuid.uuid4().hex}{output_path.suffix}"
    )

def _cleanup_raster_family(raster_path):
    raster_path = Path(raster_path)
    raster_path.unlink(missing_ok=True)
    for suffix in _RASTER_SIDECAR_SUFFIXES:
        Path(f"{raster_path}{suffix}").unlink(missing_ok=True)

def _raster_family_members(raster_path):
    raster_path = Path(raster_path)
    candidates = [raster_path] + [
        Path(f"{raster_path}{suffix}") for suffix in _RASTER_SIDECAR_SUFFIXES
    ]
    return [path for path in candidates if path.exists()]

def _fsync_file(path):
    with open(path, "r+b") as handle:
        os.fsync(handle.fileno())

def _fsync_directory(path):
    if os.name == "nt":
        return
    descriptor = os.open(str(path), os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)

def _write_json_durable(path, payload):
    path = Path(path)
    temp_path = path.with_name(f"{path.name}.tmp-{uuid.uuid4().hex}")
    try:
        with open(temp_path, "w", encoding="utf-8", newline="\n") as handle:
            json.dump(payload, handle, ensure_ascii=False, sort_keys=True, indent=2)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp_path, path)
        _fsync_directory(path.parent)
    finally:
        temp_path.unlink(missing_ok=True)

def _raster_journal_path(output_path):
    output_path = Path(output_path)
    return output_path.with_name(f".{output_path.stem}.raster.journal.json")

def _restore_raster_backup(output_path, backup_dir):
    output_path = Path(output_path)
    backup_dir = Path(backup_dir)
    _cleanup_raster_family(output_path)
    if backup_dir.exists():
        for backup in backup_dir.iterdir():
            destination = output_path.parent / backup.name
            os.replace(backup, destination)
        backup_dir.rmdir()
    _fsync_directory(output_path.parent)

def _recover_raster_transaction(output_path):
    """恢复上次在 prepared 阶段中断的 Raster 整族事务。"""
    output_path = Path(output_path)
    journal_path = _raster_journal_path(output_path)
    for stale in output_path.parent.glob(f"{journal_path.name}.tmp-*"):
        stale.unlink(missing_ok=True)
    if not journal_path.exists():
        return
    with open(journal_path, "r", encoding="utf-8") as handle:
        journal = json.load(handle)
    if not isinstance(journal, dict) or journal.get("version") != 1:
        raise RuntimeError(f"Raster transaction journal is invalid: {journal_path}")
    recorded_target = Path(journal.get("target", ""))
    if recorded_target.resolve() != output_path.resolve():
        raise RuntimeError("Raster transaction journal target does not match output")
    backup_dir = Path(journal.get("backup_dir", ""))
    expected_backup_prefix = f".{output_path.stem}.raster-backup-"
    if (
        backup_dir.parent.resolve() != output_path.parent.resolve()
        or not backup_dir.name.startswith(expected_backup_prefix)
    ):
        raise RuntimeError("Raster transaction journal contains an unsafe backup path")
    state = journal.get("state")
    if state == "prepared":
        _restore_raster_backup(output_path, backup_dir)
        temp_path = journal.get("temp_path")
        if temp_path:
            temp_path = Path(temp_path)
            if (
                temp_path.parent.resolve() != output_path.parent.resolve()
                or not temp_path.name.startswith(f".{output_path.stem}.partial-")
            ):
                raise RuntimeError(
                    "Raster transaction journal contains an unsafe temporary path"
                )
            _cleanup_raster_family(temp_path)
        print(f"[Warper Transaction] Recovered interrupted raster: {output_path}")
    elif state == "committed" and backup_dir.exists():
        shutil.rmtree(backup_dir)
    elif state != "committed":
        raise RuntimeError(f"Raster transaction journal has invalid state: {state!r}")
    journal_path.unlink(missing_ok=True)
    _fsync_directory(output_path.parent)

def _dataset_output_spec(dataset):
    return RasterOutputSpec(
        width=int(dataset.RasterXSize),
        height=int(dataset.RasterYSize),
        bands=int(dataset.RasterCount),
        dtype=int(dataset.GetRasterBand(1).DataType),
        projection=dataset.GetProjection() or "",
        geotransform=tuple(float(value) for value in dataset.GetGeoTransform()),
        nodata=tuple(
            dataset.GetRasterBand(index).GetNoDataValue()
            for index in range(1, dataset.RasterCount + 1)
        ),
        mask_flags=tuple(
            int(dataset.GetRasterBand(index).GetMaskFlags())
            for index in range(1, dataset.RasterCount + 1)
        ),
        color_interpretations=tuple(
            int(dataset.GetRasterBand(index).GetColorInterpretation())
            for index in range(1, dataset.RasterCount + 1)
        ),
    )

def _nodata_equal(actual, expected):
    if actual is None or expected is None:
        return actual is None and expected is None
    try:
        if math.isnan(float(actual)) and math.isnan(float(expected)):
            return True
    except (TypeError, ValueError):
        pass
    return bool(np.isclose(float(actual), float(expected), rtol=0.0, atol=0.0))

def _validate_raster_metadata(actual_spec, expected_spec):
    """严格比较内存中的栅格规格，不执行像素读取或修改数据集。"""
    if not isinstance(actual_spec, RasterOutputSpec) or not isinstance(
        expected_spec, RasterOutputSpec
    ):
        raise TypeError("Raster metadata validation requires RasterOutputSpec values")

    actual_shape = (actual_spec.width, actual_spec.height, actual_spec.bands)
    expected_shape = (
        expected_spec.width,
        expected_spec.height,
        expected_spec.bands,
    )
    if actual_shape != expected_shape:
        raise RuntimeError(
            "Raster metadata shape does not match output contract: "
            f"actual={actual_shape}, expected={expected_shape}"
        )
    if actual_spec.dtype != expected_spec.dtype:
        raise RuntimeError(
            "Raster metadata dtype does not match output contract: "
            f"actual={actual_spec.dtype}, expected={expected_spec.dtype}"
        )
    if expected_spec.projection and not projections_match(
        actual_spec.projection, expected_spec.projection
    ):
        raise RuntimeError("Raster metadata CRS does not match output contract")

    actual_gt = np.asarray(actual_spec.geotransform, dtype=np.float64)
    expected_gt = np.asarray(expected_spec.geotransform, dtype=np.float64)
    if actual_gt.shape != (6,) or not np.isfinite(actual_gt).all():
        raise RuntimeError("Raster metadata GeoTransform is invalid")
    determinant = actual_gt[1] * actual_gt[5] - actual_gt[2] * actual_gt[4]
    if not math.isfinite(float(determinant)) or abs(float(determinant)) < 1e-18:
        raise RuntimeError("Raster metadata GeoTransform is singular")
    if expected_gt.shape != (6,) or not np.isfinite(expected_gt).all():
        raise RuntimeError("Expected raster GeoTransform is invalid")
    if not np.allclose(actual_gt, expected_gt, rtol=1e-12, atol=1e-9):
        raise RuntimeError(
            "Raster metadata GeoTransform does not match output contract: "
            f"actual={actual_spec.geotransform}, "
            f"expected={expected_spec.geotransform}"
        )

    if len(actual_spec.nodata) != len(expected_spec.nodata) or any(
        not _nodata_equal(actual_value, expected_value)
        for actual_value, expected_value in zip(
            actual_spec.nodata, expected_spec.nodata
        )
    ):
        raise RuntimeError(
            "Raster metadata NoData does not match output contract: "
            f"actual={actual_spec.nodata}, expected={expected_spec.nodata}"
        )
    if expected_spec.mask_flags and actual_spec.mask_flags != expected_spec.mask_flags:
        raise RuntimeError(
            "Raster metadata mask flags do not match output contract: "
            f"actual={actual_spec.mask_flags}, expected={expected_spec.mask_flags}"
        )
    if (
        expected_spec.color_interpretations
        and actual_spec.color_interpretations
        != expected_spec.color_interpretations
    ):
        raise RuntimeError(
            "Raster metadata color interpretations do not match output contract: "
            f"actual={actual_spec.color_interpretations}, "
            f"expected={expected_spec.color_interpretations}"
        )

def _validate_bounds_contract_files(raster_path, dataset, expected_spec):
    contract = expected_spec.bounds_contract
    manifest_path = Path(f"{raster_path}.bounds.json")
    if contract is None:
        if manifest_path.exists():
            raise RuntimeError("Unexpected bounds manifest for non-TRI raster")
        return
    if not manifest_path.is_file():
        raise RuntimeError(f"TRI bounds manifest is missing: {manifest_path}")
    with open(manifest_path, "r", encoding="utf-8") as handle:
        actual_contract = json.load(handle)
    if actual_contract != contract:
        raise RuntimeError("TRI bounds manifest does not match output contract")
    expected_metadata = {
        "MAIR_BOUNDS_POLICY": str(contract["bounds_policy"]),
        "MAIR_EXACT_MESH_COMPLETE": (
            "YES" if contract["output_contains_complete_exact_mesh"] else "NO"
        ),
    }
    for side, value in contract["outside_reference_pixels"].items():
        expected_metadata[f"MAIR_EXACT_OVERFLOW_{side.upper()}_REF_PX"] = (
            f"{float(value):.12g}"
        )
    for key, expected_value in expected_metadata.items():
        if dataset.GetMetadataItem(key) != expected_value:
            raise RuntimeError(
                f"TRI bounds metadata mismatch for {key}: "
                f"actual={dataset.GetMetadataItem(key)!r}, expected={expected_value!r}"
            )

def _raster_sample_points(width, height, include_edges=True):
    """返回固定数量、去重后的确定性像素采样点。"""
    max_x = max(0, int(width) - 1)
    max_y = max(0, int(height) - 1)
    mid_x = max_x // 2
    mid_y = max_y // 2
    points = [(0, 0), (max_x, 0), (0, max_y), (max_x, max_y), (mid_x, mid_y)]
    if include_edges:
        points[4:4] = [
            (mid_x, 0), (mid_x, max_y), (0, mid_y), (max_x, mid_y)
        ]
    return tuple(dict.fromkeys(points))

def _required_raster_read(band, xoff, yoff, width, height, label):
    """执行必须成功的栅格读取；异常或空结果都立即终止发布。"""
    try:
        array = band.ReadAsArray(
            int(xoff), int(yoff), int(width), int(height)
        )
    except Exception as exc:
        raise RuntimeError(f"Raster verification read failed ({label}): {exc}") from exc
    values = np.asarray(array) if array is not None else np.empty((0,))
    expected_size = int(width) * int(height)
    if values.size != expected_size:
        raise RuntimeError(
            f"Raster verification returned incomplete data ({label}): "
            f"actual={values.size}, expected={expected_size}"
        )
    return values

def _required_raster_multiband_read(
    dataset,
    band_count,
    xoff,
    yoff,
    width,
    height,
    label,
):
    """一次解码同一空间窗口的全部波段，并严格校验返回形状。"""
    band_count = int(band_count)
    try:
        array = dataset.ReadAsArray(
            int(xoff),
            int(yoff),
            int(width),
            int(height),
        )
    except Exception as exc:
        raise RuntimeError(
            f"Raster multiband verification read failed ({label}): {exc}"
        ) from exc
    values = np.asarray(array) if array is not None else np.empty((0,))
    if band_count == 1 and values.shape == (int(height), int(width)):
        values = values[np.newaxis, ...]
    expected_shape = (band_count, int(height), int(width))
    if values.shape != expected_shape:
        raise RuntimeError(
            f"Raster multiband verification returned incomplete data ({label}): "
            f"actual={values.shape}, expected={expected_shape}"
        )
    return values

def _stratified_block_windows(band, width, height, seed, max_blocks=256):
    """在整个影像范围内确定性分层抽取最多 max_blocks 个完整块。"""
    block_w, block_h = band.GetBlockSize()
    block_w = max(1, int(block_w))
    block_h = max(1, int(block_h))
    blocks_x = max(1, math.ceil(int(width) / block_w))
    blocks_y = max(1, math.ceil(int(height) / block_h))
    total_blocks = blocks_x * blocks_y
    if total_blocks <= max_blocks:
        selected = [(by, bx) for by in range(blocks_y) for bx in range(blocks_x)]
    else:
        grid_x = min(16, blocks_x)
        grid_y = min(16, blocks_y)
        rng = np.random.default_rng(int(seed))
        selected = []
        for gy in range(grid_y):
            y0 = gy * blocks_y // grid_y
            y1 = max(y0 + 1, (gy + 1) * blocks_y // grid_y)
            for gx in range(grid_x):
                x0 = gx * blocks_x // grid_x
                x1 = max(x0 + 1, (gx + 1) * blocks_x // grid_x)
                selected.append((
                    int(rng.integers(y0, y1)),
                    int(rng.integers(x0, x1)),
                ))
        selected = list(dict.fromkeys(selected))[:max_blocks]
    for by, bx in selected:
        xoff = bx * block_w
        yoff = by * block_h
        yield (
            xoff,
            yoff,
            min(block_w, int(width) - xoff),
            min(block_h, int(height) - yoff),
        )

def _validate_completed_raster(raster_path, expected_spec):
    """按固定上限的结构与内容契约复核临时结果。"""
    if not isinstance(expected_spec, RasterOutputSpec):
        raise TypeError("Raster validation requires a RasterOutputSpec")
    raster_path = Path(raster_path)
    if not raster_path.exists() or raster_path.stat().st_size <= 0:
        raise RuntimeError(f"Completed raster is missing or empty: {raster_path}")
    open_flags = getattr(gdal, "OF_RASTER", 0) | getattr(gdal, "OF_READONLY", 0)
    dataset = gdal.OpenEx(str(raster_path), open_flags) if hasattr(gdal, "OpenEx") else gdal.Open(str(raster_path))
    if dataset is None:
        raise RuntimeError(f"Cannot reopen completed raster: {raster_path}")
    try:
        actual = _dataset_output_spec(dataset)
        _validate_bounds_contract_files(raster_path, dataset, expected_spec)
        if (actual.width, actual.height, actual.bands) != (
            expected_spec.width,
            expected_spec.height,
            expected_spec.bands,
        ):
            raise RuntimeError(
                "Completed raster shape does not match output contract: "
                f"actual={actual.width}x{actual.height}x{actual.bands}, "
                f"expected={expected_spec.width}x{expected_spec.height}x{expected_spec.bands}"
            )
        if actual.dtype != expected_spec.dtype:
            raise RuntimeError(
                "Completed raster dtype does not match output contract: "
                f"actual={actual.dtype}, expected={expected_spec.dtype}"
            )
        if expected_spec.projection and not projections_match(
            actual.projection, expected_spec.projection
        ):
            raise RuntimeError("Completed raster CRS does not match the reference CRS")
        geotransform = np.asarray(actual.geotransform, dtype=np.float64)
        if geotransform.shape != (6,) or not np.isfinite(geotransform).all():
            raise RuntimeError("Completed raster GeoTransform is invalid")
        determinant = geotransform[1] * geotransform[5] - geotransform[2] * geotransform[4]
        if not math.isfinite(float(determinant)) or abs(float(determinant)) < 1e-18:
            raise RuntimeError("Completed raster GeoTransform is singular")
        expected_gt = np.asarray(expected_spec.geotransform, dtype=np.float64)
        if expected_gt.shape != (6,) or not np.allclose(
            geotransform, expected_gt, rtol=1e-12, atol=1e-9
        ):
            raise RuntimeError(
                "Completed raster GeoTransform does not match output contract: "
                f"actual={actual.geotransform}, expected={expected_spec.geotransform}"
            )
        if len(actual.nodata) != len(expected_spec.nodata) or any(
            not _nodata_equal(actual_value, expected_value)
            for actual_value, expected_value in zip(actual.nodata, expected_spec.nodata)
        ):
            raise RuntimeError(
                "Completed raster NoData does not match output contract: "
                f"actual={actual.nodata}, expected={expected_spec.nodata}"
            )
        if expected_spec.mask_flags and actual.mask_flags != expected_spec.mask_flags:
            raise RuntimeError(
                "Completed raster mask flags do not match output contract: "
                f"actual={actual.mask_flags}, expected={expected_spec.mask_flags}"
            )
        valid_samples = 0
        total_samples = 0
        point_reads = 0
        full_block_reads = 0
        mask_reads = 0
        overview_reads = 0
        bands = []
        for band_index in range(1, actual.bands + 1):
            band = dataset.GetRasterBand(band_index)
            if int(band.DataType) != expected_spec.dtype:
                raise RuntimeError(f"Completed raster band {band_index} dtype is inconsistent")
            bands.append(band)

        for xoff, yoff in _raster_sample_points(
            actual.width, actual.height, include_edges=True
        ):
            _required_raster_multiband_read(
                dataset,
                actual.bands,
                xoff,
                yoff,
                1,
                1,
                f"point=({xoff},{yoff})",
            )
            point_reads += actual.bands

        for xoff, yoff, width, height in _stratified_block_windows(
            bands[0],
            actual.width,
            actual.height,
            seed=0x5A17,
            max_blocks=256,
        ):
            multiband_values = _required_raster_multiband_read(
                dataset,
                actual.bands,
                xoff,
                yoff,
                width,
                height,
                f"block=({xoff},{yoff},{width},{height})",
            )
            full_block_reads += actual.bands
            for band_offset, values in enumerate(multiband_values):
                total_samples += int(values.size)
                nodata_value = expected_spec.nodata[band_offset]
                finite = np.isfinite(values)
                if nodata_value is None:
                    valid = finite
                elif math.isnan(float(nodata_value)):
                    valid = finite & ~np.isnan(values)
                else:
                    valid = finite & (values != nodata_value)
                valid_samples += int(np.count_nonzero(valid))

        for band_index, band in enumerate(bands, start=1):
            mask = band.GetMaskBand()
            if mask is None:
                raise RuntimeError(
                    f"Completed raster band {band_index} has no mask band"
                )
            for xoff, yoff in _raster_sample_points(
                actual.width, actual.height, include_edges=False
            ):
                _required_raster_read(
                    mask,
                    xoff,
                    yoff,
                    1,
                    1,
                    f"band={band_index}, mask=({xoff},{yoff})",
                )
                mask_reads += 1
            overview_count = int(band.GetOverviewCount())
            overview_indices = (
                np.linspace(
                    0,
                    overview_count - 1,
                    num=min(8, overview_count),
                    dtype=int,
                )
                if overview_count
                else ()
            )
            for overview_index in np.unique(overview_indices):
                overview = band.GetOverview(int(overview_index))
                if overview is None or overview.XSize <= 0 or overview.YSize <= 0:
                    raise RuntimeError(
                        f"Completed raster band {band_index} has an invalid overview"
                    )
                _required_raster_read(
                    overview,
                    max(0, int(overview.XSize) // 2),
                    max(0, int(overview.YSize) // 2),
                    1,
                    1,
                    f"band={band_index}, overview={int(overview_index)}",
                )
                overview_reads += 1
        valid_fraction = valid_samples / max(total_samples, 1)
        if (
            expected_spec.expected_valid_fraction_min is not None
            and valid_fraction < float(expected_spec.expected_valid_fraction_min)
        ):
            raise RuntimeError(
                "Completed raster valid fraction is below contract: "
                f"actual={valid_fraction:.6g}, "
                f"minimum={expected_spec.expected_valid_fraction_min:.6g}"
            )
        print(
            "[Warper Verify] bounded production verification passed: "
            f"points={point_reads}, full_blocks={full_block_reads}, "
            f"masks={mask_reads}, overviews={overview_reads}, "
            f"sampled_valid_fraction={valid_fraction:.4%}"
        )
        return actual
    finally:
        dataset = None

def _confirm_published_raster(raster_path, expected_spec):
    """发布后仅重开并确认元数据与五个固定点，不重复临时文件完整校验。"""
    raster_path = Path(raster_path)
    open_flags = getattr(gdal, "OF_RASTER", 0) | getattr(gdal, "OF_READONLY", 0)
    dataset = (
        gdal.OpenEx(str(raster_path), open_flags)
        if hasattr(gdal, "OpenEx")
        else gdal.Open(str(raster_path))
    )
    if dataset is None:
        raise RuntimeError(f"Cannot reopen published raster: {raster_path}")
    try:
        actual = _dataset_output_spec(dataset)
        _validate_bounds_contract_files(raster_path, dataset, expected_spec)
        if (actual.width, actual.height, actual.bands, actual.dtype) != (
            expected_spec.width,
            expected_spec.height,
            expected_spec.bands,
            expected_spec.dtype,
        ):
            raise RuntimeError(
                "Published raster shape/dtype does not match output contract"
            )
        if expected_spec.projection and not projections_match(
            actual.projection, expected_spec.projection
        ):
            raise RuntimeError("Published raster CRS does not match output contract")
        if not np.allclose(
            np.asarray(actual.geotransform, dtype=np.float64),
            np.asarray(expected_spec.geotransform, dtype=np.float64),
            rtol=1e-12,
            atol=1e-9,
        ):
            raise RuntimeError(
                "Published raster GeoTransform does not match output contract"
            )
        if len(actual.nodata) != len(expected_spec.nodata) or any(
            not _nodata_equal(actual_value, expected_value)
            for actual_value, expected_value in zip(
                actual.nodata, expected_spec.nodata
            )
        ):
            raise RuntimeError("Published raster NoData does not match output contract")
        if expected_spec.mask_flags and actual.mask_flags != expected_spec.mask_flags:
            raise RuntimeError(
                "Published raster mask flags do not match output contract"
            )
        for band_index in range(1, actual.bands + 1):
            band = dataset.GetRasterBand(band_index)
            for xoff, yoff in _raster_sample_points(
                actual.width, actual.height, include_edges=False
            ):
                _required_raster_read(
                    band,
                    xoff,
                    yoff,
                    1,
                    1,
                    f"published band={band_index}, point=({xoff},{yoff})",
                )
        print("[Warper Publish] reopen/metadata/five-point confirmation passed")
        return actual
    finally:
        dataset = None

def _promote_raster_output(temp_path, output_path, expected_spec):
    """以 journal 和同目录 backup 原子发布 TIFF 及全部 sidecar。"""
    temp_path = Path(temp_path)
    output_path = Path(output_path)
    family = _raster_family_members(temp_path)
    if temp_path not in family:
        raise RuntimeError(f"Temporary raster is missing before publish: {temp_path}")
    transaction_id = uuid.uuid4().hex
    backup_dir = output_path.with_name(
        f".{output_path.stem}.raster-backup-{transaction_id}"
    )
    old_family = _raster_family_members(output_path)
    hardlink_supported = bool(
        old_family and _raster_hardlink_supported(output_path.parent)
    )
    if old_family and not hardlink_supported:
        copy_bytes = sum(int(member.stat().st_size) for member in old_family)
        required = copy_bytes + int(math.ceil(copy_bytes * 0.15))
        free_bytes = shutil.disk_usage(output_path.parent).free
        if free_bytes < required:
            raise RuntimeError(
                "Insufficient disk space for raster transaction copy backup: "
                f"required_with_margin={required}, free={free_bytes}"
            )
    journal_path = _raster_journal_path(output_path)
    journal = {
        "version": 1,
        "state": "prepared",
        "target": str(output_path),
        "temp_path": str(temp_path),
        "backup_dir": str(backup_dir),
        "transaction_id": transaction_id,
    }
    try:
        backup_dir.mkdir()
        for member in old_family:
            backup = backup_dir / member.name
            if hardlink_supported:
                os.link(member, backup)
            else:
                shutil.copy2(member, backup)
            _fsync_file(backup)
        _fsync_directory(backup_dir)
        _write_json_durable(journal_path, journal)
    except Exception:
        if backup_dir.exists():
            shutil.rmtree(backup_dir)
        journal_path.unlink(missing_ok=True)
        _fsync_directory(output_path.parent)
        raise
    try:
        # sidecar 先就位，主 TIFF 最后替换；任何一步失败都会恢复整族旧文件。
        for suffix in _RASTER_SIDECAR_SUFFIXES:
            temp_sidecar = Path(f"{temp_path}{suffix}")
            output_sidecar = Path(f"{output_path}{suffix}")
            if temp_sidecar.exists():
                os.replace(temp_sidecar, output_sidecar)
            else:
                output_sidecar.unlink(missing_ok=True)
        os.replace(temp_path, output_path)
        _fsync_directory(output_path.parent)
        _confirm_published_raster(output_path, expected_spec)
        journal["state"] = "committed"
        _write_json_durable(journal_path, journal)
    except Exception:
        _restore_raster_backup(output_path, backup_dir)
        journal_path.unlink(missing_ok=True)
        _fsync_directory(output_path.parent)
        raise
    shutil.rmtree(backup_dir)
    journal_path.unlink(missing_ok=True)
    _fsync_directory(output_path.parent)

def _cleanup_stale_raster_partials(output_path):
    """持锁后清理同一目标遗留的 partial 主文件及其 sidecar。"""
    output_path = Path(output_path)
    prefix = f".{output_path.stem}.partial-".lower()
    suffix = output_path.suffix.lower()
    if not output_path.parent.exists():
        return
    main_paths = set()
    for candidate in output_path.parent.iterdir():
        lower_name = candidate.name.lower()
        if not lower_name.startswith(prefix):
            continue
        if lower_name.endswith(suffix):
            main_paths.add(candidate)
            continue
        for sidecar_suffix in _RASTER_SIDECAR_SUFFIXES:
            combined_suffix = suffix + sidecar_suffix
            if lower_name.endswith(combined_suffix):
                main_paths.add(
                    candidate.with_name(candidate.name[:-len(sidecar_suffix)])
                )
                break
    for partial_path in sorted(main_paths, key=lambda path: path.name.lower()):
        _cleanup_raster_family(partial_path)

@contextmanager
def _exclusive_raster_output_lock(output_path):
    """使用永久诊断锁文件串行化同一栅格目标的写入。"""
    output_path = Path(output_path)
    lock_path = output_path.with_name(f".{output_path.stem}.raster.lock")
    handle = open(lock_path, "a+b")
    acquired = False
    try:
        handle.seek(0, os.SEEK_END)
        if handle.tell() == 0:
            handle.write(b"0")
            handle.flush()
        handle.seek(0)
        if os.name == "nt":
            import msvcrt
            try:
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            except OSError as exc:
                raise RuntimeError(
                    f"Raster output is already being written: {output_path}"
                ) from exc
        else:
            import fcntl
            try:
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError as exc:
                raise RuntimeError(
                    f"Raster output is already being written: {output_path}"
                ) from exc
        acquired = True
        metadata = json.dumps(
            {
                "pid": os.getpid(),
                "hostname": socket.gethostname(),
                "started": time.time(),
                "target": str(output_path),
            },
            ensure_ascii=False,
            sort_keys=True,
        ).encode("utf-8")
        handle.seek(0)
        handle.truncate()
        handle.write(metadata)
        handle.flush()
        os.fsync(handle.fileno())
        yield
    finally:
        if acquired:
            try:
                if os.name == "nt":
                    import msvcrt
                    handle.seek(0)
                    msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
                else:
                    import fcntl
                    fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
            except OSError:
                pass
        handle.close()

def _raster_hardlink_supported(directory):
    source = Path(directory) / f".raster-hardlink-probe-{uuid.uuid4().hex}"
    target = source.with_name(f"{source.name}.link")
    try:
        with open(source, "wb") as handle:
            handle.write(b"1")
            handle.flush()
            os.fsync(handle.fileno())
        os.link(source, target)
        return True
    except OSError:
        return False
    finally:
        target.unlink(missing_ok=True)
        source.unlink(missing_ok=True)

def _preflight_raster_output_space(
    output_path,
    new_bytes,
    *,
    additional_stage_bytes=0,
):
    """在创建大图前覆盖临时结果、额外 stage 和可能的 copy backup。"""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    old_bytes = sum(
        int(member.stat().st_size)
        for member in _raster_family_members(output_path)
    )
    backup_bytes = (
        0 if _raster_hardlink_supported(output_path.parent) else old_bytes
    )
    base_required = int(new_bytes) + int(additional_stage_bytes) + backup_bytes
    required = base_required + int(math.ceil(base_required * 0.15))
    free_bytes = shutil.disk_usage(output_path.parent).free
    print(
        "[Warper Disk Preflight] "
        f"required={required}, free={free_bytes}, backup_copy={backup_bytes}"
    )
    if free_bytes < required:
        raise RuntimeError(
            "Insufficient disk space for raster temp/staging/transaction backup: "
            f"required_with_margin={required}, free={free_bytes}"
        )
