"""TRI block 执行器；高耦合热路径保持整段原样。"""

import os
import math
import threading
import time
import concurrent.futures
import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm
from .gdal_runtime import gdal, gdal_array
from .contracts import (
    RasterOutputSpec,
    WarpBlockReadError,
    WarpModelError,
    _TriBlockResult,
)
from .geometry import (
    _gtiff_creation_options,
    _log_output_resource_estimate,
    _resolve_warp_grid_spec,
    _validate_output_shape,
    _validate_rounded_reference_duplicate_mappings,
    _write_multiband_window,
    pixel2world,
)
from .gpu_runtime import (
    _WarpGpuResourcePool,
    _WarpGpuSlotBroker,
    _capture_warp_cuda_baseline,
    _mair_cfg_bool,
    _mair_cfg_int,
    _mair_resolve_warp_devices,
    _release_warp_cuda_allocator,
)
from .publication import (
    _preflight_raster_output_space,
    _write_json_durable,
)
from .raster_semantics import (
    _build_source_validity_plan,
    _copy_warp_result_to_owned_numpy,
    _log_source_nodata_sanitization,
    _native_transfer_torch_dtype,
    _normalize_masked_interpolation,
    _prepare_source_nodata,
    _probe_preallocated_multiband_read,
    _read_multiband_window,
    _read_source_validity_masks,
    _resolve_output_nodata_values,
    _resolve_raster_semantics,
    _sanitize_source_nodata_values,
    _set_source_nodata_audit_metadata,
)
from .tri_mesh import (
    _build_delaunay_and_transforms,
    _exact_tri_mesh_reference_bounds,
    _legacy_find_simplex_maps,
    _make_robust_uniform_mesh,
    _set_tri_bounds_metadata,
    _tri_bounds_contract,
    _tri_model_fingerprint,
    _validate_local_triangles,
    _validate_tri_bounds_containment,
    _validated_global_reference_corners,
)

# 可选 native TRI 加速；失败时保持 SciPy fallback。
try:
    from multi_model_registration.warping.tri_accel import (
        TriRasterizer,
        get_native_error,
    )
except Exception:
    TriRasterizer = None
    get_native_error = lambda: None

def _bounded_map(executor, tasks, worker_func, total_blocks, max_inflight):
    task_iter = iter(tasks)
    futures = {}
    pbar = tqdm(total=total_blocks, desc="[Warper-TRI] CPU-map + GPU-sample", unit="blk")

    def submit_one():
        try:
            task = next(task_iter)
        except StopIteration:
            return False
        futures[executor.submit(worker_func, task)] = task
        return True

    # Prime a bounded number of futures. max_inflight is a pressure cap, not an
    # ordering constraint.
    for _ in range(min(max_inflight, total_blocks)):
        submit_one()

    try:
        while futures:
            done, _ = concurrent.futures.wait(
                tuple(futures.keys()),
                return_when=concurrent.futures.FIRST_COMPLETED
            )
            for fut in done:
                futures.pop(fut, None)

                # Important scheduling fix:
                # Submit replacement before yielding result to the writer. In the
                # old generator, yield suspended here and delayed submit_one() until
                # after the main thread finished GDAL WriteArray, which underfilled
                # the worker pool and amplified queue_wait on large rasters.
                try:
                    result = fut.result()
                except BaseException:
                    pbar.update(1)
                    submit_one()
                    raise

                pbar.update(1)
                submit_one()
                yield result
    finally:
        for future in futures:
            future.cancel()
        pbar.close()

def warp_with_triangulation(src_path, img_ref, matches_src, matches_ref, output_path,
                            ref_gt, ref_proj, block_size=2048,
                            runtime_config=None, runtime_device=None,
                            duplicate_validation_controls=None,
                            output_lattice_window=None):
    if runtime_config is None:
        raise ValueError("TRI warp requires an explicit RuntimeConfig")
    warp_devices = _mair_resolve_warp_devices(runtime_device, runtime_config)
    num_gpus = len(warp_devices)

    if num_gpus > 1:
        print(f"[Warper-GPU] Multi-GPU Mode Activated! Detected {num_gpus} GPUs.")
    elif num_gpus == 1:
        print(f"[Warper-GPU] Single-GPU Mode Activated.")
    else:
        print(f"[Warper-GPU] CPU Fallback Mode.")

    # 1. 获取 Src 影像信息
    # -------------------------------------------------------------
    ds_src = gdal.Open(src_path)
    if ds_src is None:
        raise RuntimeError(f"Cannot open source image: {src_path}")
    src_w, src_h = ds_src.RasterXSize, ds_src.RasterYSize
    src_bands = ds_src.RasterCount
    src_dtype = ds_src.GetRasterBand(1).DataType
    src_gt = ds_src.GetGeoTransform()
    src_proj = ds_src.GetProjection()
    raster_semantics, tri_resampling, _ = _resolve_raster_semantics(
        ds_src, runtime_config, for_tri=True
    )
    src_numpy_type = gdal_array.GDALTypeCodeToNumericTypeCode(src_dtype)
    if src_numpy_type is None:
        raise WarpModelError(
            f"TRI cannot map GDAL dtype {gdal.GetDataTypeName(src_dtype)!r} "
            "to a lossless NumPy dtype"
        )
    orig_dtype = np.dtype(src_numpy_type)
    if tri_resampling == "nearest":
        compute_numpy_dtype = None
        compute_torch_dtype = None
        warp_devices = []
        num_gpus = 0
    elif orig_dtype in (
        np.dtype(np.uint8),
        np.dtype(np.int8),
        np.dtype(np.uint16),
        np.dtype(np.int16),
        np.dtype(np.float16),
        np.dtype(np.float32),
    ):
        compute_numpy_dtype = np.dtype(np.float32)
        compute_torch_dtype = torch.float32
    elif orig_dtype in (
        np.dtype(np.int32),
        np.dtype(np.uint32),
        np.dtype(np.float64),
    ):
        compute_numpy_dtype = np.dtype(np.float64)
        compute_torch_dtype = torch.float64
        if warp_devices:
            print(
                "[Warper-TRI] float64 compute required; using exact CPU path "
                "instead of a float32 GPU conversion."
            )
            warp_devices = []
            num_gpus = 0
    else:
        raise WarpModelError(
            f"TRI has no lossless {tri_resampling} implementation for dtype {orig_dtype}"
        )
    source_transfer_torch_dtype = (
        _native_transfer_torch_dtype(orig_dtype)
        if warp_devices
        else None
    )
    if warp_devices and source_transfer_torch_dtype is None:
        source_transfer_torch_dtype = compute_torch_dtype
    source_transfer_numpy_dtype = (
        orig_dtype
        if source_transfer_torch_dtype != compute_torch_dtype
        else compute_numpy_dtype
    )
    output_transfer_torch_dtype = (
        source_transfer_torch_dtype
        if warp_devices and np.issubdtype(orig_dtype, np.integer)
        else compute_torch_dtype
    )
    print(
        f"[Warper-TRI] semantics={raster_semantics}, resampling={tri_resampling}, "
        f"source_dtype={orig_dtype}, compute_dtype={compute_numpy_dtype}"
    )
    strict_source_nodata = bool(
        runtime_config.get("WARP_STRICT_SOURCE_NODATA", False)
    )
    raw_source_nodata = tuple(
        ds_src.GetRasterBand(index).GetNoDataValue()
        for index in range(1, src_bands + 1)
    )
    source_nodata, ignored_source_nodata = _sanitize_source_nodata_values(
        raw_source_nodata,
        orig_dtype,
        strict=strict_source_nodata,
    )
    _log_source_nodata_sanitization(
        raw_source_nodata,
        source_nodata,
        ignored_source_nodata,
        orig_dtype,
        strict=strict_source_nodata,
    )
    source_validity_plan = _build_source_validity_plan(ds_src)
    needs_internal_mask = bool(
        tri_resampling == "nearest"
        or np.issubdtype(orig_dtype, np.floating)
        or any(value is not None for value in source_nodata)
        or source_validity_plan.shared_mask_band_index is not None
        or source_validity_plan.per_band_mask_indices
        or source_validity_plan.alpha_band_index is not None
    )
    aa_common_path = bool(
        tri_resampling == "bilinear"
        and compute_numpy_dtype == np.dtype(np.float32)
        and not needs_internal_mask
    )
    print(
        "[Warper-TRI Validity] "
        f"shared_mask={source_validity_plan.shared_mask_band_index is not None}, "
        f"per_band_masks={len(source_validity_plan.per_band_mask_indices)}, "
        f"alpha_band={source_validity_plan.alpha_band_index}, "
        f"internal_output_mask={needs_internal_mask}, "
        f"aa_common_path={aa_common_path}"
    )
    preallocated_read_supported = True
    if warp_devices:
        preallocated_read_supported = _probe_preallocated_multiband_read(
            ds_src,
            src_bands,
            buffer_dtype=source_transfer_numpy_dtype,
        )
        print(
            "[Warper-TRI GDAL] Preallocated multiband read: "
            + ("enabled" if preallocated_read_supported else "legacy-copy fallback")
            + f"; transfer_dtype={source_transfer_numpy_dtype}"
        )
    output_nodata_values = _resolve_output_nodata_values(
        runtime_config,
        source_nodata,
        orig_dtype,
        src_bands,
        strict_source_nodata=strict_source_nodata,
    )
    # 无效区数据值固定为 0；有效性只由 internal mask 表达。
    output_fill_values = np.zeros(src_bands, dtype=np.float32)

    # 2. 获取 Ref 尺寸和分辨率
    # -------------------------------------------------------------
    if isinstance(img_ref, str):
        ds_ref = gdal.Open(img_ref)
        if ds_ref is None:
            raise RuntimeError(f"Cannot open reference image: {img_ref}")
        ref_w, ref_h = ds_ref.RasterXSize, ds_ref.RasterYSize
        ds_ref = None
    elif isinstance(img_ref, np.ndarray):
        ref_h, ref_w = img_ref.shape[:2]
    else:
        raise TypeError(f"Unknown reference image type: {type(img_ref)}")

    # ==============================================================
    # 计算明确的输出网格模式；常见同 CRS north-up 保持历史源 GSD。
    # ==============================================================
    grid_spec = _resolve_warp_grid_spec(
        runtime_config,
        src_gt,
        src_proj,
        src_w,
        src_h,
        ref_gt,
        ref_proj,
        for_tri=True,
    )
    scale_x = grid_spec.ref_pixel_scale_x
    scale_y = grid_spec.ref_pixel_scale_y
    print(
        f"[Warper-TRI] Output grid: mode={grid_spec.mode}, "
        f"resolution={grid_spec.output_x_res:.12g}x{grid_spec.output_y_res:.12g}"
    )

    # 实际 TRI 基准模型只估计一次；输出 bounds 必须由最终规则局部网格计算。
    model_bounds_started_at = time.perf_counter()
    (
        matches_ref,
        matches_src,
        H_global,
        model_inlier_p95,
    ) = _make_robust_uniform_mesh(
        matches_ref, matches_src, ref_w, ref_h, runtime_config
    )
    if duplicate_validation_controls is not None:
        duplicate_keys, duplicate_ref, duplicate_src = (
            duplicate_validation_controls
        )
        _validate_rounded_reference_duplicate_mappings(
            duplicate_keys,
            duplicate_ref,
            duplicate_src,
            H_global,
            source_conflict_tolerance_px=runtime_config.get(
                "WARP_SOURCE_CONFLICT_TOLERANCE_PX", 1.0
            ),
            model_inlier_p95_px=model_inlier_p95,
            source_raster_size=(src_w, src_h),
        )
    tri, triangles_ref, transforms = _build_delaunay_and_transforms(
        matches_ref, matches_src
    )
    _validate_local_triangles(
        tri,
        matches_ref,
        matches_src,
        transforms,
        runtime_config,
    )
    # 输出仍使用 aa9299b1 的全局 canonical lattice，保证原点、block 对齐和
    # common path 采样完全不变；局部网格精确边界只做 containment guard。
    reference_corners = _validated_global_reference_corners(
        H_global, src_w, src_h
    )
    min_rx = int(math.floor(float(np.min(reference_corners[:, 0]))))
    max_rx = int(math.ceil(float(np.max(reference_corners[:, 0]))))
    min_ry = int(math.floor(float(np.min(reference_corners[:, 1]))))
    max_ry = int(math.ceil(float(np.max(reference_corners[:, 1]))))
    exact_mesh_bounds = _exact_tri_mesh_reference_bounds(
        tri,
        matches_ref,
        matches_src,
        transforms,
        src_w,
        src_h,
        0.0,
    )
    canonical_bounds = (min_rx, min_ry, max_rx, max_ry)
    (
        canonical_bounds,
        exact_outside,
        exact_outside_warning,
        catastrophic_bounds_limit,
    ) = _validate_tri_bounds_containment(
        canonical_bounds,
        exact_mesh_bounds,
        runtime_config.get("TRI_BOUNDS_MARGIN_PX", 2.0),
    )
    bounds_source = "global_canonical+exact_guard"
    bounds_contract = _tri_bounds_contract(
        canonical_bounds,
        exact_mesh_bounds,
        exact_outside,
        scale_x,
        scale_y,
    )
    warp_model_fingerprint = _tri_model_fingerprint(
        matches_ref, matches_src, H_global
    )
    bounds_message = (
        f"outside={tuple(round(value, 6) for value in exact_outside)}, "
        f"warning_tolerance="
        f"{float(runtime_config.get('TRI_BOUNDS_MARGIN_PX', 2.0)):.6g}px, "
        f"catastrophic_limit={catastrophic_bounds_limit:.6g}px"
    )
    if exact_outside_warning:
        print(
            "[Warper-TRI Warning] Exact mesh slightly exceeds the canonical "
            f"bounds; preserving the lattice: {bounds_message}"
        )
    else:
        print(
            "[Warper-TRI] Exact mesh containment guard passed: "
            + bounds_message
        )

    min_rx, min_ry, max_rx, max_ry = canonical_bounds
    if output_lattice_window is None:
        lattice_x = 0
        lattice_y = 0
        ref_crop_w = max_rx - min_rx
        ref_crop_h = max_ry - min_ry
        out_w = int(math.ceil(ref_crop_w / scale_x))
        out_h = int(math.ceil(ref_crop_h / scale_y))
    else:
        lattice_x, lattice_y, out_w, out_h = (
            int(value) for value in output_lattice_window
        )
        if out_w <= 0 or out_h <= 0:
            raise WarpModelError("TRI edge output window must be positive")
        ref_crop_w = out_w * scale_x
        ref_crop_h = out_h * scale_y
        bounds_source = "exact_edge_window"
        bounds_contract = None
    if ref_crop_w <= 0 or ref_crop_h <= 0:
        raise ValueError("No overlap between Reference and Source.")
    origin_ref_x = float(min_rx) + lattice_x * scale_x
    origin_ref_y = float(min_ry) + lattice_y * scale_y
    _validate_output_shape(
        out_w,
        out_h,
        runtime_config.get("WARP_MAX_OUTPUT_PIXELS", 0),
        stage="TRI",
        bounds_source=bounds_source,
    )
    new_tl_geo_x, new_tl_geo_y = pixel2world(
        origin_ref_x, origin_ref_y, ref_gt
    )
    if grid_spec.mode == "reference_grid":
        out_gt = list(ref_gt)
        out_gt[0] = new_tl_geo_x
        out_gt[3] = new_tl_geo_y
        out_gt = tuple(out_gt)
    else:
        out_gt = (
            new_tl_geo_x,
            grid_spec.output_x_res,
            0.0,
            new_tl_geo_y,
            0.0,
            -grid_spec.output_y_res,
        )

    print(f"[Warper-TRI] Bounding Box Applied (source={bounds_source}):")
    print(
        f"             Cropped Ref Area: {ref_crop_w}x{ref_crop_h} "
        f"| Query Origin: ({origin_ref_x:.6f}, {origin_ref_y:.6f}) "
        f"-> Out Size: {out_w}x{out_h}"
    )
    model_bounds_elapsed = time.perf_counter() - model_bounds_started_at

    # 3. 基准模型及规则网格已在 bounds 前构建，确保二者完全一致。
    # 4. 创建输出 GeoTIFF，输出分辨率保持源影像原始 GSD。
    driver = gdal.GetDriverByName('GTiff')
    if driver is None:
        raise RuntimeError("GDAL GTiff driver is unavailable")
    gtiff_threads = _mair_cfg_int(
        runtime_config,
        "WARP_GTIFF_THREADS",
        min(16, max(1, os.cpu_count() or 8)),
        min_value=1,
    )
    # 512 是 06038e6d/aa9299b1 common path 的稳定布局。把 1024 像素 Warp
    # block 直接作为压缩 tile 会让单个压缩任务过大，并在长任务后半段形成写盘反压。
    gtiff_tile_size = 512
    create_opts = _gtiff_creation_options(
        driver,
        gtiff_threads,
        block_size=gtiff_tile_size,
    )
    print(
        f"[Warper-TRI GTiff] compression_threads={gtiff_threads}, "
        f"tile={gtiff_tile_size}x{gtiff_tile_size}, band_write=multiband"
    )
    estimated_output_bytes = _log_output_resource_estimate(
        output_path,
        out_w,
        out_h,
        src_bands,
        src_dtype,
        block_size=block_size,
        stage="TRI",
    )
    _preflight_raster_output_space(output_path, estimated_output_bytes)
    ds_out = None
    output_mask_band = None

    # 5. 尝试启用 native TRI rasterizer。
    #    - 成功：block 内不再调用 Qhull find_simplex，减少锁等待和卡死风险。
    #    - 失败/禁用：回退到 legacy find_simplex，保持功能兼容。
    tri_engine = None
    tri_backend = str(runtime_config.get("TRI_NATIVE_BACKEND", "auto")).lower()
    if tri_backend not in {"auto", "native", "scipy"}:
        raise ValueError("TRI_NATIVE_BACKEND must be auto, native, or scipy")
    tri_bin_size = int(runtime_config.get("TRI_NATIVE_BIN_SIZE", 2048))
    if tri_bin_size <= 0:
        raise ValueError("TRI_NATIVE_BIN_SIZE must be positive")
    if tri_backend != "scipy" and TriRasterizer is not None:
        try:
            tri_engine = TriRasterizer(
                triangles_ref=triangles_ref,
                transforms=transforms,
                h_global=H_global,
                src_w=src_w,
                src_h=src_h,
                ref_w=ref_w,
                ref_h=ref_h,
                bin_size=tri_bin_size,
            )
            print(
                "[Warper-TRI Native] backend=native, "
                f"bin_size={tri_bin_size}. Qhull is removed from the block hot path."
            )
        except Exception as exc:
            if tri_backend == "native":
                raise RuntimeError(
                    "TRI_NATIVE_BACKEND='native' was requested but initialization failed"
                ) from exc
            print(f"[Warper-TRI Native Warning] Falling back to scipy. Reason: {exc}")
            err = get_native_error() if get_native_error is not None else None
            if err is not None:
                print(f"[Warper-TRI Native Warning] Build/import error: {err}")
            tri_engine = None
    elif tri_backend == "native":
        raise RuntimeError(
            "TRI_NATIVE_BACKEND='native' was requested but the extension is unavailable"
        )
    else:
        reason = "configured" if tri_backend == "scipy" else "native unavailable"
        print(f"[Warper-TRI Native] backend=scipy ({reason}).")

    # 每张卡使用有界资源槽。slot 数决定并发 block 数，stream 数决定设备执行流水线数；
    # 两者可独立配置，slot 多于 stream 时会安全地共享 stream，但各自仍有独立 buffer。
    gpu_slots_per_device = _mair_cfg_int(
        runtime_config,
        "WARP_GPU_SLOTS_PER_DEVICE",
        1 if num_gpus > 0 else 0,
        min_value=1 if num_gpus > 0 else 0,
        max_value=4,
    )
    cuda_streams_per_device = _mair_cfg_int(
        runtime_config,
        "WARP_CUDA_STREAMS_PER_DEVICE",
        gpu_slots_per_device if num_gpus > 0 else 0,
        min_value=1 if num_gpus > 0 else 0,
        max_value=2,
    )
    warp_pin_memory = _mair_cfg_bool(
        runtime_config, "WARP_PIN_MEMORY", True
    )
    warp_reuse_device_buffers = _mair_cfg_bool(
        runtime_config, "WARP_REUSE_DEVICE_BUFFERS", True
    )
    warp_cuda_baseline = _capture_warp_cuda_baseline(warp_devices)
    gpu_resource_pools = {}
    gpu_slot_broker = None

    # 每个 worker 线程维护自己的 GDAL 只读句柄；写出仍由主线程执行。
    thread_local = threading.local()
    worker_datasets = []
    worker_datasets_lock = threading.Lock()
    simplex_lock = threading.Lock()
    timing_stats = {
        "map": 0.0,
        "read": 0.0,
        "device_pipeline": 0.0,
        "write": 0.0,
        "queue_wait": 0.0,
        "validity_second_pass_blocks": 0,
        "mask_blocks": 0,
        "gpu_slot_wait": 0.0,
        "gpu_blocks": {},
    }
    timing_stats_lock = threading.Lock()
    # ==============================================================
    # 单个输出 block 的处理逻辑
    # ==============================================================
    def _process_block(block_args):
        map_started_at = time.perf_counter()
        task_idx, x, y = block_args
        bw = min(block_size, out_w - x)
        bh = min(block_size, out_h - y)
        target_device = torch.device('cpu')

        # --- A. 生成输出 block 到源图的反向采样坐标 map_x/map_y ---
        # native 路径使用 C++ rasterize；SciPy 路径使用 Qhull find_simplex。
        if tri_engine is not None:
            map_x, map_y = tri_engine.rasterize_block(
                x,
                y,
                bw,
                bh,
                scale_x,
                scale_y,
                origin_ref_x,
                origin_ref_y,
            )
        else:
            grid_y, grid_x = np.mgrid[y:y + bh, x:x + bw]
            query_x = (grid_x * scale_x) + origin_ref_x
            query_y = (grid_y * scale_y) + origin_ref_y
            points_to_query = np.vstack((query_x.ravel(), query_y.ravel())).T
            # Qhull find_simplex 在多线程中存在不稳定风险，SciPy 路径必须保留锁。
            with simplex_lock:
                map_x, map_y = _legacy_find_simplex_maps(tri, transforms, H_global, points_to_query, bh, bw)
        map_elapsed = time.perf_counter() - map_started_at

        # 无有效映射的 block 直接跳过，避免读取无意义源图窗口。
        valid_map = map_x != -1
        valid_count = int(np.count_nonzero(valid_map))
        if valid_count == 0:
            return _TriBlockResult(
                "no_valid_map",
                task_idx,
                x,
                y,
                bw,
                bh,
                mask=(
                    np.zeros((bh, bw), dtype=np.uint8)
                    if needs_internal_mask
                    else None
                ),
            )
        all_mapped = valid_count == int(map_x.size)
        if all_mapped:
            map_min_x = float(np.min(map_x))
            map_max_x = float(np.max(map_x))
            map_min_y = float(np.min(map_y))
            map_max_y = float(np.max(map_y))
        else:
            valid_x = map_x[valid_map]
            valid_y = map_y[valid_map]
            map_min_x = float(np.min(valid_x))
            map_max_x = float(np.max(valid_x))
            map_min_y = float(np.min(valid_y))
            map_max_y = float(np.max(valid_y))

        src_min_x = int(math.floor(map_min_x))
        src_max_x = int(math.ceil(map_max_x))
        src_min_y = int(math.floor(map_min_y))
        src_max_y = int(math.ceil(map_max_y))

        # 给源图读取窗口加 padding，避免双线性插值在边缘处缺少邻域像素。
        pad = 16
        src_min_x = max(0, src_min_x - pad)
        src_min_y = max(0, src_min_y - pad)
        src_max_x = min(src_w, src_max_x + pad)
        src_max_y = min(src_h, src_max_y + pad)
        src_req_w = src_max_x - src_min_x
        src_req_h = src_max_y - src_min_y
        if src_req_w <= 0 or src_req_h <= 0:
            return _TriBlockResult(
                "no_valid_map",
                task_idx,
                x,
                y,
                bw,
                bh,
                mask=(
                    np.zeros((bh, bw), dtype=np.uint8)
                    if needs_internal_mask
                    else None
                ),
            )

        map_x_local = (map_x - src_min_x).astype(np.float32)
        map_y_local = (map_y - src_min_y).astype(np.float32)

        # --- B/C. 多波段 I/O 与重采样 ---
        # GPU 路径先租用资源槽，让 GDAL 直接写入该槽的 pinned float32 host buffer；
        # CPU 路径仍一次读取全部波段，但不使用 pinned/device buffer。
        resource_pool = None
        gpu_slot = None
        if gpu_slot_broker is not None:
            slot_wait_started = time.perf_counter()
            resource_pool, gpu_slot = gpu_slot_broker.acquire(
                preferred_index=task_idx % num_gpus,
            )
            target_device = gpu_slot.device
            with timing_stats_lock:
                timing_stats["gpu_slot_wait"] += (
                    time.perf_counter() - slot_wait_started
                )
                device_key = str(target_device)
                timing_stats["gpu_blocks"][device_key] = (
                    timing_stats["gpu_blocks"].get(device_key, 0) + 1
                )
        io_complete = False
        read_started = False
        gpu_work_completed = False
        try:
            read_started_at = time.perf_counter()
            if not hasattr(thread_local, 'ds_local'):
                try:
                    thread_local.ds_local = gdal.Open(src_path, gdal.GA_ReadOnly)
                    if thread_local.ds_local is not None:
                        with worker_datasets_lock:
                            worker_datasets.append(thread_local.ds_local)
                except Exception as exc:
                    return _TriBlockResult(
                        "read_error", task_idx, x, y, bw, bh,
                        exception_type=type(exc).__name__, message=str(exc),
                    )
            ds_local = thread_local.ds_local
            if ds_local is None:
                return _TriBlockResult(
                    "read_error", task_idx, x, y, bw, bh,
                    exception_type="GDALOpenError",
                    message=f"gdal.Open returned None for {src_path}",
                )

            if gpu_slot is not None:
                host_source = gpu_slot.host_source_view(
                    src_bands,
                    src_req_h,
                    src_req_w,
                    dtype=source_transfer_torch_dtype,
                )
                host_validity = None
                read_started = True
                source_array = _read_multiband_window(
                    ds_local,
                    src_min_x, src_min_y, src_req_w, src_req_h,
                    src_bands,
                    out_float32=host_source[0].numpy(),
                    preallocated_read_supported=preallocated_read_supported,
                )
            else:
                host_source = None
                host_validity = None
                read_started = True
                source_array = _read_multiband_window(
                    ds_local,
                    src_min_x, src_min_y, src_req_w, src_req_h,
                    src_bands,
                    preallocated_read_supported=preallocated_read_supported,
                )
            if source_array is None:
                return _TriBlockResult(
                    "read_error", task_idx, x, y, bw, bh,
                    exception_type="GDALReadError",
                    message=(
                        f"ReadAsArray returned invalid data for source window "
                        f"x={src_min_x}, y={src_min_y}, w={src_req_w}, h={src_req_h}"
                    ),
                )
            if aa_common_path:
                source_validity = None
            else:
                source_masks = _read_source_validity_masks(
                    ds_local,
                    src_min_x,
                    src_min_y,
                    src_req_w,
                    src_req_h,
                    src_bands,
                    source_validity_plan,
                )
                source_array, source_validity = _prepare_source_nodata(
                    source_array,
                    source_nodata,
                    source_masks=source_masks,
                    alpha_band_index=source_validity_plan.alpha_band_index,
                    check_finite=np.issubdtype(orig_dtype, np.floating),
                    validity_out=None,
                )
                if source_validity is not None and gpu_slot is not None:
                    validity_channels = int(source_validity.shape[0])
                    host_validity = gpu_slot.host_validity_view(
                        validity_channels, src_req_h, src_req_w
                    )
                    np.copyto(
                        host_validity[0].numpy(),
                        source_validity,
                        casting="unsafe",
                    )
                    source_validity = host_validity[0].numpy()
            io_complete = True
            sampling_valid_map = None
            if not aa_common_path:
                map_fully_valid = bool(
                    all_mapped
                    and map_min_x >= 0.0
                    and map_min_y >= 0.0
                    and map_max_x <= float(src_w - 1)
                    and map_max_y <= float(src_h - 1)
                )
                if not map_fully_valid:
                    sampling_valid_map = (
                        valid_map
                        & (map_x >= 0.0)
                        & (map_y >= 0.0)
                        & (map_x <= float(src_w - 1))
                        & (map_y <= float(src_h - 1))
                    )
            read_elapsed = time.perf_counter() - read_started_at
            compute_started_at = time.perf_counter()

            if tri_resampling == "nearest":
                nearest_x = np.floor(map_x_local + 0.5).astype(np.int64)
                nearest_y = np.floor(map_y_local + 0.5).astype(np.int64)
                np.clip(nearest_x, 0, src_req_w - 1, out=nearest_x)
                np.clip(nearest_y, 0, src_req_h - 1, out=nearest_y)
                warped_np = np.ascontiguousarray(
                    source_array[:, nearest_y, nearest_x]
                )
                if sampling_valid_map is None:
                    output_valid = np.ones((bh, bw), dtype=bool)
                else:
                    output_valid = sampling_valid_map.copy()
                if source_validity is not None:
                    sampled_source_validity = source_validity[
                        :, nearest_y, nearest_x
                    ]
                    output_valid &= np.all(
                        sampled_source_validity > 0.0, axis=0
                    )
                warped_np[:, ~output_valid] = 0
                output_mask = (
                    None
                    if not needs_internal_mask or bool(np.all(output_valid))
                    else output_valid.astype(np.uint8) * 255
                )
                with timing_stats_lock:
                    timing_stats["map"] += map_elapsed
                    timing_stats["read"] += read_elapsed
                    timing_stats["device_pipeline"] += (
                        time.perf_counter() - compute_started_at
                    )
                    if source_validity is not None:
                        timing_stats["validity_second_pass_blocks"] += 1
                return _TriBlockResult(
                    "ok",
                    task_idx,
                    x,
                    y,
                    bw,
                    bh,
                    data=warped_np.astype(orig_dtype, copy=False),
                    mask=output_mask,
                )

            w_norm = max(1, src_req_w - 1)
            h_norm = max(1, src_req_h - 1)

            if gpu_slot is not None:
                # pinned host grid 先保存原始像素坐标，归一化仍在 GPU 上按旧公式执行。
                host_grid = gpu_slot.host_grid_view(bh, bw)
                host_grid_np = host_grid[0].numpy()
                host_grid_np[:, :, 0] = map_x_local
                host_grid_np[:, :, 1] = map_y_local
                async_copy = bool(gpu_slot.pin_memory)

                with torch.cuda.device(target_device), torch.cuda.stream(gpu_slot.stream), torch.inference_mode():
                    if gpu_slot.reuse_device_buffers:
                        src_tensor = gpu_slot.device_source_view(src_bands, src_req_h, src_req_w)
                        grid = gpu_slot.device_grid_view(bh, bw)
                        if source_transfer_torch_dtype == compute_torch_dtype:
                            src_tensor.copy_(
                                host_source, non_blocking=async_copy
                            )
                        else:
                            input_tensor = gpu_slot.device_input_view(
                                src_bands,
                                src_req_h,
                                src_req_w,
                                dtype=source_transfer_torch_dtype,
                            )
                            input_tensor.copy_(
                                host_source, non_blocking=async_copy
                            )
                            src_tensor.copy_(input_tensor)
                        grid.copy_(host_grid, non_blocking=async_copy)
                    else:
                        src_tensor = host_source.to(
                            target_device, non_blocking=async_copy
                        )
                        if src_tensor.dtype != compute_torch_dtype:
                            src_tensor = src_tensor.to(compute_torch_dtype)
                        grid = host_grid.to(target_device, non_blocking=async_copy)

                    # 与旧实现保持相同的两步 float32 归一化及 align_corners=True 语义。
                    grid[:, :, :, 0].div_(w_norm).mul_(2.0).sub_(1.0)
                    grid[:, :, :, 1].div_(h_norm).mul_(2.0).sub_(1.0)

                    warped_tensor = None
                    support_key = (target_device.type, str(compute_torch_dtype))
                    if (
                        gpu_slot.reuse_device_buffers
                        and gpu_slot.grid_sample_out_support.get(
                            support_key, True
                        )
                    ):
                        output_buffer = gpu_slot.device_output_view(src_bands, bh, bw)
                        try:
                            # aten out 变体允许复用输出 storage；后端不支持时只探测一次。
                            torch.ops.aten.grid_sampler_2d.out(
                                src_tensor, grid, 0, 0, True, out=output_buffer
                            )
                            warped_tensor = output_buffer
                        except (AttributeError, RuntimeError, TypeError, NotImplementedError):
                            gpu_slot.grid_sample_out_support[support_key] = False

                    if warped_tensor is None:
                        warped_tensor = F.grid_sample(
                            src_tensor,
                            grid,
                            mode='bilinear',
                            padding_mode='zeros',
                            align_corners=True,
                        )

                    sampled_validity = None
                    if source_validity is not None:
                        if gpu_slot.reuse_device_buffers:
                            validity_tensor = gpu_slot.device_validity_view(
                                int(source_validity.shape[0]), src_req_h, src_req_w
                            )
                            validity_tensor.copy_(
                                host_validity, non_blocking=async_copy
                            )
                        else:
                            validity_tensor = host_validity.to(
                                target_device, non_blocking=async_copy
                            )
                        sampled_validity = F.grid_sample(
                            validity_tensor,
                            grid,
                            mode="bilinear",
                            padding_mode="zeros",
                            align_corners=True,
                        )
                        warped_tensor = _normalize_masked_interpolation(
                            warped_tensor,
                            sampled_validity,
                            alpha_band_index=source_validity_plan.alpha_band_index,
                        )
                    target_validity = None
                    if sampled_validity is not None or sampling_valid_map is not None:
                        if sampling_valid_map is None:
                            target_validity = torch.ones(
                                (1, 1, bh, bw),
                                dtype=torch.bool,
                                device=target_device,
                            )
                        else:
                            target_validity = torch.from_numpy(
                                sampling_valid_map.astype(np.bool_, copy=False)
                            ).to(target_device).view(1, 1, bh, bw)
                        if sampled_validity is not None:
                            target_validity = target_validity & torch.all(
                                sampled_validity > 1e-6,
                                dim=1,
                                keepdim=True,
                            )
                        fill_tensor = torch.as_tensor(
                            output_fill_values,
                            dtype=warped_tensor.dtype,
                            device=target_device,
                        ).view(1, src_bands, 1, 1)
                        warped_tensor = torch.where(
                            target_validity, warped_tensor, fill_tensor
                        )

                    transfer_tensor = warped_tensor
                    if output_transfer_torch_dtype != compute_torch_dtype:
                        if np.issubdtype(orig_dtype, np.integer):
                            warped_tensor.round_()
                        transfer_tensor = gpu_slot.device_transfer_view(
                            src_bands,
                            bh,
                            bw,
                            dtype=output_transfer_torch_dtype,
                        )
                        transfer_tensor.copy_(warped_tensor)
                    host_output = gpu_slot.host_output_view(
                        src_bands,
                        bh,
                        bw,
                        dtype=output_transfer_torch_dtype,
                    )
                    host_output.copy_(
                        transfer_tensor, non_blocking=async_copy
                    )

                # D2H 必须完成后才能读取 host buffer；随后再复制成 writer 独占数组。
                gpu_slot.synchronize()
                gpu_work_completed = True
                warped_np = _copy_warp_result_to_owned_numpy(host_output[0], orig_dtype)
                if target_validity is None:
                    output_mask = None
                else:
                    output_mask = None
                    if needs_internal_mask:
                        output_mask = (
                            target_validity[0, 0].detach().cpu().numpy().astype(
                                np.uint8, copy=True
                            )
                            * 255
                        )
            else:
                # CPU fallback 保留公开 F.grid_sample 路径和旧版 round/cast 行为。
                with torch.inference_mode():
                    source_compute = np.asarray(
                        source_array, dtype=compute_numpy_dtype
                    )
                    src_tensor = torch.from_numpy(source_compute).unsqueeze(0)
                    map_x_tensor = torch.from_numpy(map_x_local).to(
                        dtype=compute_torch_dtype
                    )
                    map_y_tensor = torch.from_numpy(map_y_local).to(
                        dtype=compute_torch_dtype
                    )
                    norm_x = (map_x_tensor / w_norm) * 2.0 - 1.0
                    norm_y = (map_y_tensor / h_norm) * 2.0 - 1.0
                    grid = torch.stack([norm_x, norm_y], dim=-1).unsqueeze(0)
                    warped_tensor = F.grid_sample(
                        src_tensor,
                        grid,
                        mode='bilinear',
                        padding_mode='zeros',
                        align_corners=True,
                    )
                    sampled_validity = None
                    if source_validity is not None:
                        validity_tensor = torch.from_numpy(
                            np.asarray(source_validity, dtype=compute_numpy_dtype)
                        ).unsqueeze(0)
                        sampled_validity = F.grid_sample(
                            validity_tensor,
                            grid,
                            mode="bilinear",
                            padding_mode="zeros",
                            align_corners=True,
                        )
                        warped_tensor = _normalize_masked_interpolation(
                            warped_tensor,
                            sampled_validity,
                            alpha_band_index=source_validity_plan.alpha_band_index,
                        )
                    target_validity = None
                    if sampled_validity is not None or sampling_valid_map is not None:
                        if sampling_valid_map is None:
                            target_validity = torch.ones(
                                (1, 1, bh, bw), dtype=torch.bool
                            )
                        else:
                            target_validity = torch.from_numpy(
                                sampling_valid_map.astype(np.bool_, copy=False)
                            ).view(1, 1, bh, bw)
                        if sampled_validity is not None:
                            target_validity = target_validity & torch.all(
                                sampled_validity > 1e-6,
                                dim=1,
                                keepdim=True,
                            )
                        fill_tensor = torch.as_tensor(
                            output_fill_values,
                            dtype=warped_tensor.dtype,
                        ).view(1, src_bands, 1, 1)
                        warped_tensor = torch.where(
                            target_validity, warped_tensor, fill_tensor
                        )
                    warped_np = warped_tensor.squeeze(0).numpy()
                    if np.issubdtype(orig_dtype, np.integer):
                        warped_np = np.round(warped_np)
                    warped_np = warped_np.astype(orig_dtype, copy=True)
                    if target_validity is None:
                        output_mask = None
                    else:
                        output_mask = None
                        if needs_internal_mask:
                            output_mask = (
                                target_validity[0, 0].numpy().astype(
                                    np.uint8, copy=True
                                )
                                * 255
                            )

            with timing_stats_lock:
                timing_stats["map"] += map_elapsed
                timing_stats["read"] += read_elapsed
                timing_stats["device_pipeline"] += (
                    time.perf_counter() - compute_started_at
                )
                if source_validity is not None:
                    timing_stats["validity_second_pass_blocks"] += 1
            return _TriBlockResult(
                "ok",
                task_idx,
                x,
                y,
                bw,
                bh,
                data=warped_np,
                mask=output_mask,
            )
        except Exception as exc:
            # 只有实际 GDAL 读取阶段的异常计为 read_error；内存/GPU/计算异常继续上抛。
            if read_started and not io_complete:
                return _TriBlockResult(
                    "read_error", task_idx, x, y, bw, bh,
                    exception_type=type(exc).__name__, message=str(exc),
                )
            raise
        finally:
            if resource_pool is not None and gpu_slot is not None:
                gpu_slot_broker.release(
                    resource_pool,
                    gpu_slot,
                    completed=gpu_work_completed,
                )

    # 6. 准备输出 block 任务列表
    tasks = []
    task_idx = 0
    for y in range(0, out_h, block_size):
        for x in range(0, out_w, block_size):
            tasks.append((task_idx, x, y))
            task_idx += 1
    total_blocks = len(tasks)
    # 7. 启动有界线程池。
    # 调度并发也来自任务快照，确保配置快照能够完整复现实验。
    max_workers_default = min(16, max(1, int(4 * (os.cpu_count() or 4) // 5)))
    max_workers = _mair_cfg_int(runtime_config, "WARP_WORKERS", max_workers_default, min_value=1)
    inflight_factor = _mair_cfg_int(runtime_config, "WARP_INFLIGHT_FACTOR", 2, min_value=1)
    max_inflight_default = max(max_workers, max_workers * inflight_factor)
    max_inflight_override = _mair_cfg_int(runtime_config, "WARP_MAX_INFLIGHT", 0, min_value=0)
    max_inflight = max_inflight_override if max_inflight_override > 0 else max_inflight_default
    max_inflight = max(max_workers, min(max_inflight, total_blocks))

    print(
        f"[Warper-TRI] Starting bounded ThreadPool: workers={max_workers}, "
        f"max_inflight={max_inflight}, completion=unordered, "
        f"submit_before_yield=True, gpu_slots_per_device={gpu_slots_per_device}, "
        f"cuda_streams_per_device={cuda_streams_per_device}, pin_memory={warp_pin_memory}, "
        f"reuse_device_buffers={warp_reuse_device_buffers}"
    )

    # 主线程消费完成的 block 并顺序写 GDAL，避免并发写出风险。
    completed_blocks = 0
    block_stage_started_at = time.perf_counter()
    output_spec = None
    try:
        ds_out = driver.Create(
            output_path,
            out_w,
            out_h,
            src_bands,
            src_dtype,
            options=create_opts,
        )
        if ds_out is None:
            raise RuntimeError(
                "GDAL failed to create TRI output: "
                f"path={output_path}, size={out_w}x{out_h}, bands={src_bands}, "
                f"dtype={gdal.GetDataTypeName(src_dtype)}"
            )
        ds_out.SetGeoTransform(out_gt)
        ds_out.SetProjection(ref_proj)
        if bounds_contract is not None:
            _set_tri_bounds_metadata(ds_out, bounds_contract)
        _set_source_nodata_audit_metadata(
            ds_out,
            raw_source_nodata,
            source_nodata,
            ignored_source_nodata,
            strict=strict_source_nodata,
        )
        for band_index, nodata_value in enumerate(
            output_nodata_values, start=1
        ):
            if nodata_value is not None:
                ds_out.GetRasterBand(band_index).SetNoDataValue(nodata_value)
        if needs_internal_mask:
            mask_result = ds_out.CreateMaskBand(
                int(getattr(gdal, "GMF_PER_DATASET", 2))
            )
            if mask_result not in (None, 0):
                raise RuntimeError("GDAL failed to create TRI internal dataset mask")
            output_mask_band = ds_out.GetRasterBand(1).GetMaskBand()
            if output_mask_band is None:
                raise RuntimeError(
                    "TRI internal dataset mask is unavailable after creation"
                )
            # 默认全有效，只有边界/NoData/mask 受影响的 block 才写 mask。
            # 这与逐块写 255/0 的结果完全一致，但避免 common path 的整幅额外写放大。
            output_mask_band.Fill(255)

        for device in warp_devices:
            gpu_resource_pools[str(device)] = _WarpGpuResourcePool(
                device,
                slot_count=gpu_slots_per_device,
                stream_count=cuda_streams_per_device,
                pin_memory=warp_pin_memory,
                reuse_device_buffers=warp_reuse_device_buffers,
            )
        if gpu_resource_pools:
            gpu_slot_broker = _WarpGpuSlotBroker(
                tuple(gpu_resource_pools.values())
            )

        with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
            results = iter(
                _bounded_map(
                    executor,
                    tasks,
                    _process_block,
                    total_blocks,
                    max_inflight,
                )
            )
            while True:
                wait_started_at = time.perf_counter()
                try:
                    result = next(results)
                except StopIteration:
                    break
                with timing_stats_lock:
                    timing_stats["queue_wait"] += (
                        time.perf_counter() - wait_started_at
                    )
                write_started_at = time.perf_counter()
                completed_blocks += 1
                if result.status == "ok":
                    res_x, res_y, res_data = result.x, result.y, result.data
                    _write_multiband_window(
                        ds_out, res_data, res_x, res_y
                    )
                    if output_mask_band is not None and result.mask is not None:
                        output_mask_band.WriteArray(result.mask, res_x, res_y)
                        with timing_stats_lock:
                            timing_stats["mask_blocks"] += 1
                elif result.status == "read_error":
                    raise WarpBlockReadError(
                        "TRI source raster read failed; refusing to publish a "
                        "incomplete result: "
                        f"block={result.block_id}, xy=({result.x},{result.y}), "
                        f"{result.exception_type}: {result.message}"
                    )
                elif result.status == "no_valid_map":
                    if output_mask_band is not None and result.mask is None:
                        raise RuntimeError(
                            f"TRI empty block {result.block_id} has no zero mask"
                        )
                    if output_mask_band is not None:
                        output_mask_band.WriteArray(result.mask, result.x, result.y)
                        with timing_stats_lock:
                            timing_stats["mask_blocks"] += 1
                else:
                    raise AssertionError(f"Unknown TRI block status: {result.status}")
                # 保持 06038e6d 的稳定写回节奏。GDAL 的输入解码块和输出脏 tile
                # 共用全局 cache；若只在末尾 flush，大图会在 cache 触顶后进入同步
                # 淘汰/压缩，表现为中后段吞吐断崖。40 个 1024 block 约 120 MiB，
                # 可让压缩线程持续排空，同时不会频繁饿死计算流水线。
                if completed_blocks % 40 == 0:
                    ds_out.FlushCache()
                with timing_stats_lock:
                    timing_stats["write"] += (
                        time.perf_counter() - write_started_at
                    )
            ds_out.FlushCache()
        if completed_blocks != total_blocks:
            raise RuntimeError(
                f"TRI block completion mismatch: {completed_blocks}/{total_blocks}"
            )
        output_spec = RasterOutputSpec(
            width=out_w,
            height=out_h,
            bands=src_bands,
            dtype=src_dtype,
            projection=ref_proj or "",
            geotransform=tuple(float(value) for value in out_gt),
            nodata=output_nodata_values,
            mask_flags=tuple(
                int(ds_out.GetRasterBand(index).GetMaskFlags())
                for index in range(1, src_bands + 1)
            ),
            bounds_contract=bounds_contract,
            color_interpretations=tuple(
                int(ds_out.GetRasterBand(index).GetColorInterpretation())
                for index in range(1, src_bands + 1)
            ),
            warp_model_fingerprint=warp_model_fingerprint,
        )
        if bounds_contract is not None:
            _write_json_durable(f"{output_path}.bounds.json", bounds_contract)
        ds_src = None
        ds_out = None
    except Exception:
        ds_src = None
        ds_out = None
        try:
            if os.path.exists(output_path):
                os.remove(output_path)
        except OSError as cleanup_exc:
            print(f"[Warper-TRI Warning] Failed to remove partial output: {cleanup_exc}")
        raise
    finally:
        pool_errors = []
        if gpu_slot_broker is not None:
            gpu_slot_broker.close()
        for pool in gpu_resource_pools.values():
            try:
                pool.close()
            except Exception as exc:
                pool_errors.append(exc)
        gpu_resource_pools.clear()
        with worker_datasets_lock:
            for index in range(len(worker_datasets)):
                worker_datasets[index] = None
            worker_datasets.clear()
        try:
            _release_warp_cuda_allocator(warp_devices, warp_cuda_baseline)
        except Exception as exc:
            pool_errors.append(exc)
        if pool_errors:
            ds_src = None
            ds_out = None
            try:
                if os.path.exists(output_path):
                    os.remove(output_path)
            except OSError as cleanup_exc:
                raise RuntimeError(
                    "TRI GPU pool cleanup failed and partial output removal "
                    f"also failed: {cleanup_exc}"
                ) from pool_errors[0]
            raise RuntimeError(
                "TRI GPU resource pool cleanup failed"
            ) from pool_errors[0]

    if output_spec is None:
        raise RuntimeError("TRI warp completed without an output specification")
    print(
        "[Warper-TRI Timing] "
        f"blocks={total_blocks}, pixels={out_w * out_h}, "
        f"bounds_model={model_bounds_elapsed:.3f}s, "
        f"block_stage={time.perf_counter() - block_stage_started_at:.3f}s, "
        f"map={timing_stats['map']:.3f}s, read={timing_stats['read']:.3f}s, "
        f"device_pipeline(H2D+grid_sample+D2H)="
        f"{timing_stats['device_pipeline']:.3f}s, "
        f"write_flush={timing_stats['write']:.3f}s, "
        f"queue_wait={timing_stats['queue_wait']:.3f}s, "
        f"gpu_slot_wait={timing_stats['gpu_slot_wait']:.3f}s, "
        f"gpu_blocks={timing_stats['gpu_blocks']}, "
        f"validity_second_pass_blocks="
        f"{timing_stats['validity_second_pass_blocks']}, "
        f"mask_blocks={timing_stats['mask_blocks']}"
    )
    print(f"[Success] Triangulation Warp (GPU Accelerated) completed: {output_path}")
    return output_spec
