import gc
import math
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from osgeo import gdal, osr

from multi_model_registration.pipeline.logging import DualLogger
from multi_model_registration.pipeline.runtime_config import RuntimeConfig
from multi_model_registration.pipeline.stages.io_stage import load_pipeline_inputs

def _load_runtime_config(config_module=None):
    if config_module is None:
        import config as config_module
    return RuntimeConfig.from_source(config_module)


def _bounded_target_fallback(ref_width, ref_height, warp_method):
    """按 Spatial NMS 几何容量约束面积估计失败时的控制点上限。"""
    width = max(0, int(ref_width))
    height = max(0, int(ref_height))
    # 与 matcher 的 100 px 网格、每格最多 3 点保持一致；这是实际 NMS 点数的
    # 几何上界，不会把小图任务无条件扩张到 10 万/15 万点。
    nms_capacity = int(math.ceil(width / 100.0) * math.ceil(height / 100.0) * 3)
    minimum_warp = 10 if str(warp_method).strip().upper() == "POLY3" else 4
    minimum_filter = max(4, minimum_warp)
    if nms_capacity < max(minimum_warp, minimum_filter):
        raise RuntimeError(
            "Reference extent cannot provide the minimum Spatial NMS controls: "
            f"capacity={nms_capacity}, warp_min={minimum_warp}, filter_min={minimum_filter}"
        )
    warp_target = min(nms_capacity, max(minimum_warp, min(100000, nms_capacity)))
    filter_target = min(nms_capacity, max(minimum_filter, min(150000, nms_capacity)))
    return int(warp_target), int(filter_target), int(nms_capacity)


def run_pipeline(config_module=None, setup_logging=True):
    active_config = _load_runtime_config(config_module)
    time_suffix = time.strftime("%Y%m%d_%H%M%S", time.localtime())

    # 所有任务参数都从本次不可变快照读取，不再写入 runner、matcher 或 config 模块全局。
    IMG_A_PATH = active_config.require("IMG_A_PATH")
    IMG_B_PATH = active_config.require("IMG_B_PATH")
    TYPE_A = active_config.require("TYPE_A")
    TYPE_B = active_config.require("TYPE_B")
    OUTPUT_DIR = active_config.require("OUTPUT_DIR")
    MATCHES_FILE = active_config.require("MATCHES_FILE")
    RESULT_TIF_PATH = active_config.require("RESULT_TIF_PATH")
    INTERMEDIATE_TIF_PATH = active_config.require("INTERMEDIATE_TIF_PATH")
    DEVICE_REQUEST = active_config.get("DEVICE", "auto")
    IO_WORKERS = int(active_config.get("IO_WORKERS", os.cpu_count() or 8))
    LOW_MEMORY_MODE = bool(active_config.get("LOW_MEMORY_MODE", False))
    LOCK_GPU_EARLY = bool(active_config.get("LOCK_GPU_EARLY", False))
    ENABLE_EVALUATION = bool(active_config.get("ENABLE_EVALUATION", True))
    ONLY_GENERATE_MATCHES = bool(active_config.get("ONLY_GENERATE_MATCHES", False))
    SAVE_ONLY_ONE = bool(active_config.get("SAVE_ONLY_ONE", False))
    SHP_PATH = active_config.get("SHP_PATH", "")
    WARP_ADAPTIVE_SAMPLING = bool(active_config.get("WARP_ADAPTIVE_SAMPLING", True))
    WARP_FROM_B_TO_A = bool(active_config.get("WARP_FROM_B_TO_A", True))
    WARP_METHOD = active_config.get("WARP_METHOD", "TRI")

    from multi_model_registration.common.device import resolve_runtime_device
    runtime_device = resolve_runtime_device(
        device_request=DEVICE_REQUEST,
        visible_devices=active_config.get("GPU_VISIBLE_DEVICES"),
        config_gpu_ids=active_config.get("MATCHER_GPU_IDS"),
    )
    runtime_gpu = runtime_device.is_gpu

    from multi_model_registration.warping import raster as warp_module
    from multi_model_registration.common.utils import (
        cleanup_temp_files,
        estimate_target_points_by_mask,
        get_meta,
        occupy_gpu_early,
        print_real_tif_stats,
    )
    from multi_model_registration.io.data_io import get_vis_thumb, get_vis_thumb_from_array, read_geotiff_standardized
    from multi_model_registration.matching.matcher import UnifiedMatcher
    from multi_model_registration.matching.profiles import (
        load_configured_matcher_profile,
        load_matcher_runtime_config,
    )

    if ENABLE_EVALUATION:
        from multi_model_registration.evaluation.geo_eval import compute_academic_rmse, evaluate_registration_quality

    if setup_logging:
        os.makedirs(OUTPUT_DIR, exist_ok=True)
        log_file_path = os.path.join(OUTPUT_DIR, f"run_log_{time_suffix}.txt")
        sys.stdout = DualLogger(log_file_path, sys.stdout)
        sys.stderr = DualLogger(log_file_path, sys.stderr)

    start_time = time.time()
    time_extract = 0.0
    time_filter = 0.0
    time_warp = 0.0
    pipeline_failure = None
    mode_str = "DISK (Low Memory)" if LOW_MEMORY_MODE else "RAM (High Performance)"
    print(f"=== Full Pipeline Started [{mode_str}] ===")
    print(f"=== Type Config: A={TYPE_A}, B={TYPE_B} ===")

    # 1. 显卡抢占
    gpu_lock_handle = []
    if LOCK_GPU_EARLY and runtime_gpu:
        gpu_lock_handle = occupy_gpu_early(runtime_device.gpu_ids)

    # Profile 可先解析；模型在目标点估计完成后初始化，以便收到最终不可变配置。
    matcher_profile = load_configured_matcher_profile(active_config)

    # ========================================================
    FULL_IMG_A, FULL_IMG_B, raw_w_A, raw_h_A, raw_w_B, raw_h_B = load_pipeline_inputs(
        low_memory_mode=LOW_MEMORY_MODE,
        img_a_path=IMG_A_PATH,
        img_b_path=IMG_B_PATH,
        type_a=TYPE_A,
        type_b=TYPE_B,
        io_workers=IO_WORKERS,
        runtime_config=active_config,
    )

    # ========================================================
    # 3. 自动获取点数
    # ========================================================
    META_A = get_meta(IMG_A_PATH)
    META_B = get_meta(IMG_B_PATH)

    # 评估参数集中在任务级 config 中，避免四个调用点出现不同的性能/指标语义。
    evaluation_options = {
        "sample_num": int(active_config.get("EVAL_SAMPLE_NUM", 1024)),
        "physical_window_m": active_config.get("EVAL_WINDOW_SIZE", 512),
        "strict_thresh": float(active_config.get("EVAL_SUCCESS_THRESH_STRICT", 5.0)),
        "loose_thresh": float(active_config.get("EVAL_SUCCESS_THRESH_LOOSE", 10.0)),
        "io_workers": int(active_config.get("EVAL_IO_WORKERS", min(16, IO_WORKERS))),
        "seed": int(active_config.get("EVAL_RANDOM_SEED", 42)),
        "feature_method": active_config.get("EVAL_FEATURE_METHOD", "GRAD_MAG"),
        "structure_blur": int(active_config.get("EVAL_STRUCTURE_BLUR", 5)),
        "low_texture_thresh": float(active_config.get("EVAL_LOW_TEXTURE_THRESH", 0.05)),
        "pcr_thresh": float(active_config.get("EVAL_PCR_THRESH", 0.05)),
        "return_metric": active_config.get("EVAL_RETURN_METRIC", "trimmed_mean"),
        "mask_max_dim": int(active_config.get("EVAL_MASK_MAX_DIM", 1024)),
        "correlation_max_size": int(active_config.get("EVAL_CORRELATION_MAX_SIZE", 512)),
        "ldi_max_size": int(active_config.get("EVAL_LDI_MAX_SIZE", 256)),
        "max_pending_factor": int(active_config.get("EVAL_MAX_PENDING_FACTOR", 2)),
        "attempt_factor": int(active_config.get("EVAL_ATTEMPT_FACTOR", 32)),
        "use_direct_read": bool(active_config.get("EVAL_USE_DIRECT_READ", True)),
    }

    def _positive_int(value):
        try:
            parsed = int(value)
        except (TypeError, ValueError, OverflowError):
            return None
        return parsed if parsed > 0 else None

    WARP_TARGET_POINTS = _positive_int(active_config.get("WARP_TARGET_POINTS"))
    MATCH_FILTER_TARGET = _positive_int(active_config.get("MATCH_FILTER_TARGET"))
    warp_target_source = "user" if WARP_TARGET_POINTS is not None else "unresolved"
    filter_target_source = "user" if MATCH_FILTER_TARGET is not None else "unresolved"
    if WARP_TARGET_POINTS is None or MATCH_FILTER_TARGET is None:
        try:
            estimated_warp, estimated_filter = estimate_target_points_by_mask(
                src_A=FULL_IMG_A, src_B=FULL_IMG_B,
                meta_A=META_A, meta_B=META_B,
                path_A=IMG_A_PATH, path_B=IMG_B_PATH,
                io_workers=IO_WORKERS,
            )
            if WARP_TARGET_POINTS is None:
                WARP_TARGET_POINTS = _positive_int(estimated_warp)
                if WARP_TARGET_POINTS is not None:
                    warp_target_source = "area_estimate"
            if MATCH_FILTER_TARGET is None:
                MATCH_FILTER_TARGET = _positive_int(estimated_filter)
                if MATCH_FILTER_TARGET is not None:
                    filter_target_source = "area_estimate"
        except Exception as exc:
            print(f"[Warning] Automatic area estimation failed ({exc}); using bounded fallback.")

    nms_capacity = None
    if WARP_TARGET_POINTS is None or MATCH_FILTER_TARGET is None:
        fallback_warp, fallback_filter, nms_capacity = _bounded_target_fallback(
            raw_w_A, raw_h_A, WARP_METHOD
        )
        if WARP_TARGET_POINTS is None:
            WARP_TARGET_POINTS = fallback_warp
            warp_target_source = "bounded_fallback"
        if MATCH_FILTER_TARGET is None:
            MATCH_FILTER_TARGET = fallback_filter
            filter_target_source = "bounded_fallback"

    print(
        f"[Area Calculator] Resolved WARP_TARGET_POINTS  : {WARP_TARGET_POINTS} "
        f"(source={warp_target_source})"
    )
    print(
        f"[Area Calculator] Resolved MATCH_FILTER_TARGET : {MATCH_FILTER_TARGET} "
        f"(source={filter_target_source})"
    )
    if nms_capacity is not None:
        print(f"[Area Calculator] Spatial NMS capacity upper bound: {nms_capacity}")

    active_config = active_config.with_overrides(
        WARP_TARGET_POINTS=WARP_TARGET_POINTS,
        MATCH_FILTER_TARGET=MATCH_FILTER_TARGET,
        TARGET_POINT_SOURCES={
            "warp": warp_target_source,
            "filter": filter_target_source,
            "nms_capacity_upper_bound": nms_capacity,
        },
    )
    matcher_runtime = load_matcher_runtime_config(active_config, matcher_profile)

    # ========================================================
    # 4. 评估阶段 (Pre-Check)
    # ========================================================
    score_pre = None

    if ENABLE_EVALUATION:
        print("\n[Eval] Running Pre-Registration Evaluation...")
        if not LOW_MEMORY_MODE:
            score_pre = evaluate_registration_quality(
                "PRE-CHECK", FULL_IMG_A, FULL_IMG_B,
                ref_meta=META_A, mov_meta=META_B,
                **evaluation_options,
            )
        else:
            score_pre = evaluate_registration_quality(
                "PRE-CHECK", IMG_A_PATH, IMG_B_PATH,
                ref_meta=META_A, mov_meta=META_B,
                **evaluation_options,
            )
    else:
        print("\n[Info] Pre-Evaluation skipped (disabled by config).")

    # ========================================================
    # 5. 匹配阶段
    # ========================================================
    if LOCK_GPU_EARLY and gpu_lock_handle:
        print("[System] Releasing early GPU lock...")
        del gpu_lock_handle

    matcher = None
    pts_ref = pts_src = src_A_used = src_B_used = None
    try:
        matcher = UnifiedMatcher(
            profile=matcher_profile,
            device=DEVICE_REQUEST,
            runtime_config=matcher_runtime,
            runtime_device=runtime_device,
        )
        # 注意：这里返回的 pts_src 是相对于 src_B_used 的像素坐标。
        (
            pts_ref,
            pts_src,
            src_A_used,
            src_B_used,
            time_extract,
            time_filter,
        ) = matcher.get_matches(FULL_IMG_A, TYPE_A, FULL_IMG_B, TYPE_B)
        if warp_target_source == "bounded_fallback" and pts_ref is not None:
            available_final = int(len(pts_ref))
            WARP_TARGET_POINTS = min(
                int(WARP_TARGET_POINTS), max(1, available_final)
            )
            active_config = active_config.with_overrides(
                WARP_TARGET_POINTS=WARP_TARGET_POINTS
            )
            print(
                "[Area Calculator] Bounded WARP_TARGET_POINTS by final inliers: "
                f"{WARP_TARGET_POINTS}/{available_final}"
            )

        if pts_ref is not None and len(pts_ref) > 10:
            print(f"[Output] Saving matches to {MATCHES_FILE}...")
            np.savez(MATCHES_FILE, pts_ref=pts_ref, pts_src=pts_src)

            print("[Vis] Generating visualization...")
            try:
                vis_path_B = (
                    src_B_used if isinstance(src_B_used, str) else IMG_B_PATH
                )
                print(f"[Vis] Reading B from: {vis_path_B}")

                vis_type_B = TYPE_B
                if vis_path_B == INTERMEDIATE_TIF_PATH:
                    vis_type_B = "GRAY" if TYPE_B == "RGB" else TYPE_B

                vis_max_dim = int(active_config.get("VIS_THUMB_MAX_DIM", 1600))
                if not LOW_MEMORY_MODE and isinstance(FULL_IMG_A, np.ndarray):
                    vis_A = get_vis_thumb_from_array(
                        FULL_IMG_A, img_type=TYPE_A, max_dim=vis_max_dim
                    )
                else:
                    vis_A = get_vis_thumb(
                        IMG_A_PATH,
                        img_type=TYPE_A,
                        max_dim=vis_max_dim,
                        io_workers=IO_WORKERS,
                    )

                if (
                    not LOW_MEMORY_MODE
                    and vis_path_B == IMG_B_PATH
                    and isinstance(FULL_IMG_B, np.ndarray)
                ):
                    vis_B = get_vis_thumb_from_array(
                        FULL_IMG_B, img_type=vis_type_B, max_dim=vis_max_dim
                    )
                else:
                    vis_B = get_vis_thumb(
                        vis_path_B,
                        img_type=vis_type_B,
                        max_dim=vis_max_dim,
                        io_workers=IO_WORKERS,
                    )

                if vis_path_B == IMG_B_PATH:
                    raw_w_vis_B = raw_w_B
                else:
                    ds_vis = gdal.Open(vis_path_B)
                    if ds_vis is None:
                        raise RuntimeError(
                            f"Cannot open visualization source: {vis_path_B}"
                        )
                    raw_w_vis_B = ds_vis.RasterXSize
                    ds_vis = None

                dynamic_vis_file = os.path.join(
                    OUTPUT_DIR, f"vis_check_{time_suffix}.jpg"
                )
                matcher.visualize(
                    vis_A,
                    vis_B,
                    pts_ref,
                    pts_src,
                    dynamic_vis_file,
                    w0_raw=raw_w_A,
                    w1_raw=raw_w_vis_B,
                )
            except Exception as exc:
                print(f"[Vis Error] {exc}")
                import traceback

                traceback.print_exc()
            print("[Success] Pipeline match stage completed.")
    finally:
        # 唯一 Matcher 清理出口：失败、点数不足、仅生成匹配和正常 Warp 均经过这里。
        release_error = None
        try:
            if matcher is not None:
                matcher.release_gpu_resources()
        except Exception as exc:
            release_error = exc
        finally:
            matcher = None
            gc.collect()
        if release_error is not None:
            raise release_error

    # 释放内存给 Warp；Matcher allocator 已在上面的 finally 中完整清理。
    if not LOW_MEMORY_MODE and isinstance(FULL_IMG_B, np.ndarray):
        print("[Memory] Releasing Image B early...")
        del FULL_IMG_B
        FULL_IMG_B = None
        gc.collect()
    # ========================================================
    # 6. 保存、可视化已完成；下面进入仅匹配或 Warp 分支
    # ========================================================
    if pts_ref is not None and len(pts_ref) > 10:
        if ONLY_GENERATE_MATCHES:
            print(f"\n[Info] ONLY_GENERATE_MATCHES=True. 已成功提取误差文件并保存，跳过后续变形与评估流程。")
        else:
            # ========================================================
            # 7. Warping (Phase 2: Fine Warp)
            # ========================================================
            try:
                print("\n>>> Calling External Warp Module (Fine Registration)...")

                warp_src_path = src_B_used if isinstance(src_B_used, str) else IMG_B_PATH

                ref_input = None
                ref_gt_arg = None
                ref_proj_arg = None

                if not LOW_MEMORY_MODE and FULL_IMG_A is not None:
                    # === RAM 模式 ===
                    print("    [Config] Using RAM Object for Reference.")
                    ref_input = FULL_IMG_A  # 传入 numpy 数组

                    # 必须从之前的 META_A 中提取参数 (META_A = get_meta(IMG_A_PATH))
                    # 或者直接从 gdal 再读一次头文件（开销极小）
                    if META_A[0] is None:
                        # 保底逻辑：如果 META_A 没拿到，现场读一下
                        tmp_gt, tmp_proj = get_meta(IMG_A_PATH)
                        ref_gt_arg = tmp_gt
                        ref_proj_arg = tmp_proj
                    else:
                        ref_gt_arg = META_A[0]
                        ref_proj_arg = META_A[1]
                else:
                    # === DISK 模式 ===
                    print("    [Config] Using File Path for Reference.")
                    ref_input = IMG_A_PATH  # 传入路径字符串
                    # 此时 ref_gt_arg 可以是 None，warper 内部会自己读

                print(f"    Source (Path) : {warp_src_path}")
                print(f"    Ref    (Type) : {type(ref_input)}")

                time_warp_start = time.time()
                # 3. 执行 Warp
                warp_module.main_warp_process(
                    matches_file=MATCHES_FILE,
                    img_src_path=warp_src_path,  # 只能是路径
                    img_ref=ref_input,  # 数组或路径
                    output_path=RESULT_TIF_PATH,
                    target_points=WARP_TARGET_POINTS,
                    # 关键：传入 Ref 的元数据
                    ref_gt=ref_gt_arg,
                    ref_proj=ref_proj_arg,
                    adaptive_sampling=WARP_ADAPTIVE_SAMPLING,
                    warp_method=WARP_METHOD,
                    runtime_config=active_config,
                    runtime_device=runtime_device,
                )
                print_real_tif_stats(RESULT_TIF_PATH)
                time_warp_end = time.time()
                time_warp = time_warp_end - time_warp_start
                print(f"[Timer] -> Warp Stage: {time_warp:.2f} s")

                # ========================================================
                # 8. 统一精度评估与指标输出 (Post-Check & Academic RMSE)
                # ========================================================
                if ENABLE_EVALUATION:
                    metrics = None
                    try:
                        metrics = compute_academic_rmse(
                            pts_ref, pts_src, split_ratio=0.8,
                            seed=int(active_config.get("EVAL_RANDOM_SEED", 42)),
                        )
                    except Exception as e:
                        print(f"[Academic Error] {e}")

                    score_post = None
                    if os.path.exists(RESULT_TIF_PATH):
                        if not LOW_MEMORY_MODE and FULL_IMG_A is not None:
                            B_RES = read_geotiff_standardized(RESULT_TIF_PATH, TYPE_B,
                                                              num_threads=int(IO_WORKERS),
                                                              runtime_config=active_config)
                            score_post = evaluate_registration_quality(
                                "POST-CHECK", FULL_IMG_A, B_RES,
                                src_mov_unwarped=IMG_B_PATH,
                                ref_meta=META_A, mov_meta=get_meta(RESULT_TIF_PATH), unwarped_meta=META_B,
                                **evaluation_options,
                            )
                            del B_RES
                        else:
                            score_post = evaluate_registration_quality(
                                "POST-CHECK", IMG_A_PATH, RESULT_TIF_PATH,
                                src_mov_unwarped=IMG_B_PATH,
                                ref_meta=META_A, mov_meta=get_meta(RESULT_TIF_PATH), unwarped_meta=META_B,
                                **evaluation_options,
                            )

                    print(f"\n=== Summary ===")
                    if score_pre is not None and score_post is not None:
                        print(f"Original Error : {score_pre:.4f} px")
                        print(f"Final Error    : {score_post:.4f} px")
                        print(f"Improvement    : {score_pre - score_post:.4f} px")

                    if metrics is not None:
                        print(f"Control-Field Hold-out RMSE : {metrics['rmse']:.4f} px")
                        print(f"Control-Field Hold-out MAE  : {metrics['mae']:.4f} px")
                        print(f"Control-Field Hold-out MAX  : {metrics['max_err']:.4f} px")

                else:
                    print("[Info] Post-evaluation skipped or result not found.")

                # ========================================================
                # 9. 自动触发 SHP 矢量配准 (Vector Registration)
                # ========================================================
                if SHP_PATH and os.path.exists(SHP_PATH):
                    print("\n========================================================")
                    print(f">>> SHP_PATH detected ({SHP_PATH}), automatically starting vector registration pipeline...")
                    print("========================================================")
                    try:
                        from multi_model_registration.warping import vector as vector_warper

                        vector_reference_records = [
                            (MATCHES_FILE, IMG_A_PATH, src_B_used if isinstance(src_B_used, str) else IMG_B_PATH)
                        ]

                        vector_transform_mode = vector_warper.resolve_vector_transform_mode(
                            WARP_METHOD,
                            active_config.get("VECTOR_TRANSFORM_MODE", "AUTO")
                        )

                        p_shp = Path(SHP_PATH)
                        output_shp_path = os.path.join(OUTPUT_DIR, f"aligned_{p_shp.name}")

                        v_params = vector_warper.compute_global_transformation(
                            WARP_FROM_B_TO_A,
                            vector_reference_records,
                            vector_transform_mode,
                        )

                        if v_params is not None:
                            vector_warper.apply_transformation_to_shp(v_params, SHP_PATH, output_shp_path)
                        else:
                            raise RuntimeError(
                                "Failed to extract reliable global vector transformation parameters"
                            )

                    except ImportError as e:
                        raise RuntimeError(
                            "Raster registration completed, but requested vector registration "
                            f"cannot start because the vector module is unavailable: {e}"
                        ) from e
                    except Exception as e:
                        print(
                            "[Vector Error] Raster output remains valid, but vector output "
                            f"was not published: {e}"
                        )
                        import traceback

                        traceback.print_exc()
                        raise
                else:
                    if SHP_PATH:
                        print(
                            f"\n[Warning] The SHP_PATH specified in the config file does not exist: {SHP_PATH}, skipping vector registration.")
                    else:
                        print("\n[Info] SHP_PATH is empty, skipping vector registration.")

            except Exception as exc:
                print(f"[Pipeline Error] Warp/post-processing stage aborted: {exc}")
                raise
    else:
        print("[Error] Failed or too few matches.")
        pipeline_failure = RuntimeError(
            "Registration failed: insufficient reliable matches"
        )

    if 'FULL_IMG_A' in locals() and isinstance(FULL_IMG_A, np.ndarray): del FULL_IMG_A
    if 'FULL_IMG_B' in locals() and isinstance(FULL_IMG_B, np.ndarray): del FULL_IMG_B
    gc.collect()

    if SAVE_ONLY_ONE:
        cleanup_temp_files(
            OUTPUT_DIR,
            temporary_paths=(
                INTERMEDIATE_TIF_PATH,
                active_config.get("TILE_DEBUG_DIR"),
                os.path.join(OUTPUT_DIR, "batch_debug_check"),
            ),
            keep_paths=(RESULT_TIF_PATH, MATCHES_FILE),
        )

    end_time = time.time()
    total_seconds = end_time - start_time
    m, s = divmod(total_seconds, 60)
    h, m = divmod(m, 60)
    print(f"\n==============================================")
    print(f"  [Final Scale Benchmark Report]  ")
    print(f"  Extract Time : {time_extract:.2f} s")
    print(f"  Filter Time  : {time_filter:.2f} s")
    print(f"  Warp Time    : {time_warp:.2f} s")
    print(f"  Total Time   : {total_seconds:.2f} s ({int(h)}h {int(m)}m {int(s)}s)")
    print(f"==============================================")
    if pipeline_failure is not None:
        raise pipeline_failure
