import os
import gc
import numpy as np
import cv2
import time
import torch
import queue
import threading
import concurrent.futures
import sys
from tqdm import tqdm
from torch.utils.data import DataLoader
from osgeo import gdal

from multi_model_registration.matching.native_output import _prefer_cusolver_linalg_backend, _NativeWarningSpamFilterBoth
from multi_model_registration.matching.native_spatial_nms import SpatialNMSBackendState
from multi_model_registration.matching.roma_gp_stability import pop_roma_gp_stats
from multi_model_registration.common.device import resolve_runtime_device

from multi_model_registration.common.utils import debug_batch_ordering, visualize_tile_pair
from multi_model_registration.io.data_io import (
    get_robust_stats,
    read_geotiff_dataset_mask,
    read_geotiff_standardized,
)
from multi_model_registration.matching.coarse import run_unified_coarse_registration
from multi_model_registration.io.mask import compute_intersection_mask
from multi_model_registration.io.dataset import TileDataset, global_worker_init_fn
from multi_model_registration.pipeline.logging import HiddenPrints
from multi_model_registration.matching.async_dispatcher import _AsyncMultiGpuDispatcher, _AsyncWorkerFailure
from multi_model_registration.matching.compaction import (
    CompactHostBufferPool,
    compact_matcher_batch,
    compact_single_tile_slice,
)
from multi_model_registration.matching.candidates import (
    SparseAnchorDisplacementField,
    select_candidate_result,
)
from multi_model_registration.matching.filtering import (
    apply_spatial_nms,
    resolve_global_ransac_estimator,
    run_dynamic_topk,
    run_single_global_ransac,
    stable_sort_matches,
)
from multi_model_registration.matching.inputs import (
    empty_matcher_predictions,
    prepare_valid_matcher_batch,
)
from multi_model_registration.matching.backends.base import resolve_profile_path
from multi_model_registration.matching.contracts import (
    MatcherProfile,
    MatcherRuntimeConfig,
    validate_confidence_filter_result,
)
from multi_model_registration.matching.registry import build_adapter, build_backend, build_confidence_policy
from multi_model_registration.common.geospatial import estimate_gsd_m


def _clear_cuda_blas_workspaces():
    """释放 PyTorch 为已退出 Matcher worker 缓存的 BLAS workspace。

    多线程 GEMM workspace 可能只占几十 MiB allocated，却把数 GiB allocator
    segment 钉在 reserved 状态。PyTorch 目前只提供内部清理入口；不存在或后端
    明确未实现时安全跳过，其他异常继续 fail-closed。
    """
    torch_core = getattr(torch, "_C", None)
    clear = getattr(torch_core, "_cuda_clearCublasWorkspaces", None)
    if not callable(clear):
        return False
    try:
        clear()
    except (AttributeError, NotImplementedError):
        return False
    return True


def _empty_match_result(img0_input, src_B_path_for_final_warp, time_extract_start=None, reason=""):
    if reason:
        print(f"[Matcher Warning] No valid matches returned: {reason}")

    extract_duration = 0.0
    if time_extract_start is not None:
        extract_duration = time.time() - time_extract_start

    return None, None, img0_input, src_B_path_for_final_warp, extract_duration, 0.0

class UnifiedMatcher:
    def __init__(self, profile, device, runtime_config, runtime_device=None):
        if not isinstance(profile, MatcherProfile):
            raise TypeError("profile must be a MatcherProfile")
        if not isinstance(runtime_config, MatcherRuntimeConfig):
            raise TypeError("runtime_config must be a MatcherRuntimeConfig")

        # 先建立一个可安全释放的最小对象状态。后续任意 backend/model/adapter/
        # multi-GPU replica 构造失败，都由同一生产释放路径回收已获得的资源。
        self.profile = profile
        self.matcher_runtime = runtime_config
        self.runtime_config = runtime_config.runtime
        self.device = device
        self.runtime_device = runtime_device
        self._runtime_gpu_enabled = False
        self._matcher_gpu_ids = []
        self._baseline_allocated = {}
        self._baseline_reserved = {}
        self._gpu_resources_released = False
        self._model_references_dropped = False
        self._cuda_allocator_purged = False
        self._released_cuda_device_indices = []
        self._active_dispatchers = set()
        self._model_conf_diagnostic_emitted = False
        self._roma_gp_stats_reported = False
        self.backend = None
        self.confidence_policy = None
        self.model = None
        self.async_models = []
        self.async_devices = []
        self._async_available = False

        try:
            self._initialize_runtime(
                profile,
                device,
                runtime_config,
                runtime_device=runtime_device,
            )
        except BaseException as init_error:
            cleanup_error = None
            try:
                self.release_gpu_resources(verbose=False)
            except Exception as exc:
                cleanup_error = exc
            finally:
                gc.collect()
            if cleanup_error is not None:
                raise RuntimeError(
                    "Matcher construction failed and acquired GPU resources "
                    "could not be fully released: "
                    f"{type(cleanup_error).__name__}: {cleanup_error}"
                ) from init_error
            raise

    def _initialize_runtime(
        self,
        profile,
        device,
        runtime_config,
        runtime_device=None,
    ):
        if not isinstance(profile, MatcherProfile):
            raise TypeError("profile must be a MatcherProfile")
        if not isinstance(runtime_config, MatcherRuntimeConfig):
            raise TypeError("runtime_config must be a MatcherRuntimeConfig")
        self.profile = profile
        self.matcher_runtime = runtime_config
        self.runtime_config = runtime_config.runtime
        self.device = device
        self._gpu_resources_released = False
        self._model_references_dropped = False
        self._cuda_allocator_purged = False
        self._released_cuda_device_indices = []
        self._active_dispatchers = set()
        self._model_conf_diagnostic_emitted = False
        self._roma_gp_stats_reported = False
        self.spatial_nms_state = SpatialNMSBackendState(
            self.runtime_config.get("SPATIAL_NMS_BACKEND", "auto"),
            parity_debug=bool(
                self.runtime_config.get("SPATIAL_NMS_PARITY_DEBUG", False)
            ),
        )
        self.backend = build_backend(profile.backend)
        self.confidence_policy = build_confidence_policy(profile.confidence_policy)

        # 必须在任何模型或 adapter 创建前记录显存基线，释放后的验收以此为准。
        self.runtime_device = runtime_device or resolve_runtime_device(
            device_request=device,
            visible_devices=self.runtime_config.get('GPU_VISIBLE_DEVICES'),
            config_gpu_ids=self.runtime_config.get('MATCHER_GPU_IDS'),
            quiet=False,
        )
        self.device = self.runtime_device.torch_device
        self._runtime_gpu_enabled = bool(self.runtime_device.is_gpu)
        self._matcher_gpu_ids = (
            list(self.runtime_device.gpu_ids) if self._runtime_gpu_enabled else []
        )
        self._baseline_allocated = {}
        self._baseline_reserved = {}
        if self._runtime_gpu_enabled and torch.cuda.is_available():
            for gpu_id in self._matcher_gpu_ids:
                with torch.cuda.device(int(gpu_id)):
                    torch.cuda.synchronize()
                    self._baseline_allocated[int(gpu_id)] = int(
                        torch.cuda.memory_allocated(int(gpu_id))
                    )
                    self._baseline_reserved[int(gpu_id)] = int(
                        torch.cuda.memory_reserved(int(gpu_id))
                    )

        print(f"[Matcher Plugin] Profile          : {profile.name}")
        print(f"[Matcher Plugin] Backend          : {type(self.backend).__name__}")
        print(f"[Matcher Plugin] Implementation   : {self.backend.implementation}")
        print(f"[Matcher Plugin] Checkpoint       : {resolve_profile_path(profile.checkpoint)}")
        print(f"[Matcher Plugin] Confidence       : {profile.confidence_policy}")
        print(f"[Matcher Plugin] Model conf mode  : {profile.model_confidence_mode}")
        print(f"[Matcher Plugin] Model normalizer : {profile.model_conf_normalizer}")
        print(f"[Matcher Plugin] Model initial gate: {profile.use_model_conf_initial_filter}")
        print(f"[Matcher Plugin] Framework score  : {profile.framework_confidence_policy}")
        print(f"[Matcher Plugin] Fusion            : {profile.confidence_fusion}")
        print(f"[Matcher Plugin] Model score weight: {profile.model_conf_weight:.2f}")
        print(f"[Matcher Plugin] Model threshold  : {profile.model_conf_threshold:.3f}")
        print(
            "[Matcher Plugin] Framework floor  : "
            f"{profile.framework_confidence_threshold:.3f}"
        )
        print(f"[Matcher Plugin] Quality threshold: {profile.quality_score_threshold:.3f}")
        print(f"[Matcher Plugin] RANSAC floor     : {profile.ransac_score_floor:.3f}")
        print(f"[Matcher Plugin] Local geom score : {profile.enable_local_geom_score}")
        print(f"[Matcher Runtime] Tile size        : {runtime_config.tile_size}")
        print(f"[Matcher Runtime] Batch/GPU        : {runtime_config.batch_size}")
        print("[Matcher Runtime] Result transport : compact match-level payload")

        ransac_mode = str(
            self.runtime_config.get("GLOBAL_RANSAC_MODE", "dynamic_topk")
        ).strip().lower()
        shadow_mode = str(
            self.runtime_config.get("GLOBAL_RANSAC_SHADOW_MODE", "")
        ).strip().lower()
        self.ransac_runtime_metadata = {}
        for mode in dict.fromkeys(filter(None, (ransac_mode, shadow_mode))):
            resolved = resolve_global_ransac_estimator(mode)
            self.ransac_runtime_metadata[mode] = resolved
            method, actual, requested = resolved
            print(
                "[Matcher RANSAC Config] "
                f"mode={mode} | requested={requested} | actual={actual}({method}) | "
                f"OpenCV={cv2.__version__}"
            )

        base_model = self.backend.build_model(profile, runtime_config)
        base_adapter_cpu = build_adapter(profile.adapter, base_model, self.runtime_config)

        # 1. 确保进入 Eval 模式
        base_model.eval()

        # 2. 强制将所有 BatchNorm 层设置为 eval 模式
        for m in base_adapter_cpu.modules():
            if isinstance(m, (torch.nn.BatchNorm2d, torch.nn.BatchNorm1d, torch.nn.LayerNorm)):
                m.eval()

        # ==========================================================
        # 5. 初始化推理后端
        # ==========================================================
        # 可选：
        #   MATCHER_BACKEND = "ASYNC_THREAD"   # 单进程线程级多 GPU 调度，推荐
        #   MATCHER_BACKEND = "DATAPARALLEL"   # 原始 DataParallel 行为
        #   MATCHER_BACKEND = "SINGLE"         # 单卡/CPU
        #
        # 注意：ROCm PyTorch 仍使用 torch.cuda 命名空间，因此这里通过
        # resolve_runtime_device() 统一处理 CUDA / ROCm / CPU。DEVICE="cpu" 时
        # visible_gpu_count 会被强制置零，后续不会创建 async GPU replica。
        _prefer_cusolver_linalg_backend(
            self.runtime_config.get('MATCHER_PREFER_CUSOLVER', True)
        )

        visible_gpu_count = len(self.runtime_device.gpu_ids) if self._runtime_gpu_enabled else 0
        default_backend = "ASYNC_THREAD" if self._runtime_gpu_enabled and visible_gpu_count > 1 else "SINGLE"
        self.matcher_backend = str(
            self.runtime_config.get('MATCHER_BACKEND', default_backend)
        ).upper()
        allowed_matcher_backends = {"AUTO", "SINGLE", "ASYNC_THREAD", "DATAPARALLEL"}
        if self.matcher_backend not in allowed_matcher_backends:
            raise ValueError(
                "MATCHER_BACKEND must be AUTO/SINGLE/ASYNC_THREAD/DATAPARALLEL; "
                f"got {self.matcher_backend!r}"
            )
        if self.matcher_backend == "AUTO":
            self.matcher_backend = default_backend
        if not self._runtime_gpu_enabled:
            self.matcher_backend = "SINGLE"

        self.async_models = []
        self.async_devices = []
        self._async_available = False
        requested_gpu_ids = list(self._matcher_gpu_ids)

        # Async-thread 后端：单进程内为每张 GPU 建立一个常驻模型副本。
        # 这比 sharded 多进程少复制大图 RAM、Python 进程和 IPC 缓存；比 DataParallel 少 scatter/gather barrier。
        if self._runtime_gpu_enabled and self.matcher_backend == "ASYNC_THREAD" and visible_gpu_count > 1 and len(requested_gpu_ids) > 1:
            failed_rank = None
            failed_device = None
            try:
                print(f"[Init] Async-thread multi-GPU backend requested. GPUs: {requested_gpu_ids}")
                for rank, gpu_id in enumerate(requested_gpu_ids):
                    dev = torch.device(f"cuda:{gpu_id}")
                    failed_rank = rank
                    failed_device = dev
                    print(f"[Init]   -> Building in-process model replica rank={rank}, device={dev}")
                    replica = self.backend.clone_for_device(
                        base_adapter_cpu,
                        dev,
                        profile,
                        runtime_config,
                        adapter_factory=lambda model: build_adapter(
                            profile.adapter, model, self.runtime_config
                        ),
                    )
                    self.async_models.append(replica)
                    self.async_devices.append(dev)

                self.model = self.async_models[0]
                self.device = self.async_devices[0]
                self._async_available = True
                print(f"[Init] Async-thread multi-GPU enabled ({len(self.async_devices)} GPUs).")

                gc.collect()
            except Exception as e:
                partial_count = len(self.async_models)
                self.async_models.clear()
                self.async_devices.clear()
                self._async_available = False
                gc.collect()
                for gpu_id in requested_gpu_ids:
                    try:
                        with torch.cuda.device(int(gpu_id)):
                            torch.cuda.empty_cache()
                    except Exception:
                        pass
                raise RuntimeError(
                    "Async-thread backend initialization failed without fallback: "
                    f"rank={failed_rank}, device={failed_device}, "
                    f"released_replicas={partial_count}, cause={e}"
                ) from e

        if not self._async_available:
            self.model = base_adapter_cpu
            if self.matcher_backend == "SINGLE" or visible_gpu_count <= 1:
                print(f"[Init] Single/CPU matcher backend: {self.device}")
                self.model = self.model.to(self.device)
            else:
                if visible_gpu_count > 1:
                    print(f"[Init] Parallel on {visible_gpu_count} GPUs (DataParallel backend).")
                    self.model = torch.nn.DataParallel(self.model)
                self.model = self.model.to(self.device)

    def _report_roma_gp_stats(self):
        if self._roma_gp_stats_reported:
            return
        stats = pop_roma_gp_stats(self.runtime_config)
        if stats is not None:
            print(
                "[ROMA GP Stability Summary] "
                f"solve_success={stats['solve_success']}, "
                f"jitter_retries={stats['jitter_retry_count']}, "
                f"pinv_fallbacks={stats['pinv_fallback_count']}, "
                f"hard_failures={stats['hard_failure_count']}, "
                f"devices={stats['devices']}"
            )
        self._roma_gp_stats_reported = True

    def _matcher_cuda_device_indices(self):
        """返回 Matcher 使用过的 CUDA namespace 设备编号，不触碰 allocator。"""
        if not getattr(self, "_runtime_gpu_enabled", False):
            return []
        indices = list(getattr(self, "_matcher_gpu_ids", []))
        devices = []
        try:
            devices.extend(torch.device(item) for item in getattr(self, "async_devices", []))
        except Exception:
            pass
        try:
            devices.append(torch.device(self.device))
        except Exception:
            pass
        if torch.cuda.is_available():
            for device in devices:
                if device.type == "cuda" and device.index is not None and device.index not in indices:
                    indices.append(device.index)
            if not indices:
                indices = list(range(torch.cuda.device_count()))
        return indices

    @staticmethod
    def _detach_module_model_reference(module):
        """断开 adapter/DataParallel 对底层模型的强引用。"""
        if module is None:
            return
        if isinstance(module, torch.nn.DataParallel):
            wrapped = getattr(module, "module", None)
            UnifiedMatcher._detach_module_model_reference(wrapped)
            module.module = None
            return
        if hasattr(module, "model"):
            nested = getattr(module, "model", None)
            if nested is not module:
                UnifiedMatcher._detach_module_model_reference(nested)
            module.model = None

    def _close_active_dispatchers(self):
        errors = []
        for dispatcher in list(self._active_dispatchers):
            try:
                dispatcher.close()
            except Exception as exc:
                errors.append(exc)
            else:
                self._active_dispatchers.discard(dispatcher)
        if errors:
            raise RuntimeError(
                "Matcher dispatcher cleanup failed before Warp"
            ) from errors[0]

    def drop_model_references(self, verbose=True):
        """停止所有 Matcher worker，并断开模型、adapter 和 backend 强引用。"""
        if getattr(self, "_model_references_dropped", False):
            return
        cleanup_errors = []
        try:
            self._report_roma_gp_stats()
        except Exception as exc:
            cleanup_errors.append(exc)
        try:
            device_indices = self._matcher_cuda_device_indices()
        except Exception as exc:
            cleanup_errors.append(exc)
            device_indices = list(getattr(self, "_matcher_gpu_ids", []))

        if verbose:
            print("[Matcher] Stopping workers and dropping all model references...")

        try:
            self._close_active_dispatchers()
        except Exception as exc:
            cleanup_errors.append(exc)

        # 同步只保证没有未完成 kernel 持有模型；不会清空 PyTorch allocator。
        for dev_id in device_indices:
            try:
                with torch.cuda.device(dev_id):
                    torch.cuda.synchronize()
            except Exception as e:
                cleanup_errors.append(
                    RuntimeError(
                        f"Matcher CUDA synchronize failed on cuda:{dev_id}"
                    )
                )

        # 删除 async replica / DataParallel / single 模型引用。
        for replica in list(getattr(self, "async_models", [])):
            try:
                self._detach_module_model_reference(replica)
            except Exception as exc:
                cleanup_errors.append(exc)
        self.async_models.clear()

        model = getattr(self, "model", None)
        try:
            self._detach_module_model_reference(model)
        except Exception as exc:
            cleanup_errors.append(exc)
        self.model = None
        self.backend = None

        self._async_available = False
        self.async_devices = []
        self._released_cuda_device_indices = device_indices
        gc.collect()
        self._model_references_dropped = not self._active_dispatchers
        if verbose:
            print("[Matcher] Model and adapter references released.")
        if cleanup_errors:
            raise RuntimeError(
                "Matcher model cleanup was incomplete before Warp"
            ) from cleanup_errors[0]

    def purge_cuda_allocator(self, verbose=True):
        """清空 Matcher allocator，并验证 allocated/reserved 都回落到基线。"""
        if getattr(self, "_cuda_allocator_purged", False):
            return
        self.drop_model_references(verbose=False)
        if not getattr(self, "_runtime_gpu_enabled", False):
            self._cuda_allocator_purged = True
            self._gpu_resources_released = True
            return

        device_indices = list(getattr(self, "_released_cuda_device_indices", []))
        leaks = []
        stats = []
        cleanup_errors = []
        blas_workspaces_cleared = False
        try:
            blas_workspaces_cleared = _clear_cuda_blas_workspaces()
        except Exception as exc:
            cleanup_errors.append(
                RuntimeError("Matcher CUDA/ROCm BLAS workspace cleanup failed")
            )
        if torch.cuda.is_available():
            for dev_id in device_indices:
                try:
                    with torch.cuda.device(dev_id):
                        torch.cuda.synchronize()
                        torch.cuda.empty_cache()
                        torch.cuda.synchronize()
                        allocated = int(torch.cuda.memory_allocated(dev_id))
                        reserved = int(torch.cuda.memory_reserved(dev_id))
                        baseline_allocated = int(
                            self._baseline_allocated.get(dev_id, 0)
                        )
                        baseline_reserved = int(
                            self._baseline_reserved.get(dev_id, 0)
                        )
                        stats.append(
                            f"cuda:{dev_id} allocated={allocated} "
                            f"reserved={reserved} "
                            f"(baseline={baseline_allocated}/{baseline_reserved})"
                        )
                        tolerance = 64 * 1024 * 1024
                        if (
                            allocated > baseline_allocated + tolerance
                            or reserved > baseline_reserved + tolerance
                        ):
                            leaks.append(
                                (
                                    dev_id,
                                    baseline_allocated,
                                    baseline_reserved,
                                    allocated,
                                    reserved,
                                )
                            )
                except Exception as e:
                    cleanup_errors.append(
                        RuntimeError(
                            f"Matcher CUDA allocator cleanup failed on cuda:{dev_id}"
                        )
                    )

        if cleanup_errors:
            raise RuntimeError(
                "Matcher CUDA allocator cleanup failed before Warp"
            ) from cleanup_errors[0]
        if leaks:
            details = ", ".join(
                f"cuda:{dev_id} baseline_allocated={baseline_allocated} "
                f"baseline_reserved={baseline_reserved} "
                f"allocated={allocated} reserved={reserved}"
                for (
                    dev_id,
                    baseline_allocated,
                    baseline_reserved,
                    allocated,
                    reserved,
                ) in leaks
            )
            raise RuntimeError(
                "Matcher GPU allocated/reserved memory did not return to "
                "baseline+64MiB before Warp: "
                + details
            )

        self._cuda_allocator_purged = True
        self._gpu_resources_released = True
        if verbose:
            detail = ", ".join(stats) if stats else "no CUDA devices"
            print(
                "[Matcher] CUDA allocator purged and allocated/reserved "
                f"baseline verified: {detail}; "
                f"blas_workspaces_cleared={blas_workspaces_cleared}"
            )

    def release_gpu_resources(self, verbose=True):
        """唯一生产释放路径：停止线程、断开模型、清 allocator、验证显存。"""
        if getattr(self, "_gpu_resources_released", False):
            return
        cleanup_errors = []
        try:
            self.drop_model_references(verbose=verbose)
        except Exception as exc:
            cleanup_errors.append(exc)
        try:
            self.purge_cuda_allocator(verbose=verbose)
        except Exception as exc:
            cleanup_errors.append(exc)
        if cleanup_errors:
            raise RuntimeError(
                "Matcher GPU resources were not fully released before Warp"
            ) from cleanup_errors[0]

    def __del__(self):
        # 异常兜底；主流程必须显式调用 release_gpu_resources 并处理失败。
        try:
            self.release_gpu_resources(verbose=False)
        except Exception:
            pass

    def apply_spatial_nms(self, kpts0, kpts1, scores, img_shape, grid_size=32, max_pts_per_grid=5):
        """使用当前任务独立的 Spatial NMS 后端状态。"""
        return apply_spatial_nms(
            kpts0, kpts1, scores,
            img_shape=img_shape,
            grid_size=grid_size,
            max_pts_per_grid=max_pts_per_grid,
            backend_state=self.spatial_nms_state,
        )

    def _use_async_thread_backend(self):
        return bool(self._async_available and len(self.async_models) > 1)

    def _emit_model_confidence_diagnostic(self, result):
        """在进度条创建前输出一次模型置信度状态，避免日志切断 tqdm。"""
        if self._model_conf_diagnostic_emitted:
            return
        conf_valid = np.asarray(result.get('model_conf_valid', []), dtype=bool)
        if conf_valid.size == 0:
            message = "No matches in the first completed batch; confidence availability is not observable."
        else:
            provided = int(np.count_nonzero(conf_valid))
            if provided == 0:
                state = "absent; framework fallback is active"
            elif provided == conf_valid.size:
                state = "provided for all matches"
            else:
                state = f"partially provided ({provided}/{conf_valid.size})"
            message = f"Model confidence {state}."
        print(f"[Matcher Confidence] {message}")
        self._model_conf_diagnostic_emitted = True

    def _run_async_thread_gpu_loop(self, loader, cpu_task_queue, scale_level):
        """Run inference with in-process async multi-GPU dispatcher (v3 completion-tracked scheduler)."""
        queue_depth = int(self.runtime_config.get('MATCHER_GPU_QUEUE_DEPTH', 1))
        per_gpu_result_depth = int(
            self.runtime_config.get('MATCHER_RAW_POST_QUEUE_DEPTH_PER_GPU', 2)
        )
        result_depth = max(1, per_gpu_result_depth * len(self.async_devices))

        dispatcher = _AsyncMultiGpuDispatcher(
            self.async_models,
            self.async_devices,
            profile=self.profile,
            queue_depth=queue_depth,
            result_queue_depth=result_depth,
            enable_tile_vis=bool(self.runtime_config.get('ENABLE_TILE_VIS', False)),
            save_interval=int(self.runtime_config.get('SAVE_INTERVAL', 10)),
            feature_chunk_size=int(self.runtime_config.get('MATCHER_FEATURE_BATCH_CHUNK', 4)),
            runtime_config=self.runtime_config,
        )
        self._active_dispatchers.add(dispatcher)

        submitted = 0
        completed = 0
        last_heartbeat = time.time()
        total_batches = len(loader) if hasattr(loader, '__len__') else None

        # v3 关键修复：进度条统计“GPU batch 已完成并送入 CPU 后处理队列”，而不是 DataLoader 已提交。
        # 这样不会出现 100% 后仍然长时间刷底层 warning、看起来像卡死的现象。
        # 延迟到首个结果返回后再创建进度条，确保置信度诊断位于进度条之前。
        pbar = None

        def push_to_cpu_post_queue(result):
            """Push GPU result to CPU postprocess queue with heartbeat instead of silent blocking."""
            nonlocal last_heartbeat
            while True:
                try:
                    cpu_task_queue.put(result, timeout=5.0)
                    return
                except queue.Full:
                    now = time.time()
                    if now - last_heartbeat > 15:
                        print(
                            f"[Matcher Async] CPU postprocess queue is full; waiting... "
                            f"submitted={submitted}, completed={completed}, post_q={cpu_task_queue.qsize()}"
                        )
                        last_heartbeat = now

        def drain_available(block=False):
            """Drain dispatcher results into CPU postprocess queue."""
            nonlocal completed, last_heartbeat, pbar
            drained = 0
            while True:
                try:
                    if block:
                        result = dispatcher.get(timeout=5.0)
                    else:
                        result = dispatcher.get_nowait()
                except queue.Empty:
                    now = time.time()
                    if block and now - last_heartbeat > 15:
                        print(f"[Matcher Async] Waiting for GPU results... submitted={submitted}, completed={completed}")
                        last_heartbeat = now
                    break

                if result is None:
                    break
                if isinstance(result, _AsyncWorkerFailure):
                    raise RuntimeError(
                        f"Async GPU worker failed | rank={result.rank}, device={result.device}, "
                        f"batch_seq={result.batch_seq}\n{result.message}"
                    )

                self._emit_model_confidence_diagnostic(result)
                if pbar is None:
                    pbar = tqdm(
                        total=total_batches,
                        desc=f"Level {scale_level}x",
                        unit="batch",
                        mininterval=1.0,
                        file=sys.stdout,
                    )
                push_to_cpu_post_queue(result)
                completed += 1
                drained += 1
                pbar.update(1)

                if block:
                    # block=True 只要求至少拿到一个结果，随后顺手把已完成的全取走。
                    block = False
            return drained

        try:
            for batch in loader:
                # 非阻塞提交；如果共享任务队列满了，先回收结果释放反压。
                while not dispatcher.submit_nowait(submitted, batch):
                    drain_available(block=True)

                submitted += 1
                drain_available(block=False)

            # 等待所有已提交 batch 完成。进度条会在这里继续推进，不会提前显示 100%。
            while completed < submitted:
                drain_available(block=True)
        finally:
            if pbar is not None:
                pbar.close()
            try:
                dispatcher.close()
            finally:
                self._active_dispatchers.discard(dispatcher)
    def get_matches(self, img0_input, type0, img1_input, type1):
        """
        1. 粗配准：使用传入的 img0/img1 (优先用 RAM) 进行计算，但 Warp 使用硬盘原图。
        2. 精配准 (金字塔多尺度集成)：
           - 遍历配置的 PYRAMID_SCALES。
           - 融合所有尺度的特征点。
        3. 返回：返回匹配点和用于最后 Warp 的物理路径 (src_B_used)。
        """

        # 记录原始物理路径 (用于最后一步 Warp)
        path_A_physical = self.runtime_config.require("IMG_A_PATH")
        path_B_physical = self.runtime_config.require("IMG_B_PATH")
        if isinstance(img0_input, str): path_A_physical = img0_input
        if isinstance(img1_input, str): path_B_physical = img1_input

        # 最终用于精匹配的内存对象
        ram_img_A = img0_input  # 假设主程序已经传入了 Array (RAM模式下)
        ram_img_B = None
        ram_mask_A = None
        ram_mask_B = None

        # 最终用于最后 Warp 的路径
        src_B_path_for_final_warp = path_B_physical

        # =========================================================
        # 1. 粗配准阶段
        # =========================================================
        coarse_success = False
        enable_coarse_offset = bool(
            self.runtime_config.get("ENABLE_COARSE_OFFSET", False)
        )
        intermediate_tif_path = self.runtime_config.require("INTERMEDIATE_TIF_PATH")
        if enable_coarse_offset:
            # 传入 img0_input, img1_input (如果是RAM模式，这里就是Array，速度极快)
            # 内部 Warp 会自动使用 path_B_physical
            coarse_success = run_unified_coarse_registration(
                self.model, img0_input, type0, img1_input, type1,
                intermediate_tif_path,
                self.device,
                self.runtime_config.get("COARSE_WARP_METHOD", "AFFINE"),
                img_a_path=path_A_physical,
                img_b_path=path_B_physical,
                runtime_config=self.runtime_config,
                runtime_device=self.runtime_device,
            )

        # =========================================================
        # 2. 准备精配准数据源
        # =========================================================
        if enable_coarse_offset and coarse_success and os.path.exists(intermediate_tif_path):
            print(f"[Matcher] Mode: Refined Matching (Source = Intermediate Result)")

            # === 内存释放逻辑 ===
            # 如果原图 B 在内存中 (RAM 模式)，先将其释放，为加载中间图腾出空间
            if isinstance(img1_input, np.ndarray):
                print(
                    f"[Memory] CRITICAL: Releasing Original Image B ({img1_input.nbytes / 1024 ** 3:.2f} GB)")
                try:
                    # 强制将原数组尺寸缩为 0
                    # refcheck=False 允许在有外部引用(如 main 中的变量)的情况下强行修改
                    img1_input.resize((0, 0), refcheck=False)
                except Exception as e:
                    print(f"[Memory Warning] Could not release memory in-place: {e}")

                # 显式删除局部引用并触发 GC
                del img1_input
                img1_input = None
                gc.collect()
                print(f"[Memory] Original Image B released.")

            if not self.runtime_config.get("LOW_MEMORY_MODE", False):
                # RAM 模式一次性加载中间影像及其独立有效性 mask。后续所有金字塔
                # tile 都从内存读取，既恢复 ec490360 的性能路径，也不会丢失
                # ndarray 无法自行承载的 GDAL internal mask。
                ram_mask_B = read_geotiff_dataset_mask(intermediate_tif_path)
                ram_img_B = read_geotiff_standardized(
                    intermediate_tif_path,
                    type1,
                    num_threads=max(
                        1,
                        int(self.runtime_config.get("IO_WORKERS", 8)) // 2,
                    ),
                    runtime_config=self.runtime_config,
                )
                if ram_img_B is None:
                    raise RuntimeError(
                        "Failed to load coarse intermediate image to RAM"
                    )
                print(
                    "[Matcher] Coarse intermediate data and mask are resident "
                    "in RAM; fine matching will run without TIFF window I/O."
                )
            else:
                # 低内存模式保留路径，由 Python/native loader 按窗口读取数据和 mask。
                ram_img_B = intermediate_tif_path
                fine_source_mode = (
                    "Hybrid Mode"
                    if isinstance(ram_img_A, np.ndarray)
                    else "DISK Mode"
                )
                print(
                    "[Matcher] LOW_MEMORY_MODE=True; coarse intermediate keeps "
                    "its mask-aware DISK source; "
                    f"fine matching will run in {fine_source_mode}."
                )

            # 设置后续 Warp 的源为中间图
            src_B_path_for_final_warp = intermediate_tif_path

        else:
            print(f"[Matcher] Mode: Direct Matching (Source = Original Input)")
            # 直接复用主程序传入的内存数据
            ram_img_B = img1_input
            src_B_path_for_final_warp = path_B_physical

        # =========================================================
        # 2.5 预计算归一化统计值 (针对 DISK 模式的 SAR/RAW 数据)
        # =========================================================
        stats_A = None
        stats_B = None

        # 如果输入是路径（硬盘模式），则需要计算归一化参数
        if isinstance(ram_img_A, str):
            print(f"[Matcher] Calculating Stats for A (Disk Mode: {type0})...")
            # 调用全局辅助函数 get_robust_stats 计算 2%-98% 范围
            mn, mx = get_robust_stats(ram_img_A, type0)
            stats_A = (mn, mx)
            print(f"          Stats A: [{mn:.1f}, {mx:.1f}]")

        # 对于 B 图，情况稍复杂，可能是路径也可能是中间图
        if isinstance(ram_img_B, str):
            # 确定类型：如果是中间图，通常已经被转为单波段灰度或 RGB，按 Gray 处理较安全
            # 如果是原始图，则按 type1 处理
            check_type = type1
            if isinstance(ram_img_B, str) and ram_img_B == intermediate_tif_path:
                check_type = "GRAY"

            print(f"[Matcher] Calculating Stats for B (Disk Mode: {check_type})...")
            mn, mx = get_robust_stats(ram_img_B, check_type)
            stats_B = (mn, mx)
            print(f"          Stats B: [{mn:.1f}, {mx:.1f}]")

        # =========================================================
        # 3. 掩膜计算 (基于像素)
        # =========================================================
        active_mask = None
        if self.runtime_config.get("ENABLE_INTERSECTION_MASK", True):
            # =========================================================
            # 动态判断并打印当前的掩膜运行模式
            # =========================================================
            if isinstance(ram_img_A, np.ndarray) and isinstance(ram_img_B, np.ndarray):
                mask_mode_str = "RAM Mode"
            elif isinstance(ram_img_A, str) and isinstance(ram_img_B, str):
                mask_mode_str = "DISK Mode"
            else:
                mask_mode_str = "Hybrid Mode"

            print(f"[Mask] Calculating Intersection Mask ({mask_mode_str})...")

            # --- 预先获取元数据 (支持 RAM 模式) ---
            # 定义一个简单的获取函数
            def _quick_meta(src_path):
                if os.path.exists(src_path):
                    ds = gdal.Open(src_path)
                    gt, proj = ds.GetGeoTransform(), ds.GetProjection()
                    ds = None
                    return gt, proj
                return None, None

            def _get_real_nodata(path):
                if isinstance(path, str) and os.path.exists(path):
                    ds = gdal.Open(path)
                    val = ds.GetRasterBand(1).GetNoDataValue()
                    ds = None
                    if val is not None:
                        return val
                if self.runtime_config.get("IMPLICIT_ZERO_NODATA", False):
                    return 0
                return None

            # 1. 获取 A 的元数据
            gt_A_arg, proj_A_arg = _quick_meta(path_A_physical)
            real_nodata_A = _get_real_nodata(path_A_physical)

            # 2. 获取 B 的元数据
            # (注意: 必须用 src_B_path_for_final_warp, 它是中间图或原图的物理路径)
            # (因为即使 ram_img_B 是数组，它也是来源于这张图，坐标系一致)
            gt_B_arg, proj_B_arg = _quick_meta(src_B_path_for_final_warp)
            real_nodata_B = _get_real_nodata(src_B_path_for_final_warp)

            # 3. 确定输入源
            # 优先使用内存中的数组 (ram_img_A, ram_img_B)
            # 如果内存里存的是路径字符串，函数内部会自动处理
            input_mask_A = ram_img_A
            input_mask_B = ram_img_B

            # 调用新版函数
            active_mask = compute_intersection_mask(
                input_mask_A, input_mask_B,
                H_matrix=None,
                gt_A=gt_A_arg, proj_A=proj_A_arg, nodata_A=real_nodata_A,  # <--- 修正
                gt_B=gt_B_arg, proj_B=proj_B_arg, nodata_B=real_nodata_B,  # <--- 修正
                source_mask_A=ram_mask_A,
                source_mask_B=ram_mask_B,
                io_workers=int(self.runtime_config.get("IO_WORKERS", 8)),
            )

        # =========================================================
        # 4. 计算基础缩放因子 (混合分辨率对齐)
        # =========================================================
        base_factor_A = 1.0
        base_factor_B = 1.0
        gsd_fail_closed = (
            str(self.runtime_config.get("MATCHER_CRS_POLICY", "transform")).strip().lower()
            == "transform"
        )

        # 统一使用米制 GSD，避免把 EPSG:4326 的角度像元与 UTM 的米像元直接比较。
        def get_pixel_res(p):
            if not isinstance(p, str) or not os.path.exists(p):
                if gsd_fail_closed:
                    raise RuntimeError(
                        "MATCHER_CRS_POLICY='transform' requires an existing physical "
                        f"image path for GSD resolution, got {p!r}"
                    )
                return None
            ds_tmp = None
            try:
                ds_tmp = gdal.Open(p)
                if ds_tmp is None:
                    raise RuntimeError(f"GDAL cannot open {p}")
                gt = ds_tmp.GetGeoTransform()
                if str(self.runtime_config.get('MATCHER_GSD_MODE', 'meters')).lower() == 'pixel':
                    res = abs(gt[1])
                else:
                    res = estimate_gsd_m(
                        gt,
                        ds_tmp.GetProjection(),
                        ds_tmp.RasterXSize,
                        ds_tmp.RasterYSize,
                    )
                if res is None or not np.isfinite(res) or float(res) <= 0.0:
                    raise ValueError(f"invalid GSD resolved from {p}: {res!r}")
                return float(res)
            except Exception as exc:
                if gsd_fail_closed:
                    raise RuntimeError(
                        f"MATCHER_CRS_POLICY='transform' requires a reliable GSD for {p}: {exc}"
                    ) from exc
                return None
            finally:
                ds_tmp = None

        try:
            print("[Matcher Strategy] Checking Resolution Consistency...")

            # 获取 A 和 B 的物理分辨率
            res_A = get_pixel_res(path_A_physical)
            res_B = get_pixel_res(src_B_path_for_final_warp)

            if res_A is not None and res_B is not None:
                unit = "m/px" if str(self.runtime_config.get('MATCHER_GSD_MODE', 'meters')).lower() != 'pixel' else "coord/px"
                print(f"          Resolution A: {res_A:.4f} {unit} | Resolution B: {res_B:.4f} {unit}")

                # 计算分辨率比值
                # 只有当分辨率差异超过 1% 时才进行缩放处理，避免浮点数误差带来的非必要重采样
                if abs(res_A - res_B) / min(res_A, res_B) > 0.01:

                    # 策略：统一对齐到较粗的分辨率 (Target Resolution = Max GSD)
                    # 这样高分辨率的图会被读取更大的窗口 (factor > 1)，然后缩放到 640，
                    # 从而在视觉上与低分辨率图的 640 窗口保持物理视野一致。
                    target_res = max(res_A, res_B)

                    base_factor_A = target_res / res_A
                    base_factor_B = target_res / res_B

                    print(f"          [Diff Detected] Adjusting Base Scale Factors -> A: {base_factor_A:.4f}, B: {base_factor_B:.4f}")
                else:
                    print("          [Aligned] Resolutions match. Base factors set to 1.0")
            else:
                print("          [Warning] Could not retrieve GeoTransform for one or both images. Assuming 1:1 scale.")

        except Exception as e:
            if gsd_fail_closed:
                raise
            print(f"[Matcher Warning] Scale calculation failed: {e}. Defaulting to 1.0")

        # =========================================================
        # 5. Dataset & Loader (支持金字塔多尺度循环)
        # =========================================================
        # TileDataset 现在会接收 (Array, Array) 或者 (Path, Path)
        # 我们的 get_matches 逻辑保证了 ram_img_A/B 优先是 Array
        gt_A_val = None
        gt_B_val = None
        proj_A_val = None
        proj_B_val = None

        try:
            # 读取 A 的 GT
            if os.path.exists(path_A_physical):
                ds_tmp = gdal.Open(path_A_physical)
                gt_A_val = ds_tmp.GetGeoTransform()
                proj_A_val = ds_tmp.GetProjection()
                ds_tmp = None

            # 读取 B 的 GT (注意：必须是 final warp 用的那个源，可能是中间图)
            if os.path.exists(src_B_path_for_final_warp):
                ds_tmp = gdal.Open(src_B_path_for_final_warp)
                gt_B_val = ds_tmp.GetGeoTransform()
                proj_B_val = ds_tmp.GetProjection()
                ds_tmp = None
        except Exception as e:
            print(f"[Matcher Warning] Could not read GeoTransform: {e}")

        # =========================================================
        # 6. 推理 (核心循环：多尺度金字塔)
        # =========================================================
        all_mkpts0, all_mkpts1 = [], []
        all_ranking_scores = []

        # 使用字典规避 Python 多线程中的局部变量作用域问题
        counters = {'processed_count': 0, 'valid_match_count': 0}
        output_dir = self.runtime_config.require("OUTPUT_DIR")
        BATCH_DEBUG_DIR = os.path.join(output_dir, "batch_debug_check")
        time_extract_start = time.time()
        candidate_field = None
        # 金字塔循环
        # 金字塔循环
        # v6: 不再使用 fd 级 stdout/stderr 过滤器，避免破坏 tqdm 进度条。
        # 底层 MAGMA warning 优先通过 torch cuSOLVER 后端规避。
        for scale_level in self.runtime_config.require("FINE_PYRAMID_SCALES"):
            print(f"\n[Matcher Pyramid] Processing Scale Level: {scale_level}x (FOV Multiplier)...")

            current_rf0 = base_factor_A * scale_level
            current_rf1 = base_factor_B * scale_level

            dataset = TileDataset(
                ram_img_A, ram_img_B, self.matcher_runtime.tile_size, mask=active_mask,
                resize_factor0=current_rf0, resize_factor1=current_rf1,
                gt_0=gt_A_val, gt_1=gt_B_val,
                proj_0=proj_A_val, proj_1=proj_B_val,
                norm_stats0=stats_A, norm_stats1=stats_B,
                candidate_field=candidate_field,
                source_mask0=ram_mask_A, source_mask1=ram_mask_B,
                runtime_config=self.runtime_config,
            )

            if self._use_async_thread_backend():
                # Async-thread 模式下，DataLoader 每次只生产“单张 GPU 的 batch”。
                # 多卡并行由调度器把多个 batch 分发到不同 GPU，而不是一次构造 total_bs 大 batch。
                total_bs = int(self.matcher_runtime.batch_size)
                total_bs = max(1, total_bs)
                backend_desc = f"ASYNC_THREAD | {len(self.async_devices)} GPUs x {total_bs} per-GPU batch"
            else:
                # Do not query torch.cuda.device_count() in CPU-forced runs.
                # self.runtime_device is the single source of truth for CUDA / ROCm / CPU.
                runtime_gpu_count = max(1, len(self.runtime_device.gpu_ids)) if self._runtime_gpu_enabled else 0
                total_bs = self.matcher_runtime.batch_size * max(1, runtime_gpu_count)
                backend_desc = f"{runtime_gpu_count} GPUs x {self.matcher_runtime.batch_size} Batch = {total_bs}"

            inference_workers = int(self.runtime_config.get("INFERENCE_WORKERS", 0))
            if inference_workers > 0:
                prefetch_factor = max(
                    1, int(self.runtime_config.get('MATCHER_DATALOADER_PREFETCH_FACTOR', 2))
                )
                loader = DataLoader(dataset, batch_size=total_bs, shuffle=False, num_workers=inference_workers,
                                    pin_memory=bool(self._runtime_gpu_enabled), prefetch_factor=prefetch_factor, persistent_workers=True, drop_last=False,
                                    worker_init_fn=global_worker_init_fn)
            else:
                loader = DataLoader(dataset, batch_size=total_bs, shuffle=False, num_workers=0,
                                    pin_memory=bool(self._runtime_gpu_enabled), prefetch_factor=None, persistent_workers=False, drop_last=False)

            print(f"          > Tiles: {len(dataset)}, ResizeFactors: A={current_rf0:.2f}, B={current_rf1:.2f}")
            print(f"[Matcher] Dataloader: {inference_workers} Threads")
            print(f"[Matcher] Inference Config: {backend_desc}")

            if self.runtime_config.get("ENABLE_TILE_VIS", False):
                print(
                    "[Matcher] Start Inference. Debug tiles saved to: "
                    f"{self.runtime_config.get('TILE_DEBUG_DIR', os.path.join(output_dir, 'tile_debug_images'))}"
                )

            # =========================================================
            # 异步生产者-消费者并发流水线
            # =========================================================
            # 队列只保存逐匹配点紧凑结果，不再携带完整 tile。深度仍保持有界，
            # 防止极端高密度匹配时 CPU 几何后处理落后过多。
            post_depth = max(
                1,
                int(self.runtime_config.get('MATCHER_RAW_POST_QUEUE_DEPTH_PER_GPU', 2))
                * max(1, len(self.async_devices) if self._use_async_thread_backend() else 1),
            )
            cpu_task_queue = queue.Queue(maxsize=post_depth)

            max_cpu_workers = max(
                1, int(self.runtime_config.get('MATCHER_POST_WORKERS', min(16, os.cpu_count() or 8)))
            )
            configured_inflight = int(self.runtime_config.get('MATCHER_POST_MAX_INFLIGHT_TILES', 0) or 0)
            max_inflight_tiles = (
                configured_inflight if configured_inflight > 0 else max_cpu_workers * 4
            )
            inflight_semaphore = threading.Semaphore(max(1, max_inflight_tiles))
            completion_queue = queue.Queue()
            completion_stop = object()
            completed_tiles = []
            post_errors = []
            post_error_lock = threading.Lock()
            cancel_post = threading.Event()
            deterministic_ransac = bool(
                self.runtime_config.get('MATCHER_DETERMINISTIC_LOCAL_RANSAC', False)
            )
            opencv_ransac_lock = threading.Lock() if deterministic_ransac else None

            def record_post_error(error):
                with post_error_lock:
                    if not post_errors:
                        post_errors.append(error)
                cancel_post.set()

            class BatchLease:
                """最后一个 tile Future 完成后归还 compact host buffer。"""

                def __init__(self, task, remaining):
                    self.task = task
                    self.remaining = int(remaining)
                    self.lock = threading.Lock()

                def done(self):
                    release_task = None
                    with self.lock:
                        self.remaining -= 1
                        if self.remaining == 0:
                            release_task, self.task = self.task, None
                    if release_task is not None:
                        release = getattr(release_task, 'release', None)
                        if callable(release):
                            release()

            def collector_thread_func():
                while True:
                    item = completion_queue.get()
                    if item is completion_stop:
                        completion_queue.task_done()
                        break
                    order_key, result, vis_pair, candidate_meta, error = item
                    if error is not None:
                        record_post_error(error)
                    else:
                        completed_tiles.append(
                            (order_key, result, vis_pair, candidate_meta)
                        )
                    completion_queue.task_done()

            def dispatch_thread_func():
                with concurrent.futures.ThreadPoolExecutor(
                    max_workers=max_cpu_workers
                ) as executor:
                    while True:
                        task = cpu_task_queue.get()
                        if task is None:
                            cpu_task_queue.task_done()
                            break
                        lease = None
                        try:
                            materialize = getattr(task, 'materialize', None)
                            if callable(materialize):
                                materialize()
                            if cancel_post.is_set():
                                release = getattr(task, 'release', None)
                                if callable(release):
                                    release()
                                continue

                            kpts0 = task['mkpts0']
                            kpts1 = task['mkpts1']
                            conf = task['model_conf']
                            conf_valid = task['model_conf_valid']
                            framework_conf = task['framework_conf']
                            sampled_value0 = task['sampled_value0']
                            sampled_value1 = task['sampled_value1']
                            match_offsets = task['match_offsets']
                            tile_origins = task['tile_origins']
                            valid_batch_np = task['tile_valid']
                            parent_ids = task['tile_parent_ids']
                            candidate_ids = task['tile_candidate_ids']
                            candidate_priors = task['tile_candidate_priors']
                            current_bs = int(task['current_bs'])
                            batch_seq = int(task.get('batch_seq', 0))
                            visualization_tiles = task.get('visualization_tiles', {})

                            # 初筛始终保持 batch 级作用域，再随稳定分组后的数组切片。
                            initial_valid = validate_confidence_filter_result(
                                self.confidence_policy.initial_filter(
                                    conf, conf_valid, self.profile
                                ),
                                np.asarray(conf_valid).size,
                            )
                            active_tiles = [
                                i for i in range(current_bs)
                                if bool(valid_batch_np[i])
                                and int(match_offsets[i]) < int(match_offsets[i + 1])
                            ]
                            active_set = set(active_tiles)

                            def candidate_meta(i):
                                return {
                                    'parent_id': int(parent_ids[i]),
                                    'candidate_id': int(candidate_ids[i]),
                                    'prior': float(candidate_priors[i]),
                                }

                            for tile_index in range(current_bs):
                                if tile_index not in active_set:
                                    completion_queue.put(
                                        (
                                            (batch_seq, tile_index),
                                            None,
                                            None,
                                            candidate_meta(tile_index),
                                            None,
                                        )
                                    )

                            if not active_tiles:
                                release = getattr(task, 'release', None)
                                if callable(release):
                                    release()
                                continue

                            lease = BatchLease(task, len(active_tiles))
                            submitted_count = 0

                            batch_payload = (
                                match_offsets,
                                tile_origins,
                                kpts0,
                                kpts1,
                                conf,
                                conf_valid,
                                initial_valid,
                                valid_batch_np,
                                framework_conf,
                                sampled_value0,
                                sampled_value1,
                                batch_seq,
                            )

                            def process_single_tile(i, payload=batch_payload):
                                (
                                    offsets,
                                    origins,
                                    batch_kpts0,
                                    batch_kpts1,
                                    batch_conf,
                                    batch_conf_valid,
                                    batch_initial_valid,
                                    batch_tile_valid,
                                    batch_framework_conf,
                                    batch_sampled_value0,
                                    batch_sampled_value1,
                                    stable_batch_seq,
                                ) = payload
                                start = int(offsets[i])
                                end = int(offsets[i + 1])
                                offset = origins[i]
                                return compact_single_tile_slice(
                                    start=start,
                                    end=end,
                                    kpts0=batch_kpts0,
                                    kpts1=batch_kpts1,
                                    model_conf=batch_conf,
                                    model_conf_valid=batch_conf_valid,
                                    initial_valid=batch_initial_valid,
                                    tile_valid=batch_tile_valid[i],
                                    x_A=offset[0],
                                    y_A=offset[1],
                                    x_B=offset[2],
                                    y_B=offset[3],
                                    current_rf0=current_rf0,
                                    current_rf1=current_rf1,
                                    confidence_policy=self.confidence_policy,
                                    profile=self.profile,
                                    enable_vector_consensus=bool(
                                        self.runtime_config.get("ENABLE_VECTOR_CONSENSUS", True)
                                    ),
                                    framework_conf=batch_framework_conf,
                                    sampled_value0=batch_sampled_value0,
                                    sampled_value1=batch_sampled_value1,
                                    vector_tolerance=self.runtime_config.get('VECTOR_TOLERANCE', 5.0),
                                    base_factor_B=base_factor_B,
                                    ransac_lock=opencv_ransac_lock,
                                    ransac_seed=(stable_batch_seq * 1000003 + i),
                                    tile_size=self.matcher_runtime.tile_size,
                                )

                            for tile_index in active_tiles:
                                inflight_semaphore.acquire()
                                try:
                                    future = executor.submit(process_single_tile, tile_index)
                                except BaseException:
                                    inflight_semaphore.release()
                                    # 当前及其后的 tile 没有 Future，立即核销对应 lease；
                                    # 已提交 Future 仍会在 callback 中核销，避免提前复用 buffer。
                                    for _ in range(len(active_tiles) - submitted_count):
                                        lease.done()
                                    raise
                                submitted_count += 1

                                order_key = (batch_seq, tile_index)
                                vis_pair = visualization_tiles.get(tile_index)
                                meta = candidate_meta(tile_index)

                                def on_completed(
                                    done_future,
                                    key=order_key,
                                    vis=vis_pair,
                                    candidate=meta,
                                    batch_lease=lease,
                                ):
                                    try:
                                        result = done_future.result()
                                        error = None
                                    except BaseException as exc:
                                        result = None
                                        error = exc
                                    completion_queue.put(
                                        (key, result, vis, candidate, error)
                                    )
                                    batch_lease.done()
                                    inflight_semaphore.release()

                                future.add_done_callback(on_completed)
                        except BaseException as exc:
                            record_post_error(exc)
                            if lease is None:
                                release = getattr(task, 'release', None)
                                if callable(release):
                                    release()
                        finally:
                            cpu_task_queue.task_done()
                # executor 上下文会等待全部在途 tile；之后 collector 才能安全退出。
                completion_queue.put(completion_stop)

            collector_thread = threading.Thread(
                target=collector_thread_func,
                name=f"MatcherPostCollector-{scale_level}",
                daemon=True,
            )
            dispatch_thread = threading.Thread(
                target=dispatch_thread_func,
                name=f"MatcherPostDispatch-{scale_level}",
                daemon=True,
            )
            collector_thread.start()
            dispatch_thread.start()

            # =========================================================
            # GPU 主循环
            # =========================================================
            start_time = time.time()

            def run_gpu_producer():
                if self._use_async_thread_backend():
                    print(
                        f"[Matcher] Async-thread scheduler active. "
                        f"QueueDepth={self.runtime_config.get('MATCHER_GPU_QUEUE_DEPTH', 1)}, "
                        f"CompactPostQueue={post_depth}, "
                        f"PreferCuSolver={self.runtime_config.get('MATCHER_PREFER_CUSOLVER', True)}"
                    )
                    self._run_async_thread_gpu_loop(loader, cpu_task_queue, scale_level)
                    return

                pbar = None
                compact_host_pool = CompactHostBufferPool(
                    slot_count=max(
                        1, int(self.runtime_config.get('MATCHER_COMPACT_HOST_BUFFERS_PER_GPU', 3))
                    ),
                    pin_memory=bool(self._runtime_gpu_enabled),
                )
                try:
                    for batch_seq, batch in enumerate(loader):
                        (
                            inp0,
                            inp1,
                            x_A_batch,
                            y_A_batch,
                            valid_batch,
                            x_B_batch,
                            y_B_batch,
                            parent_id_batch,
                            candidate_id_batch,
                            candidate_prior_batch,
                        ) = batch
                        current_bs = inp0.size(0)

                        prepared = prepare_valid_matcher_batch(
                            inp0, inp1, valid_batch, self.device
                        )
                        inp0_device, inp1_device = prepared.image0, prepared.image1
                        batch_input = None

                        with torch.inference_mode():
                            if prepared.global_indices.numel() == 0:
                                preds = empty_matcher_predictions(inp0_device)
                            else:
                                batch_input = {
                                    'image0': inp0_device,
                                    'image1': inp1_device,
                                    'global_indices': prepared.global_indices.view(-1, 1),
                                }
                                with HiddenPrints():
                                    preds = self.model(batch_input)
                            tile_origins = torch.stack(
                                (x_A_batch, y_A_batch, x_B_batch, y_B_batch), dim=1
                            ).cpu().numpy()
                            compact_result = compact_matcher_batch(
                                inp0_device,
                                inp1_device,
                                preds,
                                tile_origins,
                                valid_batch.cpu().numpy(),
                                self.profile,
                                batch_seq=batch_seq,
                                enable_tile_vis=bool(
                                    self.runtime_config.get("ENABLE_TILE_VIS", False)
                                ),
                                save_interval=int(
                                    self.runtime_config.get("SAVE_INTERVAL", 10)
                                ),
                                feature_chunk_size=int(
                                    self.runtime_config.get('MATCHER_FEATURE_BATCH_CHUNK', 4)
                                ),
                                host_buffer_pool=compact_host_pool,
                                original_batch_size=prepared.original_batch_size,
                                valid_global_indices=prepared.global_indices,
                                tile_parent_ids=parent_id_batch.cpu().numpy(),
                                tile_candidate_ids=candidate_id_batch.cpu().numpy(),
                                tile_candidate_priors=candidate_prior_batch.cpu().numpy(),
                            )

                        self._emit_model_confidence_diagnostic(compact_result)
                        if pbar is None:
                            pbar = tqdm(
                                total=len(loader),
                                desc=f"Level {scale_level}x",
                                unit="batch",
                                mininterval=1.0,
                            )
                        cpu_task_queue.put(compact_result)
                        pbar.update(1)
                        del preds, batch_input, prepared, inp0_device, inp1_device
                finally:
                    if pbar is not None:
                        pbar.close()

            producer_error = None
            try:
                run_gpu_producer()
            except BaseException as exc:
                producer_error = exc
            finally:
                shutdown_error = None
                try:
                    cpu_task_queue.put(None, timeout=5.0)
                except queue.Full as exc:
                    cancel_post.set()
                    shutdown_error = RuntimeError(
                        "Matcher postprocess queue did not accept shutdown sentinel"
                    )
                    shutdown_error.__cause__ = exc
                dispatch_thread.join(timeout=60.0)
                collector_thread.join(timeout=60.0)
                alive_threads = [
                    thread.name
                    for thread in (dispatch_thread, collector_thread)
                    if thread.is_alive()
                ]
                iterator = getattr(loader, "_iterator", None)
                shutdown_workers = getattr(iterator, "_shutdown_workers", None)
                if callable(shutdown_workers):
                    shutdown_workers()
                if alive_threads:
                    raise RuntimeError(
                        "Matcher postprocess threads failed to stop: "
                        + ", ".join(alive_threads)
                    )
                if shutdown_error is not None:
                    raise shutdown_error

            if producer_error is not None:
                raise producer_error
            if post_errors:
                raise RuntimeError("CPU tile postprocess pipeline failed") from post_errors[0]

            # Future 完成顺序不参与最终拼接；先按任务顺序恢复，再按父 tile
            # 聚合候选。候选可能跨 DataLoader batch，因此不能在 batch 内提前选择。
            completed_tiles.sort(key=lambda item: item[0])
            candidate_groups = {}
            for order_key, result, vis_pair, candidate_meta in completed_tiles:
                parent_id = int(candidate_meta['parent_id'])
                entry = dict(candidate_meta)
                entry.update(order_key=order_key, result=result, vis_pair=vis_pair)
                candidate_groups.setdefault(parent_id, []).append(entry)

            selected_nonbase = 0
            all_candidates_failed = 0
            selected_entries = []
            scale_anchor_points = []
            scale_anchor_residuals = []
            adaptive_candidate_mode = str(
                self.runtime_config.get('MATCHER_B_CANDIDATE_MODE', 'single')
            ).strip().lower() == 'adaptive'
            for parent_id in sorted(candidate_groups):
                entries = candidate_groups[parent_id]
                if adaptive_candidate_mode:
                    selected, _reason = select_candidate_result(
                        entries,
                        min_inliers=int(
                            self.runtime_config.get('MATCHER_B_CANDIDATE_MIN_INLIERS', 6)
                        ),
                        min_inlier_ratio=float(
                            self.runtime_config.get('MATCHER_B_CANDIDATE_MIN_INLIER_RATIO', 0.10)
                        ),
                        min_spatial_coverage=float(
                            self.runtime_config.get(
                                'MATCHER_B_CANDIDATE_MIN_SPATIAL_COVERAGE', 0.01
                            )
                        ),
                    )
                else:
                    # single 没有候选竞争，保持历史语义：局部后处理只要产生结果就参与
                    # 全局聚合，不能套用 adaptive 的 tile 级录取门槛。
                    selected = next(
                        (entry for entry in entries if entry['result'] is not None),
                        None,
                    )
                    _reason = "single" if selected is not None else "all_failed"
                if selected is None:
                    all_candidates_failed += 1
                    selected_entries.append(None)
                    continue
                if int(selected['candidate_id']) != 0:
                    selected_nonbase += 1
                selected_entries.append(selected)

            for selected in selected_entries:
                counters['processed_count'] += 1
                if selected is None:
                    continue
                result = selected['result']
                vis_pair = selected['vis_pair']
                if result is None:
                    continue
                counters['valid_match_count'] += 1
                if vis_pair is not None:
                    try:
                        vis_name = (
                            f"tile_{counters['processed_count']:05d}_scale_{scale_level}_"
                            f"matches_{len(result.local_kpts0)}_filtered.jpg"
                        )
                        visualize_tile_pair(
                            torch.from_numpy(vis_pair[0]),
                            torch.from_numpy(vis_pair[1]),
                            result.local_kpts0,
                            result.local_kpts1,
                            os.path.join(
                                self.runtime_config.get(
                                    "TILE_DEBUG_DIR",
                                    os.path.join(output_dir, "tile_debug_images"),
                                ),
                                vis_name,
                            ),
                        )
                    except Exception:
                        pass
                all_mkpts0.append(result.kpts0)
                all_mkpts1.append(result.kpts1)
                all_ranking_scores.append(result.ranking_score)
                if adaptive_candidate_mode:
                    anchor_step = max(1, int(np.ceil(len(result.kpts0) / 256.0)))
                    anchor_points = result.kpts0[::anchor_step]
                    anchor_targets = result.kpts1[::anchor_step]
                    expected_b = dataset.map_A_pixels_to_B(anchor_points)
                    scale_anchor_points.append(np.median(anchor_points, axis=0))
                    scale_anchor_residuals.append(
                        np.median(anchor_targets - expected_b, axis=0)
                    )

            if any(
                int(entry['candidate_id']) != 0
                for entries in candidate_groups.values()
                for entry in entries
            ):
                print(
                    "[Matcher Candidates] "
                    f"parents={len(candidate_groups)}, selected_nonbase={selected_nonbase}, "
                    f"all_failed={all_candidates_failed}"
                )

            if adaptive_candidate_mode:
                minimum_anchors = max(
                    1, int(self.runtime_config.get('MATCHER_B_CANDIDATE_ANCHOR_MIN', 8))
                )
                if len(scale_anchor_points) >= minimum_anchors:
                    candidate_field = SparseAnchorDisplacementField(
                        scale_anchor_points,
                        scale_anchor_residuals,
                        neighbors=int(
                            self.runtime_config.get('MATCHER_B_CANDIDATE_ANCHOR_NEIGHBORS', 8)
                        ),
                        max_anchors=int(
                            self.runtime_config.get('MATCHER_B_CANDIDATE_ANCHOR_MAX', 2048)
                        ),
                    )
                    print(
                        "[Matcher Candidates] Sparse anchor field updated from "
                        f"{len(scale_anchor_points)} parent tiles for the next scale."
                    )
                else:
                    candidate_field = None
                    print(
                        "[Matcher Candidates] Not enough valid sparse anchors; "
                        "the next scale keeps the original B window only."
                    )

            end_time = time.time()
            total_tiles = int(getattr(dataset, 'parent_tile_count', len(dataset)))
            throughput = total_tiles / (end_time - start_time)
            print(f"          > GPU Extraction & CPU Geometry Filter Throughput: {throughput:.2f} tiles/s")

            # 显式清理 DataLoader 以防内存泄漏
            del loader, dataset
            gc.collect()

        if not all_mkpts0:
            return _empty_match_result(
                img0_input,
                src_B_path_for_final_warp,
                time_extract_start=time_extract_start,
                reason="all pyramid levels produced zero valid control points"
            )

        # 融合所有层级的结果
        pts0 = np.concatenate(all_mkpts0, axis=0)
        pts1 = np.concatenate(all_mkpts1, axis=0)
        scores = np.concatenate(all_ranking_scores, axis=0)

        pts0, pts1, scores = stable_sort_matches(pts0, pts1, scores)

        print(f"[Matcher] Pyramid Aggregation: Total Raw Matches = {len(pts0)}")
        time_extract_end = time.time()
        extract_duration = time_extract_end - time_extract_start
        print(f"\n[Timer] -> Extract Stage: {extract_duration:.2f} s")

        # =========================================================
        # 8. RANSAC 筛选 (Top-K 策略)
        # =========================================================
        print(f"[Matcher] Applying Spatial NMS...")

        # 获取图像尺寸用于网格计算
        # 注意：这里的 pts0 是基于 path_A (Ref) 的坐标，所以用 A 的尺寸
        ref_h, ref_w = 0, 0
        if isinstance(img0_input, np.ndarray):
            ref_h, ref_w = img0_input.shape[:2]
        else:
            ds_tmp = gdal.Open(img0_input)
            ref_w, ref_h = ds_tmp.RasterXSize, ds_tmp.RasterYSize
            ds_tmp = None

        # --- [策略配置] ---
        # GRID_SIZE: 网格大小 (像素)。越小分布越密。
        # MAX_PER_GRID: 每个网格保留点数。
        GRID_SIZE = 100
        MAX_PER_GRID = 3

        # 1. 执行空间均匀化
        pts0_uniform, pts1_uniform, scores_uniform = self.apply_spatial_nms(
            pts0, pts1, scores, (ref_h, ref_w), grid_size=GRID_SIZE, max_pts_per_grid=MAX_PER_GRID
        )

        pts0_uniform, pts1_uniform, scores_uniform = stable_sort_matches(
            pts0_uniform, pts1_uniform, scores_uniform
        )

        print(f"[Matcher] Spatial NMS kept {len(pts0_uniform)} points (Uniformly distributed).")

        # 2. 对均匀化后的点进行 Top-K RANSAC

        # 初始化变量
        pts0_sorted = pts0_uniform  # 已经是排好序的
        pts1_sorted = pts1_uniform
        scores_sorted = scores_uniform

        # 动态计算目标点数 (基于 WARP_TARGET_POINTS)
        target_inliers = int(self.runtime_config.require("MATCH_FILTER_TARGET"))
        if target_inliers <= 0:
            raise ValueError("MATCH_FILTER_TARGET must resolve to a positive integer")

        ransac_thresh = float(self.runtime_config.require("RANSAC_THRESH")) * base_factor_B
        ransac_mode = str(
            self.runtime_config.get('GLOBAL_RANSAC_MODE', 'dynamic_topk')
        ).strip().lower()
        allowed_ransac_modes = {
            'dynamic_topk', 'usac_prosac_single', 'usac_magsac_single'
        }
        if ransac_mode not in allowed_ransac_modes:
            raise ValueError(f"Unknown GLOBAL_RANSAC_MODE: {ransac_mode}")

        def run_single(mode):
            return run_single_global_ransac(
                pts0_sorted,
                pts1_sorted,
                scores_sorted,
                mode=mode,
                ransac_thresh=ransac_thresh,
                score_floor=self.profile.ransac_score_floor,
                image_shape=(ref_h, ref_w),
                min_inliers=int(self.runtime_config.get('GLOBAL_RANSAC_MIN_INLIERS', 4)),
                min_inlier_ratio=float(
                    self.runtime_config.get('GLOBAL_RANSAC_MIN_INLIER_RATIO', 0.01)
                ),
                min_spatial_coverage=float(
                    self.runtime_config.get('GLOBAL_RANSAC_MIN_SPATIAL_COVERAGE', 0.01)
                ),
                resolved_estimator=self.ransac_runtime_metadata[mode],
            )

        if ransac_mode == 'dynamic_topk':
            best_mask, ransac_metrics = run_dynamic_topk(
                pts0_sorted,
                pts1_sorted,
                scores_sorted,
                ransac_thresh=ransac_thresh,
                target_inliers=target_inliers,
                score_floor=self.profile.ransac_score_floor,
                resolved_estimator=self.ransac_runtime_metadata[ransac_mode],
            )
        else:
            best_mask, ransac_metrics = run_single(ransac_mode)
            print(f"[Matcher] Single RANSAC metrics: {ransac_metrics}")

        shadow_mode = str(
            self.runtime_config.get('GLOBAL_RANSAC_SHADOW_MODE', '')
        ).strip().lower()
        if shadow_mode and shadow_mode != ransac_mode:
            if shadow_mode not in {'usac_prosac_single', 'usac_magsac_single'}:
                raise ValueError(f"Unknown GLOBAL_RANSAC_SHADOW_MODE: {shadow_mode}")
            _, shadow_metrics = run_single(shadow_mode)
            print(f"[Matcher RANSAC Shadow] {shadow_metrics}")

        minimum_reliable = max(
            4, int(self.runtime_config.get('GLOBAL_RANSAC_MIN_INLIERS', 4))
        )
        if best_mask is None or int(np.count_nonzero(best_mask)) < minimum_reliable:
            return _empty_match_result(
                img0_input,
                src_B_path_for_final_warp,
                time_extract_start=time_extract_start,
                reason="global RANSAC did not produce enough reliable controls",
            )
        final_pts0 = pts0_uniform[best_mask]
        final_pts1 = pts1_uniform[best_mask]

        print(f"[Matcher] Final Matches: {len(final_pts0)}")

        time_filter_end = time.time()
        filter_duration = time_filter_end - time_extract_end
        print(f"[Timer] -> Filter Stage: {filter_duration:.2f} s\n")
        # 返回：点集，以及用于 Warp 的物理路径
        return final_pts0, final_pts1, img0_input, src_B_path_for_final_warp, extract_duration, filter_duration


    def visualize(self, img0, img1, pts0, pts1, save_path, w0_raw=None, w1_raw=None):
        """
        可视化函数
        支持左右图分辨率不一致、支持传入原始宽度进行精确坐标映射
        """
        print(f"[Vis] Generating visualization with INDEPENDENT scaling...")

        # 1. 设定统一的显示高度 (保证左右图拼在一起高度一致，美观)
        DISPLAY_H = 2160

        h0, w0 = img0.shape[:2]
        h1, w1 = img1.shape[:2]

        # 2. 计算显示缩放比例 (仅用于将图片缩放到 DISPLAY_H)
        scale0_vis = DISPLAY_H / h0
        scale1_vis = DISPLAY_H / h1

        # 3. 生成显示用的图
        # 计算显示宽度
        w0_vis = int(w0 * scale0_vis)
        w1_vis = int(w1 * scale1_vis)

        vis0 = cv2.resize(img0, (w0_vis, DISPLAY_H))
        vis1 = cv2.resize(img1, (w1_vis, DISPLAY_H))

        # 4. 计算坐标点的缩放比例
        # 逻辑：点的显示坐标 = 原始坐标 * (显示宽度 / 原始宽度)
        # 如果没有传入原始宽度 (raw_w)，则默认 img0 就是原图
        real_w0 = w0_raw if w0_raw is not None else w0
        real_w1 = w1_raw if w1_raw is not None else w1

        # 把原图坐标映射到1000高度显示图坐标的系数
        pt_scale0 = w0_vis / real_w0
        pt_scale1 = w1_vis / real_w1

        # 5. 拼接画布
        gap = 20
        vis_final = np.zeros((DISPLAY_H, w0_vis + gap + w1_vis, 3), dtype=np.uint8)

        # 转彩色
        if len(vis0.shape) == 2: vis0 = cv2.cvtColor(vis0, cv2.COLOR_GRAY2BGR)
        if len(vis1.shape) == 2: vis1 = cv2.cvtColor(vis1, cv2.COLOR_GRAY2BGR)

        vis_final[:, :w0_vis] = vis0
        vis_final[:, w0_vis + gap:] = vis1

        # 6. 绘制连线
        offset_x = w0_vis + gap

        # 降采样连线数量，避免太密
        step = max(1, len(pts0) // 200)

        for i in range(0, len(pts0), step):
            # 左图坐标
            x0 = int(pts0[i][0] * pt_scale0)
            y0 = int(pts0[i][1] * pt_scale0)

            # 右图坐标 (使用独立的缩放系数)
            x1 = int(pts1[i][0] * pt_scale1) + offset_x
            y1 = int(pts1[i][1] * pt_scale1)

            # 边界检查
            if not (0 <= x0 < w0_vis and 0 <= y0 < DISPLAY_H): continue
            if not (offset_x <= x1 < vis_final.shape[1] and 0 <= y1 < DISPLAY_H): continue

            cv2.line(vis_final, (x0, y0), (x1, y1), (0, 255, 0), 1, cv2.LINE_AA)
            cv2.circle(vis_final, (x0, y0), 3, (0, 0, 255), -1)
            cv2.circle(vis_final, (x1, y1), 3, (0, 0, 255), -1)

        try:
            cv2.imwrite(save_path, vis_final)
            print(f"[Vis] Visualization saved to {save_path}")
        except Exception as e:
            print(f"[Vis Error] {e}")
