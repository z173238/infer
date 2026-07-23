"""匹配结果压缩与 tile 级精确后处理。

GPU 路径只把逐匹配点数据放入队列，CPU 后处理不再接收完整 tile。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional
import queue

import cv2
import numpy as np
import torch

from multi_model_registration.matching.gpu_features import (
    compute_sampled_framework_confidence,
    sample_image_values,
)
from multi_model_registration.matching.contracts import validate_match_scores


@dataclass
class CompactedTile:
    """单 tile 通过置信度和局部几何筛选后的控制点。"""

    kpts0: np.ndarray
    kpts1: np.ndarray
    ranking_score: np.ndarray
    local_kpts0: np.ndarray
    local_kpts1: np.ndarray
    candidate_inlier_count: int = 0
    candidate_inlier_ratio: float = 0.0
    candidate_median_residual: float = float("inf")
    candidate_spatial_coverage: float = 0.0


class _CompactHostSlot:
    """一组可增长并复用的 typed host buffer。"""

    def __init__(self, pin_memory: bool):
        self.pin_memory = bool(pin_memory)
        self.float_storage = None
        self.meta_storage = None
        self.offset_storage = None

    @staticmethod
    def _capacity(required):
        required = max(1, int(required))
        return 1 << (required - 1).bit_length()

    def _ensure(self, storage, required, dtype):
        if storage is None or storage.numel() < required:
            storage = torch.empty(
                self._capacity(required),
                dtype=dtype,
                device="cpu",
                pin_memory=self.pin_memory,
            )
        return storage

    def views(self, match_count, batch_size):
        float_count = int(match_count) * 8
        meta_count = int(match_count) * 2
        offset_count = int(batch_size) + 1
        self.float_storage = self._ensure(self.float_storage, float_count, torch.float32)
        self.meta_storage = self._ensure(self.meta_storage, meta_count, torch.int32)
        self.offset_storage = self._ensure(self.offset_storage, offset_count, torch.int64)
        return (
            self.float_storage[:float_count].view(match_count, 8),
            self.meta_storage[:meta_count].view(match_count, 2),
            self.offset_storage[:offset_count],
        )


class CompactHostBufferPool:
    """有界 compact host buffer 池；队列满时对 GPU worker 施加自然反压。"""

    def __init__(self, slot_count=3, pin_memory=True):
        self._available = queue.LifoQueue(maxsize=max(1, int(slot_count)))
        for _ in range(self._available.maxsize):
            self._available.put(_CompactHostSlot(pin_memory=pin_memory))

    def acquire(self):
        return self._available.get()

    def release(self, slot):
        self._available.put(slot)


class PendingCompactBatch:
    """等待 typed D2H 完成的紧凑 batch；CPU 首次访问时才同步 CUDA event。"""

    def __init__(
        self,
        packed_float_host,
        packed_meta_host,
        match_offsets_host,
        *,
        ready_event,
        tile_origins,
        tile_valid,
        tile_parent_ids,
        tile_candidate_ids,
        tile_candidate_priors,
        current_bs,
        batch_seq,
        visualization_tiles,
        pool=None,
        slot=None,
    ):
        self.packed_float_host = packed_float_host
        self.packed_meta_host = packed_meta_host
        self.match_offsets_host = match_offsets_host
        self.ready_event = ready_event
        self.tile_origins = np.asarray(tile_origins, dtype=np.int64)
        self.tile_valid = np.asarray(tile_valid, dtype=bool)
        self.tile_parent_ids = np.asarray(tile_parent_ids, dtype=np.int64)
        self.tile_candidate_ids = np.asarray(tile_candidate_ids, dtype=np.int32)
        self.tile_candidate_priors = np.asarray(tile_candidate_priors, dtype=np.float32)
        self.current_bs = int(current_bs)
        self.batch_seq = int(batch_seq)
        self.visualization_tiles = visualization_tiles
        self._pool = pool
        self._slot = slot
        self._data = None

    def materialize(self):
        if self.ready_event is not None:
            self.ready_event.synchronize()
            self.ready_event = None
        if self._data is None:
            packed_float = self.packed_float_host.numpy()
            packed_meta = self.packed_meta_host.numpy()
            self._data = {
                "mkpts0": packed_float[:, 0:2],
                "mkpts1": packed_float[:, 2:4],
                "model_conf": packed_float[:, 4],
                "framework_conf": packed_float[:, 5],
                "sampled_value0": packed_float[:, 6],
                "sampled_value1": packed_float[:, 7],
                "batch_indexes": packed_meta[:, 0],
                "model_conf_valid": packed_meta[:, 1].astype(bool, copy=False),
                "match_offsets": self.match_offsets_host.numpy(),
                "tile_origins": self.tile_origins,
                "tile_valid": self.tile_valid,
                "tile_parent_ids": self.tile_parent_ids,
                "tile_candidate_ids": self.tile_candidate_ids,
                "tile_candidate_priors": self.tile_candidate_priors,
                "current_bs": self.current_bs,
                "batch_seq": self.batch_seq,
                "visualization_tiles": self.visualization_tiles,
            }
        return self

    def __getitem__(self, key):
        self.materialize()
        return self._data[key]

    def get(self, key, default=None):
        self.materialize()
        return self._data.get(key, default)

    def release(self):
        self.materialize()
        slot, self._slot = self._slot, None
        if slot is not None and self._pool is not None:
            self._data = None
            self._pool.release(slot)


def compact_matcher_batch(
    image0: torch.Tensor,
    image1: torch.Tensor,
    predictions: dict,
    tile_origins,
    tile_valid,
    profile,
    *,
    batch_seq: int = 0,
    enable_tile_vis: bool = False,
    save_interval: int = 10,
    feature_chunk_size: int = 4,
    host_buffer_pool: Optional[CompactHostBufferPool] = None,
    original_batch_size: Optional[int] = None,
    valid_global_indices: Optional[torch.Tensor] = None,
    tile_parent_ids=None,
    tile_candidate_ids=None,
    tile_candidate_priors=None,
) -> PendingCompactBatch:
    """在 GPU batch 生命周期结束前生成紧凑的 CPU 结果。

    正常结果不包含完整 tile；开启可视化时最多保留当前 batch 的一张抽样 tile。
    """

    kpts0 = predictions["mkpts0_f"].detach()
    kpts1 = predictions["mkpts1_f"].detach()
    model_conf = predictions["model_conf"].detach().reshape(-1)
    model_conf_valid = predictions["model_conf_valid"].detach().reshape(-1)
    batch_indexes = predictions["batch_indexes"].detach().reshape(-1).to(torch.long)

    if kpts0.shape[0] != batch_indexes.shape[0] or kpts1.shape[0] != batch_indexes.shape[0]:
        raise RuntimeError("matcher keypoints and batch_indexes have inconsistent lengths")

    compact_bs = int(image0.shape[0])
    current_bs = (
        compact_bs if original_batch_size is None else int(original_batch_size)
    )
    if tile_parent_ids is None:
        tile_parent_ids = np.arange(current_bs, dtype=np.int64)
    if tile_candidate_ids is None:
        tile_candidate_ids = np.zeros(current_bs, dtype=np.int32)
    if tile_candidate_priors is None:
        tile_candidate_priors = np.ones(current_bs, dtype=np.float32)
    for name, values in (
        ("tile_parent_ids", tile_parent_ids),
        ("tile_candidate_ids", tile_candidate_ids),
        ("tile_candidate_priors", tile_candidate_priors),
    ):
        if np.asarray(values).reshape(-1).shape[0] != current_bs:
            raise RuntimeError(f"{name} length must match original batch size")
    if valid_global_indices is None:
        valid_global_indices = torch.arange(
            compact_bs, device=batch_indexes.device, dtype=torch.long
        )
    else:
        valid_global_indices = valid_global_indices.reshape(-1).to(
            device=batch_indexes.device, dtype=torch.long
        )
    if valid_global_indices.numel() != compact_bs:
        raise RuntimeError("valid_global_indices length must match compact image batch")
    if valid_global_indices.numel() and (
        int(valid_global_indices.min()) < 0
        or int(valid_global_indices.max()) >= current_bs
    ):
        raise RuntimeError("valid_global_indices contains an index outside original batch")
    if batch_indexes.numel() and (
        int(batch_indexes.min()) < 0 or int(batch_indexes.max()) >= current_bs
    ):
        raise RuntimeError("matcher returned a batch index outside the original batch")

    original_to_compact = torch.full(
        (current_bs,), -1, dtype=torch.long, device=batch_indexes.device
    )
    original_to_compact[valid_global_indices] = torch.arange(
        compact_bs, dtype=torch.long, device=batch_indexes.device
    )
    sampling_batch_indexes = original_to_compact[batch_indexes]
    if sampling_batch_indexes.numel() and bool(torch.any(sampling_batch_indexes < 0)):
        raise RuntimeError("matcher returned a batch index belonging to an invalid tile")

    if str(profile.confidence_policy).lower() == "model_only":
        framework_conf = model_conf.new_zeros(model_conf.shape)
    else:
        framework_conf = compute_sampled_framework_confidence(
            image0,
            image1,
            kpts0,
            kpts1,
            sampling_batch_indexes,
            policy=profile.framework_confidence_policy,
            structure_blur=profile.structure_blur,
            feature_chunk_size=feature_chunk_size,
        )

    sampled0 = sample_image_values(image0, kpts0, sampling_batch_indexes)
    sampled1 = sample_image_values(image1, kpts1, sampling_batch_indexes)

    # 稳定地按 tile 分组。稳定排序保持同一 tile 内模型原始输出顺序，避免
    # 同分控制点在后续 stable sort、NMS 或 RANSAC 中出现非预期次序变化。
    if batch_indexes.numel() <= 1 or bool(
        torch.all(batch_indexes[1:] >= batch_indexes[:-1])
    ):
        order = None
    else:
        order = torch.argsort(batch_indexes, stable=True)

    def reorder(values):
        return values if order is None else values.index_select(0, order)

    kpts0 = reorder(kpts0)
    kpts1 = reorder(kpts1)
    model_conf = reorder(model_conf)
    model_conf_valid = reorder(model_conf_valid)
    framework_conf = reorder(framework_conf)
    sampled0 = reorder(sampled0)
    sampled1 = reorder(sampled1)
    batch_indexes = reorder(batch_indexes)

    counts = torch.bincount(batch_indexes, minlength=current_bs)
    match_offsets = torch.cat((counts.new_zeros(1), counts.cumsum(0)))

    packed_float = torch.cat(
        (
            kpts0.to(torch.float32),
            kpts1.to(torch.float32),
            model_conf.to(torch.float32).view(-1, 1),
            framework_conf.to(torch.float32).view(-1, 1),
            sampled0.to(torch.float32).view(-1, 1),
            sampled1.to(torch.float32).view(-1, 1),
        ),
        dim=1,
    )
    packed_meta = torch.stack(
        (batch_indexes.to(torch.int32), model_conf_valid.to(torch.int32)), dim=1
    )

    pool = host_buffer_pool
    slot = pool.acquire() if pool is not None else _CompactHostSlot(pin_memory=False)
    packed_float_host, packed_meta_host, match_offsets_host = slot.views(
        packed_float.shape[0], current_bs
    )
    async_copy = bool(packed_float.device.type == "cuda" and slot.pin_memory)
    try:
        packed_float_host.copy_(packed_float, non_blocking=async_copy)
        packed_meta_host.copy_(packed_meta, non_blocking=async_copy)
        match_offsets_host.copy_(match_offsets, non_blocking=async_copy)
        if async_copy:
            ready_event = torch.cuda.Event(blocking=False)
            ready_event.record(torch.cuda.current_stream(packed_float.device))
        else:
            ready_event = None
    except Exception:
        if pool is not None:
            pool.release(slot)
        raise

    # 可视化是显式调试功能：按 batch 间隔抽一张，而不是把整批影像塞进队列。
    visualization_tiles = {}
    interval = max(1, int(save_interval))
    if enable_tile_vis and int(batch_seq) % interval == 0 and compact_bs > 0:
        valid_np = np.asarray(tile_valid, dtype=bool)
        candidates = np.flatnonzero(valid_np)
        tile_index = int(candidates[0]) if candidates.size else int(valid_global_indices[0])
        compact_lookup = original_to_compact.new_tensor([tile_index])
        compact_index = int(original_to_compact[compact_lookup].item())
        visualization_tiles = {
            tile_index: (
                image0[compact_index].detach().cpu().numpy(),
                image1[compact_index].detach().cpu().numpy(),
            )
        }
    return PendingCompactBatch(
        packed_float_host,
        packed_meta_host,
        match_offsets_host,
        ready_event=ready_event,
        tile_origins=tile_origins,
        tile_valid=tile_valid,
        tile_parent_ids=tile_parent_ids,
        tile_candidate_ids=tile_candidate_ids,
        tile_candidate_priors=tile_candidate_priors,
        current_bs=current_bs,
        batch_seq=batch_seq,
        visualization_tiles=visualization_tiles,
        pool=pool,
        slot=slot if pool is not None else None,
    )


def compact_single_tile_slice(
    *,
    start,
    end,
    kpts0,
    kpts1,
    model_conf,
    model_conf_valid,
    initial_valid,
    tile_valid,
    x_A,
    y_A,
    x_B,
    y_B,
    current_rf0,
    current_rf1,
    confidence_policy,
    profile,
    enable_vector_consensus,
    framework_conf,
    sampled_value0,
    sampled_value1,
    vector_tolerance=5.0,
    base_factor_B=1.0,
    ransac_lock=None,
    ransac_seed=None,
    tile_size=1,
) -> Optional[CompactedTile]:
    """使用预分组的 ``[start:end]`` 区间处理单个 tile。"""

    initial_valid = np.asarray(initial_valid, dtype=bool).reshape(-1)
    start, end = int(start), int(end)
    if not bool(tile_valid) or start >= end:
        return None
    valid_slice = initial_valid[start:end]
    if not np.any(valid_slice):
        return None

    points0 = np.asarray(kpts0, dtype=np.float32)[start:end][valid_slice]
    points1 = np.asarray(kpts1, dtype=np.float32)[start:end][valid_slice]
    conf = np.asarray(model_conf, dtype=np.float32).reshape(-1)[start:end][valid_slice]
    conf_valid = np.asarray(model_conf_valid, dtype=bool).reshape(-1)[start:end][valid_slice]

    score_precomputed = getattr(confidence_policy, "score_precomputed", None)
    if not callable(score_precomputed):
        raise TypeError(
            f"confidence policy {type(confidence_policy).__name__} must implement "
            "score_precomputed() for compact matcher results"
        )
    scores = validate_match_scores(
        score_precomputed(
            conf,
            conf_valid,
            np.asarray(framework_conf, dtype=np.float32).reshape(-1)[start:end][valid_slice],
            profile,
        ),
        len(conf),
        uses_framework_confidence=confidence_policy.uses_framework_confidence,
    )

    ranking = np.asarray(scores.ranking_score, dtype=np.float32)
    quality_mask = ranking > float(profile.quality_score_threshold)
    if confidence_policy.uses_framework_confidence:
        quality_mask &= (
            np.asarray(scores.framework_conf, dtype=np.float32)
            > float(profile.framework_confidence_threshold)
        )
    if not np.any(quality_mask):
        return None

    points0 = points0[quality_mask]
    points1 = points1[quality_mask]
    ranking = ranking[quality_mask]
    global0 = points0 * float(current_rf0) + np.array([x_A, y_A], dtype=np.float32)
    global1 = points1 * float(current_rf1) + np.array([x_B, y_B], dtype=np.float32)
    geometry_input_count = len(global0)
    local_matrix = None

    if enable_vector_consensus and len(global0) >= 6:
        value0 = np.asarray(sampled_value0).reshape(-1)[start:end][valid_slice][quality_mask]
        value1 = np.asarray(sampled_value1).reshape(-1)[start:end][valid_slice][quality_mask]

        data_valid = (value0 > 0.02) & (value1 > 0.02)
        global0 = global0[data_valid]
        global1 = global1[data_valid]
        ranking = ranking[data_valid]
        points0 = points0[data_valid]
        points1 = points1[data_valid]
        geometry_input_count = len(global0)

        if len(global0) >= 6:
            local_threshold = float(vector_tolerance) * float(base_factor_B)
            def estimate_local_affine():
                if ransac_seed is not None:
                    cv2.setRNGSeed(int(ransac_seed) & 0x7FFFFFFF)
                return cv2.estimateAffine2D(
                    global0,
                    global1,
                    method=cv2.RANSAC,
                    ransacReprojThreshold=local_threshold,
                    maxIters=2000,
                )

            if ransac_lock is None:
                matrix, local_mask = estimate_local_affine()
            else:
                with ransac_lock:
                    matrix, local_mask = estimate_local_affine()
            if local_mask is None:
                return None
            local_matrix = matrix
            local_mask = local_mask.ravel().astype(bool)
            global0 = global0[local_mask]
            global1 = global1[local_mask]
            ranking = ranking[local_mask]
            points0 = points0[local_mask]
            points1 = points1[local_mask]

            if (
                getattr(profile, "enable_local_geom_score", False)
                and matrix is not None
                and len(global0) > 0
            ):
                predicted = cv2.transform(
                    global0.reshape(-1, 1, 2).astype(np.float32),
                    matrix.astype(np.float32),
                ).reshape(-1, 2)
                residual = np.linalg.norm(predicted - global1, axis=1)
                sigma_ratio = float(getattr(profile, "local_geom_score_sigma_ratio", 0.5))
                sigma = max(local_threshold * sigma_ratio, 1e-6)
                ranking = ranking * np.exp(-(residual / sigma) ** 2).astype(np.float32)

    if len(global0) == 0:
        return None

    if local_matrix is not None:
        predicted = cv2.transform(
            global0.reshape(-1, 1, 2).astype(np.float32),
            local_matrix.astype(np.float32),
        ).reshape(-1, 2)
        candidate_residual = np.linalg.norm(predicted - global1, axis=1)
    else:
        displacement = global1 - global0
        median_displacement = np.median(displacement, axis=0, keepdims=True)
        candidate_residual = np.linalg.norm(
            displacement - median_displacement, axis=1
        )

    grid_size = 4
    normalized = np.asarray(points0, dtype=np.float32) / max(float(tile_size), 1.0)
    gx = np.clip((normalized[:, 0] * grid_size).astype(np.int32), 0, grid_size - 1)
    gy = np.clip((normalized[:, 1] * grid_size).astype(np.int32), 0, grid_size - 1)
    spatial_coverage = len(np.unique(gy * grid_size + gx)) / float(grid_size * grid_size)
    inlier_count = int(len(global0))
    inlier_ratio = inlier_count / float(max(1, geometry_input_count))
    return CompactedTile(
        kpts0=global0.astype(np.float64),
        kpts1=global1.astype(np.float64),
        ranking_score=np.asarray(ranking, dtype=np.float32),
        local_kpts0=np.asarray(points0, dtype=np.float32),
        local_kpts1=np.asarray(points1, dtype=np.float32),
        candidate_inlier_count=inlier_count,
        candidate_inlier_ratio=float(inlier_ratio),
        candidate_median_residual=float(np.median(candidate_residual)),
        candidate_spatial_coverage=float(spatial_coverage),
    )


__all__ = [
    "CompactedTile",
    "CompactHostBufferPool",
    "PendingCompactBatch",
    "compact_matcher_batch",
    "compact_single_tile_slice",
]
