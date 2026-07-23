from __future__ import annotations

from dataclasses import dataclass
import os
from typing import Any

import torch
from torch import nn
import torch.nn.functional as F

from .coarse_dense_matcher import CoarseDenseMatcher
from .dinov3_backbone import DINOv3Backbone
from .fine_refiner import FineRefiner
from .gated_fpn import GatedFeaturePyramid
from .hybrid_structure import HybridStructureEncoder
from .local_correlation import feature_grid
from .mid_refiner import MidRefiner
from .modality_adapter import ModalityAdapter, modality_name
from .sfoc_local_refiner import full_resolution_sfoc_ncc


@dataclass
class VGSPMatcherXLConfig:
    branch_dim: int = 64
    f4_dim: int = 128
    f8_dim: int = 192
    f16_dim: int = 256
    descriptor_dim: int = 256
    phase_scales: int = 4
    phase_orientations: int = 8
    sfoc_eps: float = 1e-6
    context_type: str = "convnext"
    enable_dinov3: bool = False
    dinov3_repo_path: str = ""
    dinov3_weight_path: str = ""
    dinov3_model_name: str = "dinov3_vitl16"
    dinov3_pretraining: str = "SAT-493M"
    dinov3_freeze: str = "all"
    dinov3_intermediate_layers: tuple[int, ...] = (-1,)
    dinov3_output_dim: int = 256
    dinov3_normalization: str = "imagenet"
    dinov3_gradient_checkpointing: bool = False
    coarse_heads: int = 8
    coarse_blocks: int = 4
    dropout: float = 0.0
    mid_radius: int = 4
    fine_radius: int = 2
    sfoc_radius: int = 2
    local_correlation_chunk_size: int = 2048
    confidence_threshold: float = 0.20
    minimum_confidence_floor: float = 0.05
    target_matches_per_tile: int = 4096
    max_matches_per_tile: int = 7056
    cycle_threshold_px: float = 8.0
    uncertainty_threshold: float = 4.0
    spatial_nms_radius: float = 2.0
    grid_coverage_rows: int = 10
    grid_coverage_cols: int = 10
    grid_min_candidates: int = 4
    grid_max_candidates: int = 128
    fullres_sfoc_top_k: int = 2048
    fullres_sfoc_template_size: int = 9
    fullres_sfoc_radius: int = 4
    fullres_sfoc_chunk_size: int = 128


class VGSPMatcherXLHybrid(nn.Module):
    architecture_name = "vgsp_xl_hybrid"

    def __init__(self, config: VGSPMatcherXLConfig | None = None, *, fake_dinov3: nn.Module | None = None):
        super().__init__()
        self.config = config or VGSPMatcherXLConfig()
        self.adapter0 = ModalityAdapter(self.config.branch_dim)
        self.adapter1 = ModalityAdapter(self.config.branch_dim)
        self.structure = HybridStructureEncoder(
            self.config.branch_dim,
            self.config.f4_dim,
            self.config.f8_dim,
            self.config.f16_dim,
            self.config.phase_scales,
            self.config.phase_orientations,
            self.config.sfoc_eps,
        )
        if self.config.enable_dinov3:
            self.dinov3 = DINOv3Backbone(
                repo_path=self.config.dinov3_repo_path,
                weight_path=self.config.dinov3_weight_path,
                model_name=self.config.dinov3_model_name,
                pretraining=self.config.dinov3_pretraining,
                freeze=self.config.dinov3_freeze,
                intermediate_layers=self.config.dinov3_intermediate_layers,
                output_dim=self.config.dinov3_output_dim,
                normalization=self.config.dinov3_normalization,
                gradient_checkpointing=self.config.dinov3_gradient_checkpointing,
                fake_backbone=fake_dinov3,
            )
            semantic_dim = self.config.dinov3_output_dim
            self.semantic_fallback = None
        else:
            self.dinov3 = None
            semantic_dim = self.config.dinov3_output_dim
            self.semantic_fallback = nn.Sequential(
                nn.Conv2d(3, semantic_dim, 7, stride=4, padding=3),
                nn.GELU(),
                nn.Conv2d(semantic_dim, semantic_dim, 3, stride=4, padding=1),
            )
        self.fpn = GatedFeaturePyramid(
            self.config.f4_dim,
            self.config.f8_dim,
            self.config.f16_dim,
            semantic_dim,
            self.config.descriptor_dim,
            self.config.context_type,
        )
        self.coarse = CoarseDenseMatcher(
            self.config.descriptor_dim,
            self.config.coarse_heads,
            self.config.coarse_blocks,
            self.config.dropout,
        )
        self.mid = MidRefiner(
            self.config.mid_radius, self.config.local_correlation_chunk_size
        )
        self.fine = FineRefiner(
            self.config.fine_radius,
            self.config.sfoc_radius,
            self.config.local_correlation_chunk_size,
        )
        self.confidence = nn.Sequential(
            nn.Conv2d(7, 32, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(32, 1, 1),
        )
        self.last_adaptive_thresholds: list[float] = []

    @staticmethod
    def _batch_modality(batch: dict[str, Any], key: str, env: str) -> object:
        value = batch.get(key)
        if isinstance(value, (list, tuple)):
            return [modality_name(item) for item in value]
        return value or os.environ.get(env, "unknown")

    def _encode(self, image: torch.Tensor, adapter: ModalityAdapter, modality: object):
        adapted = adapter(image, modality)
        structure = self.structure(
            adapted["structure_input"], adapted["appearance_feature"]
        )
        semantic = (
            self.dinov3(adapted["semantic_rgb"])
            if self.dinov3 is not None
            else self.semantic_fallback(adapted["semantic_rgb"])
        )
        pyramid = self.fpn(structure, semantic)
        return adapted, structure, pyramid

    def forward_dense(self, batch: dict[str, Any]) -> dict[str, torch.Tensor]:
        modality0 = self._batch_modality(batch, "modality0", "VGSP_MODALITY0")
        modality1 = self._batch_modality(batch, "modality1", "VGSP_MODALITY1")
        _, structure0, pyramid0 = self._encode(batch["image0"], self.adapter0, modality0)
        _, structure1, pyramid1 = self._encode(batch["image1"], self.adapter1, modality1)
        coarse = self.coarse(
            pyramid0["descriptor16"],
            pyramid1["descriptor16"],
            pyramid0["matchability16"],
            pyramid1["matchability16"],
        )
        mid = self.mid(
            pyramid0["descriptor8"],
            pyramid1["descriptor8"],
            coarse["coarse_flow_01"],
            coarse["coarse_flow_10"],
        )
        fine = self.fine(
            pyramid0["descriptor4"],
            pyramid1["descriptor4"],
            structure0["sfoc4"],
            structure1["sfoc4"],
            mid["mid_flow_01"],
            mid["mid_flow_10"],
        )
        fine_size = fine["fine_flow_01"].shape[-2:]
        coarse_match = F.interpolate(
            coarse["coarse_matchability_01"],
            fine_size,
            mode="bilinear",
            align_corners=False,
        )
        mid_conf = F.interpolate(
            mid["mid_confidence_01"],
            fine_size,
            mode="bilinear",
            align_corners=False,
        )
        confidence_input = torch.cat(
            (
                coarse_match,
                mid_conf,
                fine["fine_peak_probability"],
                F.interpolate(
                    fine["sfoc_peak"],
                    fine_size,
                    mode="bilinear",
                    align_corners=False,
                ),
                torch.exp(-fine["fine_cycle_error"]),
                torch.exp(-fine["fine_uncertainty"]),
                torch.sigmoid(fine["fine_matchability_logit"]),
            ),
            1,
        )
        calibrated = torch.sigmoid(
            self.confidence(confidence_input) + fine["fine_confidence_delta"]
        )
        return {
            **{f"{key}_0": value for key, value in pyramid0.items()},
            **{f"{key}_1": value for key, value in pyramid1.items()},
            **coarse,
            **mid,
            **fine,
            "calibrated_confidence": calibrated,
            "sfoc_full_0": structure0["sfoc_full"],
            "sfoc_full_1": structure1["sfoc_full"],
        }

    def forward_train(self, batch: dict[str, Any]) -> dict[str, torch.Tensor]:
        return self.forward_dense(batch)

    def _select(
        self, confidence: torch.Tensor, valid: torch.Tensor
    ) -> tuple[torch.Tensor, float]:
        """Preserve adaptive-threshold semantics with a single CUDA sync."""
        thresholds = [float(self.config.confidence_threshold)]
        floor = float(self.config.minimum_confidence_floor)
        while thresholds[-1] > floor:
            next_value = max(floor, thresholds[-1] * 0.8)
            if next_value == thresholds[-1]:
                break
            thresholds.append(next_value)

        threshold_tensor = confidence.new_tensor(thresholds).view(-1, 1, 1)
        candidates = valid.unsqueeze(0) & (confidence.unsqueeze(0) >= threshold_tensor)
        counts = candidates.flatten(1).sum(1).cpu().tolist()
        chosen = len(thresholds) - 1
        for index, count in enumerate(counts):
            if int(count) >= self.config.target_matches_per_tile:
                chosen = index
                break
        return candidates[chosen], thresholds[chosen]

    def _spatial_select(
        self,
        points: torch.Tensor,
        confidence: torch.Tensor,
        image_hw: tuple[int, int],
    ) -> torch.Tensor:
        """Exact original selection without thousands of per-point GPU syncs.

        The historical implementation called ``int(cuda_tensor)`` and
        ``cuda_tensor.tolist()`` inside the candidate loop. That serialized the
        CUDA stream for every point and was the dominant utilization problem in
        the previous integration. Here all small selection metadata is copied to
        CPU once, the identical deterministic loop runs there, and only the final
        index vector is returned to the GPU.
        """
        if not len(points):
            return torch.empty(0, dtype=torch.long, device=points.device)
        height, width = image_hw
        rows, cols = self.config.grid_coverage_rows, self.config.grid_coverage_cols
        gx = (points[:, 0] / max(width, 1) * cols).long().clamp(0, cols - 1)
        gy = (points[:, 1] / max(height, 1) * rows).long().clamp(0, rows - 1)
        cell = gy * cols + gx
        order = confidence.argsort(descending=True)
        radius = max(self.config.spatial_nms_radius, 1e-6)

        spatial_keys = torch.floor(points / radius).to(torch.int64).cpu().tolist()
        cell_ids = cell.to(torch.int64).cpu().tolist()
        order_ids = order.to(torch.int64).cpu().tolist()

        selected: list[int] = []
        selected_set: set[int] = set()
        counts = [0] * (rows * cols)
        occupied: set[tuple[int, int]] = set()

        def add(index: int) -> bool:
            key = tuple(spatial_keys[index])
            cell_id = int(cell_ids[index])
            if (
                key in occupied
                or counts[cell_id] >= self.config.grid_max_candidates
            ):
                return False
            occupied.add(key)
            counts[cell_id] += 1
            selected.append(index)
            selected_set.add(index)
            return True

        minimum = min(
            self.config.grid_min_candidates,
            self.config.grid_max_candidates,
        )
        if minimum > 0:
            for index in order_ids:
                if counts[cell_ids[index]] < minimum:
                    add(index)
                    if len(selected) >= self.config.max_matches_per_tile:
                        return torch.tensor(
                            selected, dtype=torch.long, device=points.device
                        )
        for index in order_ids:
            if index in selected_set:
                continue
            add(index)
            if len(selected) >= self.config.max_matches_per_tile:
                break
        return torch.tensor(selected, dtype=torch.long, device=points.device)

    def forward(self, batch: dict[str, Any]) -> dict[str, torch.Tensor]:
        dense = self.forward_dense(batch)
        confidence = dense["calibrated_confidence"]
        flow = dense["fine_flow_01"]
        batch_size, _, height, width = flow.shape
        image_hw = tuple(batch["image0"].shape[-2:])
        cell = flow.new_tensor((image_hw[1] / width, image_hw[0] / height))
        base = feature_grid(batch_size, height, width, flow.device, flow.dtype)
        points0 = base + dense["fine_delta0"].permute(0, 2, 3, 1)
        points1 = base + flow.permute(0, 2, 3, 1)
        uncertainty = torch.exp(dense["fine_log_sigma0"]) + torch.exp(
            dense["fine_log_sigma1"]
        )
        mid_valid = F.interpolate(
            dense["mid_valid_01"].float(),
            (height, width),
            mode="nearest",
        ).bool()
        valid = (
            mid_valid
            & torch.isfinite(flow).all(1, keepdim=True)
            & torch.isfinite(confidence)
            & (
                dense["fine_cycle_error"] * cell.mean()
                <= self.config.cycle_threshold_px
            )
            & (uncertainty <= self.config.uncertainty_threshold)
            & (points1[..., 0].unsqueeze(1) >= 0)
            & (points1[..., 0].unsqueeze(1) <= width - 1)
            & (points1[..., 1].unsqueeze(1) >= 0)
            & (points1[..., 1].unsqueeze(1) <= height - 1)
        )
        anchor_mask = torch.zeros(
            (1, 1, height, width), dtype=torch.bool, device=flow.device
        )
        anchor_mask[..., ::2, ::2] = True
        valid &= anchor_mask

        all0, all1, all_conf, all_batch = [], [], [], []
        self.last_adaptive_thresholds = []
        for index in range(batch_size):
            keep, threshold = self._select(confidence[index, 0], valid[index, 0])
            self.last_adaptive_thresholds.append(float(threshold))
            p0 = points0[index][keep] * cell
            p1 = points1[index][keep] * cell
            score = confidence[index, 0][keep]
            ids = self._spatial_select(p0, score, image_hw)
            if len(ids):
                p0, p1, score = p0[ids], p1[ids], score[ids]
                if self.config.fullres_sfoc_top_k > 0:
                    count = min(self.config.fullres_sfoc_top_k, len(score))
                    top = score.topk(count).indices
                    ncc = full_resolution_sfoc_ncc(
                        dense["sfoc_full_0"][index : index + 1],
                        dense["sfoc_full_1"][index : index + 1],
                        p0[top],
                        p1[top],
                        template_size=self.config.fullres_sfoc_template_size,
                        search_radius=self.config.fullres_sfoc_radius,
                        chunk_size=self.config.fullres_sfoc_chunk_size,
                    )
                    score = score.clone()
                    score[top] = torch.sqrt(
                        score[top]
                        * ((ncc["peak"] + 1.0) * 0.5).clamp(0, 1)
                    )
                    p1 = p1.clone()
                    p1[top] += ncc["offset"]
                    order = score.argsort(descending=True)
                    p0, p1, score = p0[order], p1[order], score[order]
                    refined_valid = (
                        torch.isfinite(p0).all(1)
                        & torch.isfinite(p1).all(1)
                        & torch.isfinite(score)
                        & (p0[:, 0] >= 0)
                        & (p0[:, 0] <= image_hw[1] - 1)
                        & (p0[:, 1] >= 0)
                        & (p0[:, 1] <= image_hw[0] - 1)
                        & (p1[:, 0] >= 0)
                        & (p1[:, 0] <= batch["image1"].shape[-1] - 1)
                        & (p1[:, 1] >= 0)
                        & (p1[:, 1] <= batch["image1"].shape[-2] - 1)
                    )
                    p0, p1, score = (
                        p0[refined_valid],
                        p1[refined_valid],
                        score[refined_valid],
                    )
                if not len(score):
                    continue
                all0.append(p0)
                all1.append(p1)
                all_conf.append(score)
                all_batch.append(
                    torch.full(
                        (len(score),),
                        index,
                        device=flow.device,
                        dtype=torch.long,
                    )
                )
        if not all0:
            empty = flow.new_empty((0, 2))
            conf = flow.new_empty((0,))
            bids = torch.empty(0, device=flow.device, dtype=torch.long)
            return {
                "mkpts0_f": empty,
                "mkpts1_f": empty.clone(),
                "model_conf": conf,
                "model_conf_valid": conf.bool(),
                "batch_indexes": bids,
            }
        return {
            "mkpts0_f": torch.cat(all0),
            "mkpts1_f": torch.cat(all1),
            "model_conf": torch.cat(all_conf),
            "model_conf_valid": torch.ones(
                sum(map(len, all_conf)),
                device=flow.device,
                dtype=torch.bool,
            ),
            "batch_indexes": torch.cat(all_batch),
        }
