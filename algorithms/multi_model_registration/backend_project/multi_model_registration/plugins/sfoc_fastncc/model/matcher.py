"""Complete GPU SFOC + Fast-NCCSFOC matching backbone."""

from __future__ import annotations

from typing import Dict, List

import torch
import torch.nn as nn

from .fast_detector import detect_block_fast
from .fast_ncc import extract_square_patches, fast_ncc_sfoc_fft
from .feature_extractor import SFOCFeatureExtractor


class SFOCFastNCCMatcher(nn.Module):
    """Paper-style block FAST -> SFOC -> Fast-NCCSFOC matcher.

    The matcher is deliberately weight-free. It can replace the other matching
    profiles in MatchAnything-IR and emits the usual mkpts/mconf/m_bids fields.
    """

    def __init__(
        self,
        *,
        max_points: int = 200,
        fast_threshold: float = 0.03,
        fast_nms_size: int = 3,
        grid_rows: int = 10,
        grid_cols: int = 10,
        points_per_cell: int = 2,
        template_size: int = 80,
        search_radius: int = 40,
        point_chunk: int = 16,
        image_batch_chunk: int = 2,
        detect_on: str = "image0",
        minimum_ncc: float = -1.0,
        use_peak_margin: bool = False,
        peak_margin_weight: float = 0.25,
        absolute_responses: bool = True,
        first_smooth_sigma: float = 1.0,
        second_smooth_sigma: float = 1.5,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        if int(template_size) <= 0:
            raise ValueError("template_size must be positive")
        if int(search_radius) < 0:
            raise ValueError("search_radius must be non-negative")
        if detect_on not in {"image0", "image1"}:
            raise ValueError("detect_on must be 'image0' or 'image1'")
        self.extractor = SFOCFeatureExtractor(
            absolute_responses=absolute_responses,
            first_smooth_sigma=first_smooth_sigma,
            second_smooth_sigma=second_smooth_sigma,
            eps=eps,
        )
        self.max_points = int(max_points)
        self.fast_threshold = float(fast_threshold)
        self.fast_nms_size = int(fast_nms_size)
        self.grid_rows = int(grid_rows)
        self.grid_cols = int(grid_cols)
        self.points_per_cell = int(points_per_cell)
        self.template_size = int(template_size)
        self.search_radius = int(search_radius)
        self.point_chunk = max(1, int(point_chunk))
        self.image_batch_chunk = max(1, int(image_batch_chunk))
        self.detect_on = str(detect_on)
        self.minimum_ncc = float(minimum_ncc)
        self.use_peak_margin = bool(use_peak_margin)
        self.peak_margin_weight = float(peak_margin_weight)
        self.eps = float(eps)

    def _empty(self, reference: torch.Tensor) -> Dict[str, torch.Tensor]:
        return {
            "mkpts0_f": reference.new_empty((0, 2), dtype=torch.float32),
            "mkpts1_f": reference.new_empty((0, 2), dtype=torch.float32),
            "mconf": reference.new_empty((0,), dtype=torch.float32),
            "model_conf_valid": reference.new_empty((0,), dtype=torch.bool),
            "m_bids": reference.new_empty((0,), dtype=torch.long),
        }

    def _match_one_direction(
        self,
        template_feature: torch.Tensor,
        search_feature: torch.Tensor,
        points: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return displacement [N,2] and raw NCC peak for each point."""

        if points.numel() == 0:
            return (
                template_feature.new_empty((0, 2), dtype=torch.float32),
                template_feature.new_empty((0,), dtype=torch.float32),
            )
        displacements: List[torch.Tensor] = []
        peaks: List[torch.Tensor] = []
        for start in range(0, int(points.shape[0]), self.point_chunk):
            chunk_points = points[start:start + self.point_chunk]
            template = extract_square_patches(
                template_feature, chunk_points, self.template_size, extra_radius=0
            )
            search = extract_square_patches(
                search_feature,
                chunk_points,
                self.template_size,
                extra_radius=self.search_radius,
            )
            ncc = fast_ncc_sfoc_fft(search, template, eps=self.eps)
            flat = ncc.flatten(1)
            if flat.shape[1] >= 2:
                top2 = torch.topk(flat, k=2, dim=1, largest=True, sorted=True).values
                best = top2[:, 0]
                second = top2[:, 1]
            else:
                best = flat[:, 0]
                second = flat[:, 0]
            best_index = flat.argmax(dim=1)
            response_width = int(ncc.shape[-1])
            dy = torch.div(best_index, response_width, rounding_mode="floor")
            dx = torch.remainder(best_index, response_width)
            displacement = torch.stack(
                (
                    dx.to(torch.float32) - float(self.search_radius),
                    dy.to(torch.float32) - float(self.search_radius),
                ),
                dim=1,
            )
            if self.use_peak_margin:
                # Optional engineering extension; disabled by default for the paper path.
                margin = (best - second).clamp_min(0.0)
                best = best + self.peak_margin_weight * margin
            displacements.append(displacement)
            peaks.append(best)
        return torch.cat(displacements, dim=0), torch.cat(peaks, dim=0)

    def _match_pair(
        self,
        gray0: torch.Tensor,
        gray1: torch.Tensor,
        feat0: torch.Tensor,
        feat1: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        half = self.template_size // 2
        margin = half + self.search_radius
        detector_input = gray0 if self.detect_on == "image0" else gray1
        points = detect_block_fast(
            detector_input,
            threshold=self.fast_threshold,
            max_points=self.max_points,
            margin=margin,
            grid_rows=self.grid_rows,
            grid_cols=self.grid_cols,
            points_per_cell=self.points_per_cell,
            nms_size=self.fast_nms_size,
        )[0]
        if points.numel() == 0:
            empty_pts = feat0.new_empty((0, 2), dtype=torch.float32)
            return empty_pts, empty_pts.clone(), feat0.new_empty((0,))

        if self.detect_on == "image0":
            displacement, peak = self._match_one_direction(feat0, feat1, points)
            mkpts0 = points.to(torch.float32)
            mkpts1 = mkpts0 + displacement
        else:
            displacement, peak = self._match_one_direction(feat1, feat0, points)
            mkpts1 = points.to(torch.float32)
            mkpts0 = mkpts1 + displacement

        valid = torch.isfinite(peak) & (peak >= self.minimum_ncc)
        mkpts0 = mkpts0[valid]
        mkpts1 = mkpts1[valid]
        peak = peak[valid]
        # Public confidence must be [0,1]. NCC itself is [-1,1].
        confidence = ((peak + 1.0) * 0.5).clamp(0.0, 1.0)
        return mkpts0, mkpts1, confidence

    def forward(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        image0 = batch["image0"]
        image1 = batch["image1"]
        if image0.shape[0] == 0:
            return self._empty(image0)
        if image0.ndim != 4 or image1.ndim != 4:
            raise ValueError("SFOC matcher requires BCHW image tensors")
        if image0.shape[0] != image1.shape[0]:
            raise ValueError("image0/image1 batch sizes differ")
        if image0.shape[-2:] != image1.shape[-2:]:
            raise ValueError("SFOC matcher currently requires equal tile sizes")

        gray0 = self.extractor.to_grayscale(image0).to(torch.float32)
        gray1 = self.extractor.to_grayscale(image1).to(torch.float32)
        all_kpts0: List[torch.Tensor] = []
        all_kpts1: List[torch.Tensor] = []
        all_conf: List[torch.Tensor] = []
        all_bids: List[torch.Tensor] = []
        batch_size = int(image0.shape[0])

        for batch_start in range(0, batch_size, self.image_batch_chunk):
            batch_end = min(batch_size, batch_start + self.image_batch_chunk)
            local0 = gray0[batch_start:batch_end]
            local1 = gray1[batch_start:batch_end]
            stacked = torch.cat((local0, local1), dim=0)
            features = self.extractor(stacked)
            local_count = batch_end - batch_start
            feat0 = features[:local_count]
            feat1 = features[local_count:]

            for local_index in range(local_count):
                mkpts0, mkpts1, confidence = self._match_pair(
                    local0[local_index:local_index + 1],
                    local1[local_index:local_index + 1],
                    feat0[local_index],
                    feat1[local_index],
                )
                if mkpts0.numel() == 0:
                    continue
                all_kpts0.append(mkpts0)
                all_kpts1.append(mkpts1)
                all_conf.append(confidence)
                all_bids.append(
                    torch.full(
                        (mkpts0.shape[0],),
                        batch_start + local_index,
                        dtype=torch.long,
                        device=image0.device,
                    )
                )
            del features, feat0, feat1, stacked

        if not all_kpts0:
            return self._empty(image0)
        confidence = torch.cat(all_conf, dim=0)
        return {
            "mkpts0_f": torch.cat(all_kpts0, dim=0),
            "mkpts1_f": torch.cat(all_kpts1, dim=0),
            "mconf": confidence,
            "model_conf_valid": torch.ones_like(confidence, dtype=torch.bool),
            "m_bids": torch.cat(all_bids, dim=0),
        }
