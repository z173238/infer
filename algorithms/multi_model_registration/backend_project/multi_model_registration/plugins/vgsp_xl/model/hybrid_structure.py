from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F

from .features import LearnablePhaseBank, VectorGradientStructure, _group_count
from .context_blocks import ConvNeXtBlock
from .sfoc import SFOCFeatureExtractor


class BranchFusion(nn.Module):
    def __init__(self, branch_dim: int, branches: int = 4):
        super().__init__()
        merged = branch_dim * branches
        self.project = nn.Conv2d(merged, branch_dim, 1, bias=False)
        self.spatial = nn.Sequential(nn.Conv2d(merged, branches, 3, padding=1), nn.Softmax(dim=1))
        self.channel = nn.Sequential(
            nn.AdaptiveAvgPool2d(1), nn.Conv2d(merged, branch_dim, 1), nn.GELU(),
            nn.Conv2d(branch_dim, branch_dim, 1), nn.Sigmoid()
        )
        self.refine = nn.Sequential(
            nn.Conv2d(branch_dim, branch_dim, 3, padding=1, groups=branch_dim, bias=False),
            nn.Conv2d(branch_dim, branch_dim, 1, bias=False),
            nn.GroupNorm(_group_count(branch_dim), branch_dim), nn.GELU()
        )

    def forward(self, features: list[torch.Tensor]) -> torch.Tensor:
        merged = torch.cat(features, 1)
        spatial = self.spatial(merged)
        gated = sum(feature * spatial[:, index:index + 1] for index, feature in enumerate(features))
        projected = self.project(merged)
        return gated + self.refine(projected * self.channel(merged))


class HybridStructureEncoder(nn.Module):
    def __init__(self, branch_dim=64, f4_dim=128, f8_dim=192, f16_dim=256,
                 phase_scales=4, phase_orientations=8, sfoc_eps=1e-6):
        super().__init__()
        self.structure = VectorGradientStructure()
        self.phase = LearnablePhaseBank(phase_scales, phase_orientations)
        self.sfoc = SFOCFeatureExtractor(eps=sfoc_eps, absolute_responses=True)
        phase_channels = phase_orientations * 3
        self.raw = self._project(3, branch_dim)
        self.adapted_raw = nn.Sequential(
            nn.Conv2d(branch_dim, branch_dim, 3, padding=1, bias=False),
            nn.GroupNorm(_group_count(branch_dim), branch_dim), nn.GELU()
        )
        self.structure_project = self._project(8, branch_dim)
        self.phase_project = self._project(phase_channels, branch_dim)
        self.sfoc_project = self._project(9, branch_dim)
        self.fusion = BranchFusion(branch_dim)
        self.f4 = nn.Sequential(
            nn.Conv2d(branch_dim, f4_dim, 3, stride=2, padding=1, bias=False),
            nn.GroupNorm(_group_count(f4_dim), f4_dim), ConvNeXtBlock(f4_dim)
        )
        self.f8 = nn.Sequential(
            nn.Conv2d(f4_dim, f8_dim, 3, stride=2, padding=1, bias=False),
            nn.GroupNorm(_group_count(f8_dim), f8_dim), ConvNeXtBlock(f8_dim)
        )
        self.f16 = nn.Sequential(
            nn.Conv2d(f8_dim, f16_dim, 3, stride=2, padding=1, bias=False),
            nn.GroupNorm(_group_count(f16_dim), f16_dim), ConvNeXtBlock(f16_dim)
        )

    @staticmethod
    def _project(channels: int, output: int) -> nn.Module:
        return nn.Sequential(
            nn.Conv2d(channels, output, 5, stride=2, padding=2, bias=False),
            nn.GroupNorm(_group_count(output), output), nn.GELU()
        )

    def forward(self, image: torch.Tensor, appearance_feature: torch.Tensor | None = None):
        rgb = image.repeat(1, 3, 1, 1) if image.shape[1] == 1 else image[:, :3]
        raw = self.adapted_raw(appearance_feature) if appearance_feature is not None else self.raw(rgb)
        structure = self.structure_project(self.structure(image))
        phase = self.phase_project(self.phase(image))
        sfoc_full = self.sfoc(image, output_dtype=image.dtype)
        sfoc = self.sfoc_project(sfoc_full)
        fused = self.fusion([raw, structure, phase, sfoc])
        f4 = self.f4(fused)
        f8 = self.f8(f4)
        f16 = self.f16(f8)
        return {
            "F4_structure": f4, "F8_structure": f8, "F16_structure": f16,
            "sfoc4": F.avg_pool2d(sfoc_full, 4, stride=4), "sfoc_full": sfoc_full,
        }
