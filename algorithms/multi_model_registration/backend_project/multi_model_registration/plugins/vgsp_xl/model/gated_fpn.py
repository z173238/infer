from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F

from .context_blocks import build_context_block


class GatedFusion(nn.Module):
    def __init__(self, structure_dim: int, semantic_dim: int, output_dim: int):
        super().__init__()
        self.structure = nn.Conv2d(structure_dim, output_dim, 1)
        self.semantic = nn.Conv2d(semantic_dim, output_dim, 1)
        self.gate = nn.Sequential(nn.Conv2d(output_dim * 2, output_dim, 1), nn.Sigmoid())

    def forward(self, structure: torch.Tensor, semantic: torch.Tensor) -> torch.Tensor:
        structure = self.structure(structure)
        semantic = self.semantic(semantic)
        gate = self.gate(torch.cat((structure, semantic), 1))
        return structure * (1 - gate) + semantic * gate


class DescriptorLevel(nn.Module):
    def __init__(self, input_dim: int, output_dim: int, context_type: str):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(input_dim, output_dim, 1, bias=False), nn.GroupNorm(1, output_dim),
            nn.GELU(), build_context_block(context_type, output_dim),
        )
        self.matchability = nn.Conv2d(output_dim, 1, 1)

    def forward(self, feature: torch.Tensor):
        descriptor = F.normalize(self.layers(feature), dim=1)
        return descriptor, self.matchability(descriptor)


class GatedFeaturePyramid(nn.Module):
    def __init__(self, f4_dim, f8_dim, f16_dim, semantic_dim, descriptor_dim, context_type="convnext"):
        super().__init__()
        self.fusion16 = GatedFusion(f16_dim, semantic_dim, descriptor_dim)
        self.lateral8 = nn.Conv2d(f8_dim, descriptor_dim, 1)
        self.lateral4 = nn.Conv2d(f4_dim, descriptor_dim, 1)
        self.level16 = DescriptorLevel(descriptor_dim, descriptor_dim, "identity")
        self.level8 = DescriptorLevel(descriptor_dim, descriptor_dim, context_type)
        self.level4 = DescriptorLevel(descriptor_dim, descriptor_dim, context_type)

    def forward(self, features, semantic):
        f16 = self.fusion16(features["F16_structure"], semantic)
        f8 = self.lateral8(features["F8_structure"]) + F.interpolate(
            f16, size=features["F8_structure"].shape[-2:], mode="bilinear", align_corners=False
        )
        f4 = self.lateral4(features["F4_structure"]) + F.interpolate(
            f8, size=features["F4_structure"].shape[-2:], mode="bilinear", align_corners=False
        )
        d16, m16 = self.level16(f16)
        d8, m8 = self.level8(f8)
        d4, m4 = self.level4(f4)
        return {
            "descriptor4": d4, "descriptor8": d8, "descriptor16": d16,
            "matchability4": m4, "matchability8": m8, "matchability16": m16,
        }
