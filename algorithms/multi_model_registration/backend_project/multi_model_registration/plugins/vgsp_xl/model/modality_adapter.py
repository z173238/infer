from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import nn


MODALITIES = ("optical", "sar", "uav", "unknown")


def modality_name(value: object) -> str:
    name = str(value or "unknown").strip().lower()
    return name if name in MODALITIES else "unknown"


class ModalityAdapter(nn.Module):
    def __init__(self, appearance_dim: int = 64):
        super().__init__()
        self.semantic = nn.ModuleDict(
            {
                name: nn.Sequential(
                    nn.Conv2d(3, 16, 3, padding=1), nn.GELU(), nn.Conv2d(16, 3, 1)
                )
                for name in MODALITIES
            }
        )
        self.appearance = nn.ModuleDict(
            {
                name: nn.Sequential(
                    nn.Conv2d(3, appearance_dim, 5, stride=2, padding=2, bias=False),
                    nn.GroupNorm(1, appearance_dim), nn.GELU()
                )
                for name in MODALITIES
            }
        )

    @staticmethod
    def _rgb(image: torch.Tensor) -> torch.Tensor:
        if image.ndim != 4 or image.shape[1] < 1:
            raise ValueError("adapter input must be non-empty BCHW")
        if image.shape[1] == 1:
            return image.repeat(1, 3, 1, 1)
        if image.shape[1] == 2:
            return torch.cat((image, image.mean(1, keepdim=True)), 1)
        return image[:, :3]

    def _forward_one_modality(self, image: torch.Tensor, name: str):
        rgb = self._rgb(image)
        gray = image if image.shape[1] == 1 else image.mean(1, keepdim=True)
        semantic_rgb = torch.sigmoid(self.semantic[name](rgb) + rgb)
        return {
            "semantic_rgb": semantic_rgb,
            "structure_input": gray,
            "appearance_feature": self.appearance[name](rgb),
        }

    def forward(self, image: torch.Tensor, modality_id: object = "unknown"):
        if not isinstance(modality_id, Sequence) or isinstance(modality_id, (str, bytes)):
            return self._forward_one_modality(image, modality_name(modality_id))
        if len(modality_id) != image.shape[0]:
            raise ValueError(
                f"received {len(modality_id)} modality ids for a batch of {image.shape[0]} images"
            )
        names = [modality_name(value) for value in modality_id]
        grouped = {}
        for name in dict.fromkeys(names):
            indices = [index for index, value in enumerate(names) if value == name]
            index = torch.tensor(indices, device=image.device)
            grouped[name] = (indices, self._forward_one_modality(image.index_select(0, index), name))
        output = {}
        for key in ("semantic_rgb", "structure_input", "appearance_feature"):
            ordered = [None] * image.shape[0]
            for indices, values in grouped.values():
                for index, value in zip(indices, values[key].split(1)):
                    ordered[index] = value
            output[key] = torch.cat([value for value in ordered if value is not None], dim=0)
        return output
