from __future__ import annotations

import hashlib
import math
from pathlib import Path
from typing import Sequence

import torch
from torch import nn


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


class DINOv3Backbone(nn.Module):
    def __init__(
        self,
        *,
        repo_path: str,
        weight_path: str,
        model_name: str = "dinov3_vitb16",
        pretraining: str = "SAT-493M",
        freeze: str = "all",
        intermediate_layers: Sequence[int] = (-1,),
        output_dim: int = 256,
        normalization: str = "imagenet",
        gradient_checkpointing: bool = False,
        fake_backbone: nn.Module | None = None,
    ) -> None:
        super().__init__()
        self.model_name = model_name
        self.pretraining = pretraining
        self.freeze_state = freeze
        self.intermediate_layers = tuple(int(value) for value in intermediate_layers)
        self.normalization = normalization
        if fake_backbone is not None:
            self.backbone = fake_backbone
            self.weight_sha256 = "fake-test-backbone"
        else:
            repo = Path(repo_path).expanduser().resolve() if repo_path else None
            weights = Path(weight_path).expanduser().resolve() if weight_path else None
            if repo is None or weights is None or not repo.is_dir() or not weights.is_file():
                raise FileNotFoundError(
                    "DINOv3 is enabled but local assets are missing. "
                    f"Required repo={repo or '<not configured>'} and weight={weights or '<not configured>'}; "
                    f"configured model={model_name}, pretraining={pretraining}. No download was attempted."
                )
            self.backbone = torch.hub.load(
                str(repo), model_name, source="local", weights=str(weights), pretrained=True
            )
            self.weight_sha256 = _sha256(weights)
        feature_dim = int(getattr(self.backbone, "embed_dim", output_dim))
        self.projection = nn.Conv2d(feature_dim * len(self.intermediate_layers), output_dim, 1)
        if gradient_checkpointing and hasattr(self.backbone, "set_grad_checkpointing"):
            self.backbone.set_grad_checkpointing(True)
        self._apply_freeze()

    def _apply_freeze(self) -> None:
        if self.freeze_state == "all":
            self.backbone.requires_grad_(False)
            self.backbone.eval()
        elif self.freeze_state == "partial":
            self.backbone.requires_grad_(False)
            blocks = getattr(self.backbone, "blocks", None)
            if blocks is None or len(blocks) == 0:
                raise RuntimeError(
                    "dinov3_freeze=partial requires a local backbone exposing transformer blocks"
                )
            count = max(1, math.ceil(len(blocks) / 4))
            for block in blocks[-count:]:
                block.requires_grad_(True)
            for name in ("norm", "fc_norm"):
                layer = getattr(self.backbone, name, None)
                if layer is not None:
                    layer.requires_grad_(True)
        elif self.freeze_state != "none":
            raise ValueError("dinov3_freeze must be all, partial, or none")

    def train(self, mode: bool = True):
        super().train(mode)
        if self.freeze_state == "all":
            self.backbone.eval()
        return self

    def _tokens(self, image: torch.Tensor):
        if hasattr(self.backbone, "get_intermediate_layers"):
            layers = self.intermediate_layers
            blocks = getattr(self.backbone, "blocks", None)
            if blocks is not None:
                block_count = len(blocks)
                layers = tuple(layer + block_count if layer < 0 else layer for layer in layers)
                if any(layer < 0 or layer >= block_count for layer in layers):
                    raise ValueError(
                        f"DINOv3 intermediate layers {self.intermediate_layers} are outside "
                        f"the valid range for a {block_count}-block backbone"
                    )
            values = self.backbone.get_intermediate_layers(
                image, n=layers, reshape=False, return_class_token=False
            )
            return list(values) if isinstance(values, (tuple, list)) else [values]
        raise RuntimeError(
            f"local DINOv3 model {self.model_name} does not expose get_intermediate_layers"
        )

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        if image.shape[1] != 3:
            raise ValueError("DINOv3 semantic input must have exactly three channels")
        height, width = image.shape[-2:]
        if height % 16 or width % 16:
            raise ValueError("DINOv3 input height and width must be divisible by 16")
        if self.normalization == "imagenet":
            mean = image.new_tensor((0.485, 0.456, 0.406)).view(1, 3, 1, 1)
            std = image.new_tensor((0.229, 0.224, 0.225)).view(1, 3, 1, 1)
            image = (image - mean) / std
        context = torch.no_grad() if self.freeze_state == "all" else torch.enable_grad()
        with context:
            tokens = self._tokens(image)
        maps = []
        for value in tokens:
            if value.ndim != 3 or value.shape[1] != height // 16 * (width // 16):
                raise RuntimeError("DINOv3 patch token count does not match the 1/16 image grid")
            maps.append(
                value.transpose(1, 2).reshape(
                    value.shape[0], value.shape[2], height // 16, width // 16
                )
            )
        return self.projection(torch.cat(maps, 1))
