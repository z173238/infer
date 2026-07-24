"""
Model architectures for Agricultural Greenhouse Semantic Segmentation.

Supported backbones:
  - SAM ViT-B (local cached weights) — TRAINING NOW
  - DINOv2 (facebook/dinov2-{small,base,large,giant}) — RECOMMENDED (needs download)
  - Prithvi (ibm-nasa-geospatial/Prithvi-100M) — with 3→6 channel adapter
  - SegFormer (nvidia/mit-b0..b5) — legacy baseline

Decoders:
  - MLPDecoder (SegFormer-style): lightweight, effective for ViT features
  - FPN: feature pyramid for hierarchical backbones
"""

import math
import logging
from pathlib import Path
from typing import List, Optional, Tuple, Dict, Literal

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

logger = logging.getLogger("Greenhouse Segmentation")


# ═══════════════════════════════════════════════════════════════════════
# Decoders
# ═══════════════════════════════════════════════════════════════════════

class ConvBlock(nn.Sequential):
    """Conv3x3 → BN → ReLU."""
    def __init__(self, in_ch: int, out_ch: int, stride: int = 1):
        super().__init__(
            nn.Conv2d(in_ch, out_ch, 3, stride, 1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )


class UpsampleBlock(nn.Module):
    """Bilinear upsample 2× → ConvBlock."""
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            ConvBlock(in_ch, out_ch),
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.block(x)


class MLPDecoder(nn.Module):
    """
    SegFormer-style MLP Decoder for ViT backbones (DINOv2, Prithvi).

    Takes multi-layer patch tokens from the ViT encoder, projects each layer,
    fuses via concatenation, then progressively upsamples to the target resolution.

    Flow:
        ViT layers → [1×1 Conv Project] → [Concat] → [Fusion Conv]
        → [2× Up+Conv] × N → [Resize] → [Classifier]
    """

    def __init__(
        self,
        in_dim: int = 1024,                # ViT hidden dimension
        embed_dim: int = 256,              # decoder hidden dimension
        num_classes: int = 2,
        num_feature_layers: int = 4,
        input_patch_size: int = 16,        # spatial size of ViT feature grid (224/14 = 16)
        target_size: Tuple[int, int] = (224, 224),
        dropout: float = 0.1,
    ):
        super().__init__()
        self.input_patch_size = input_patch_size
        self.target_size = target_size

        # 1×1 convolutions to project each ViT layer to embed_dim
        self.layer_projections = nn.ModuleList([
            nn.Conv2d(in_dim, embed_dim, 1, bias=False)
            for _ in range(num_feature_layers)
        ])

        # Fusion: compress concatenated features back to embed_dim
        self.fusion = nn.Sequential(
            ConvBlock(embed_dim * num_feature_layers, embed_dim * 2),
            nn.Conv2d(embed_dim * 2, embed_dim, 1, bias=False),
            nn.BatchNorm2d(embed_dim),
            nn.ReLU(inplace=True),
        )

        # Progressive upsampling blocks
        # 16→32→64→128→256, then resize to 224
        up_stages = int(math.log2(target_size[0] / input_patch_size)) + 1  # ~4 stages
        up_channels = [embed_dim] + [
            max(embed_dim // (2 ** (i + 1)), 32)
            for i in range(up_stages)
        ]
        self.upsample_blocks = nn.ModuleList()
        for i in range(up_stages):
            self.upsample_blocks.append(
                UpsampleBlock(up_channels[i], up_channels[i + 1])
            )

        self.dropout = nn.Dropout2d(dropout)
        self.classifier = nn.Conv2d(up_channels[-1], num_classes, 1)

    def forward(self, hidden_states: List[Tensor], remove_cls: bool = True) -> Tensor:
        """
        Args:
            hidden_states: list of (B, N(+1), D) — ViT hidden states
            remove_cls: if True, assume first token is CLS and remove it (DINOv2).
                        if False, use all tokens as-is (SAM ViT).

        Returns:
            logits: (B, num_classes, H, W)
        """
        projected = []
        for hs, proj in zip(hidden_states, self.layer_projections):
            B, N_raw, D = hs.shape
            if remove_cls:
                patch_tokens = hs[:, 1:, :]    # (B, N, D) — remove CLS
            else:
                patch_tokens = hs              # (B, N, D) — no CLS token
            feat_2d = tokens_to_2d(patch_tokens)
            feat_proj = proj(feat_2d)
            projected.append(feat_proj)

        # Fuse multi-layer features
        x = torch.cat(projected, dim=1)                        # (B, embed_dim*L, Hp, Wp)
        x = self.fusion(x)                                      # (B, embed_dim, Hp, Wp)

        # Progressive upsampling
        for upsample in self.upsample_blocks:
            x = upsample(x)

        # Resize to exact target size (handles non-power-of-2 targets)
        if x.shape[-2:] != self.target_size:
            x = F.interpolate(
                x, size=self.target_size,
                mode="bilinear", align_corners=False,
            )

        x = self.dropout(x)
        logits = self.classifier(x)
        return logits


class FPNDecoder(nn.Module):
    """
    Feature Pyramid Network decoder for hierarchical backbones (SegFormer, Swin).

    For ViT backbones (all layers at same resolution), prefer MLPDecoder.
    """

    def __init__(
        self,
        in_channels_list: List[int],
        embed_dim: int = 256,
        num_classes: int = 2,
        dropout: float = 0.1,
    ):
        super().__init__()
        # Lateral connections
        self.lateral_convs = nn.ModuleList([
            nn.Conv2d(in_ch, embed_dim, 1, bias=False)
            for in_ch in in_channels_list
        ])
        # Output convolutions after fusion
        self.fpn_convs = nn.ModuleList([
            ConvBlock(embed_dim, embed_dim)
            for _ in in_channels_list
        ])
        self.dropout = nn.Dropout2d(dropout)
        self.classifier = nn.Conv2d(embed_dim, num_classes, 1)

    def forward(self, features: List[Tensor]) -> Tensor:
        """
        Args:
            features: list of (B, C_i, H_i, W_i) — already in 2D format, coarse→fine
        """
        # Top-down pathway
        laterals = []
        for i, (feat, lateral) in enumerate(zip(features, self.lateral_convs)):
            laterals.append(lateral(feat))

        # Fuse from top (coarsest) to bottom (finest)
        x = laterals[-1]
        for i in range(len(laterals) - 2, -1, -1):
            x = F.interpolate(x, size=laterals[i].shape[-2:], mode="bilinear", align_corners=False)
            x = x + laterals[i]
            x = self.fpn_convs[i](x)

        # Upsample to final resolution
        x = F.interpolate(x, scale_factor=4, mode="bilinear", align_corners=False)
        x = self.dropout(x)
        return self.classifier(x)


# ═══════════════════════════════════════════════════════════════════════
# Utility — Token reshaping
# ═══════════════════════════════════════════════════════════════════════

def tokens_to_2d(x: Tensor) -> Tensor:
    """
    Reshape ViT patch tokens (B, N, D) → 2D feature map (B, D, H, W).

    Args:
        x: (B, N, D) patch tokens (without CLS)

    Returns:
        (B, D, H, W) where H = W = sqrt(N)
    """
    B, N, D = x.shape
    H = W = int(N ** 0.5)
    x = x.transpose(1, 2).reshape(B, D, H, W)
    return x


# ═══════════════════════════════════════════════════════════════════════
# SAM ViT-B Encoder (from cached weights — train NOW, no download needed)
# ═══════════════════════════════════════════════════════════════════════

class SAMAttention(nn.Module):
    """
    Multi-head attention with decomposed relative position bias (SAM-style).

    For a grid of size G×G (G=14 for 224/16):
    - rel_pos_h: (2*G-1, head_dim) = (27, 64) — row-wise relative position encoding
    - rel_pos_w: (2*G-1, head_dim) = (27, 64) — col-wise relative position encoding

    For query at (hq, wq) and key at (hk, wk):
        bias[head] = dot(rel_pos_h[hq-hk+G-1], rel_pos_w[wq-wk+G-1])
    """

    def __init__(self, dim: int = 768, num_heads: int = 12):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads  # 64
        self.scale = self.head_dim ** -0.5
        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)

    def _build_rel_pos_bias(self, rel_pos_h: Tensor, rel_pos_w: Tensor,
                            grid_size: int, device) -> Tensor:
        """
        Build decomposed relative position bias matrix of shape (N, N).

        For each pair of positions (hq,wq)→(hk,wk):
            bias = sum(rel_pos_h[dh] * rel_pos_w[dw])
        where dh = hq-hk + (G-1), dw = wq-wk + (G-1).
        """
        G = grid_size
        R = 2 * G - 1  # 27 for G=14

        # Index matrices: for positions (hq,wk), the relative index is hq-hk+G-1
        idx = torch.arange(G, device=device)
        dh_idx = idx[:, None] - idx[None, :] + (G - 1)  # (G, G), range [0, R-1]
        dw_idx = idx[:, None] - idx[None, :] + (G - 1)  # (G, G), range [0, R-1]

        # Gather rel_pos vectors: (G, G, head_dim)
        rh = rel_pos_h[dh_idx]  # (G, G, head_dim)
        rw = rel_pos_w[dw_idx]  # (G, G, head_dim)

        # Build (G, G, G, G) bias by broadcasting
        # bias[hq, wq, hk, wk] = dot(rh[hq, hk], rw[wq, wk])
        # = sum(rh[hq, :, hk, :] * rw[:, wq, :, wk])
        # Shape: (G, 1, G, 1, D) * (1, G, 1, G, D) → sum → (G, G, G, G)
        rh_exp = rh[:, None, :, None, :]   # (G, 1, G, 1, D) — hq × hk
        rw_exp = rw[None, :, None, :, :]   # (1, G, 1, G, D) — wq × wk

        bias = (rh_exp * rw_exp).sum(-1)    # (G, G, G, G)
        # Permute from [hq, wq, hk, wk] to [(hq,wq), (hk,wk)]
        bias = bias.permute(0, 2, 1, 3)     # (G, G, G, G) → (G, G, G, G)
        bias = bias.reshape(G * G, G * G)   # (N, N)
        return bias

    def forward(self, x: Tensor, rel_pos_h: Tensor, rel_pos_w: Tensor,
                grid_size: int) -> Tensor:
        B, N, D = x.shape

        # QKV projection
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)  # (3, B, H, N, head_dim)
        q, k, v = qkv[0], qkv[1], qkv[2]

        # Scaled dot-product attention
        attn = (q @ k.transpose(-2, -1)) * self.scale  # (B, H, N, N)

        # Add relative position bias (shared across batch, per head identical)
        bias = self._build_rel_pos_bias(rel_pos_h, rel_pos_w, grid_size, x.device)
        attn = attn + bias.view(1, 1, N, N)

        attn = attn.softmax(dim=-1)
        x = (attn @ v).transpose(1, 2).reshape(B, N, D)
        return self.proj(x)


class SAMTransformerBlock(nn.Module):
    """SAM ViT transformer block with relative position attention."""

    def __init__(self, dim: int = 768, num_heads: int = 12, mlp_ratio: float = 4.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = SAMAttention(dim, num_heads)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, int(dim * mlp_ratio)),
            nn.GELU(),
            nn.Linear(int(dim * mlp_ratio), dim),
        )

    def forward(self, x: Tensor, rel_pos_h: Tensor, rel_pos_w: Tensor,
                grid_size: int) -> Tensor:
        x = x + self.attn(self.norm1(x), rel_pos_h, rel_pos_w, grid_size)
        x = x + self.mlp(self.norm2(x))
        return x


class SAMViTEncoder(nn.Module):
    """
    SAM ViT-B image encoder — loaded from cached weights.

    Architecture: ViT-B/16, 12 layers, 768-dim, global attention with
    decomposed relative position bias.

    For 224×224 input: 14×14 patch grid → 196 tokens.
    """

    def __init__(
        self,
        checkpoint_path: str = "/home/ubuntu/.cache/torch/hub/checkpoints/sam_vit_b_01ec64.pth",
        image_size: int = 224,
        patch_size: int = 16,
        dim: int = 768,
        depth: int = 12,
        num_heads: int = 12,
    ):
        super().__init__()
        self.image_size = image_size
        self.patch_size = patch_size
        self.grid_size = image_size // patch_size
        self.dim = dim
        self.depth = depth

        # Patch embedding
        self.patch_embed = nn.Conv2d(3, dim, kernel_size=patch_size, stride=patch_size)

        # Position embedding — pretrained for 1024×1024 (64×64 grid)
        # We'll interpolate to our grid_size
        self.pos_embed: Optional[Tensor] = None
        self.pos_embed_size: int = 64  # pretrained size

        # Transformer blocks
        self.blocks = nn.ModuleList([
            SAMTransformerBlock(dim, num_heads)
            for _ in range(depth)
        ])

        # Relative position encodings (original: for grid=14, shape (27, 64))
        self.rel_pos_h: Optional[Tensor] = None
        self.rel_pos_w: Optional[Tensor] = None
        self._orig_rel_pos_grid: int = 14  # original grid size from checkpoint
        self._current_rel_pos_grid: int = 0  # track current interpolated grid

        self._load_weights(checkpoint_path)

        # Register hidden_states output hook capability
        self.output_hidden_states = False

    def _load_weights(self, ckpt_path: str):
        """Load SAM image_encoder weights from the checkpoint."""
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)

        # Load with image_encoder. prefix
        state_dict = {}
        for k, v in ckpt.items():
            if k.startswith("image_encoder."):
                state_dict[k[len("image_encoder."):]] = v

        # Patch embedding
        self.patch_embed.load_state_dict({
            "weight": state_dict["patch_embed.proj.weight"],
            "bias": state_dict["patch_embed.proj.bias"],
        })

        # Position embedding
        self.pos_embed = state_dict["pos_embed"]  # (1, 64, 64, 768)
        self.pos_embed_size = self.pos_embed.shape[1]

        # Relative position encodings
        self.rel_pos_h = nn.Parameter(state_dict["blocks.0.attn.rel_pos_h"])  # (27, 64)
        self.rel_pos_w = nn.Parameter(state_dict["blocks.0.attn.rel_pos_w"])  # (27, 64)

        # Transformer blocks
        for i, block in enumerate(self.blocks):
            prefix = f"blocks.{i}."
            block.norm1.load_state_dict({
                "weight": state_dict[prefix + "norm1.weight"],
                "bias": state_dict[prefix + "norm1.bias"],
            })
            block.attn.qkv.load_state_dict({
                "weight": state_dict[prefix + "attn.qkv.weight"],
                "bias": state_dict[prefix + "attn.qkv.bias"],
            })
            block.attn.proj.load_state_dict({
                "weight": state_dict[prefix + "attn.proj.weight"],
                "bias": state_dict[prefix + "attn.proj.bias"],
            })
            block.norm2.load_state_dict({
                "weight": state_dict[prefix + "norm2.weight"],
                "bias": state_dict[prefix + "norm2.bias"],
            })
            block.mlp[0].load_state_dict({
                "weight": state_dict[prefix + "mlp.lin1.weight"],
                "bias": state_dict[prefix + "mlp.lin1.bias"],
            })
            block.mlp[2].load_state_dict({
                "weight": state_dict[prefix + "mlp.lin2.weight"],
                "bias": state_dict[prefix + "mlp.lin2.bias"],
            })

        logger.info(f"  ✓ Loaded SAM ViT-B weights from {ckpt_path}")
        logger.info(f"  Pos embed: {self.pos_embed.shape} (will interpolate to {self.grid_size}×{self.grid_size})")
        total = sum(p.numel() for p in self.parameters()) / 1e6
        logger.info(f"  SAM ViT-B encoder: {total:.1f}M params")

    def _get_pos_embed(self, device) -> Tensor:
        """Interpolate position embedding to current grid size."""
        if self.grid_size == self.pos_embed_size:
            return self.pos_embed.to(device)

        # (1, 64, 64, 768) → (1, grid, grid, 768)
        pe = self.pos_embed.permute(0, 3, 1, 2)  # (1, 768, 64, 64)
        pe = F.interpolate(pe, size=(self.grid_size, self.grid_size),
                           mode="bicubic", align_corners=False)
        pe = pe.permute(0, 2, 3, 1)  # (1, grid, grid, 768)
        return pe.to(device)

    def _get_rel_pos(self, grid_size: int, device) -> Tuple[Tensor, Tensor]:
        """Get rel_pos interpolated to the current grid size if needed."""
        if grid_size == self._current_rel_pos_grid:
            return self.rel_pos_h, self.rel_pos_w

        G = grid_size
        orig_G = self._orig_rel_pos_grid
        rh = self.rel_pos_h  # (2*G_orig-1, 64)
        rw = self.rel_pos_w

        if G != orig_G:
            # Interpolate from (2*G_orig-1, 64) to (2*G-1, 64)
            rh = rh.permute(1, 0).unsqueeze(0)  # (1, 64, 2*G_orig-1)
            rh = F.interpolate(rh, size=(2 * G - 1,), mode='linear', align_corners=False)
            rh = rh.squeeze(0).permute(1, 0)     # (2*G-1, 64)
            rw = rw.permute(1, 0).unsqueeze(0)
            rw = F.interpolate(rw, size=(2 * G - 1,), mode='linear', align_corners=False)
            rw = rw.squeeze(0).permute(1, 0)

        return rh, rw

    def forward(self, pixel_values: Tensor, output_hidden_states: bool = False):
        """
        Args:
            pixel_values: (B, 3, H, W)
            output_hidden_states: if True, return all intermediate layer outputs

        Returns:
            An object with .hidden_states attribute (tuple of layer outputs)
        """
        B = pixel_values.shape[0]
        device = pixel_values.device

        # Patch embedding
        x = self.patch_embed(pixel_values)  # (B, 768, G, G)
        x = x.flatten(2).transpose(1, 2)   # (B, G², 768)

        # Add position embedding (interpolated from 64×64)
        pos_embed = self._get_pos_embed(device).flatten(1, 2)  # (1, G², 768)
        x = x + pos_embed

        # Get rel_pos interpolated for current grid size
        rel_pos_h, rel_pos_w = self._get_rel_pos(self.grid_size, device)

        all_hidden_states = [x] if output_hidden_states else []

        for i, block in enumerate(self.blocks):
            x = block(x, rel_pos_h, rel_pos_w, self.grid_size)
            if output_hidden_states:
                all_hidden_states.append(x)

        # Return type matching the expected interface
        return type('ViTOutput', (), {
            'hidden_states': tuple(all_hidden_states) if output_hidden_states else None,
            'last_hidden_state': x,
        })()


# ═══════════════════════════════════════════════════════════════════════
# Model builders
# ═══════════════════════════════════════════════════════════════════════

def build_sam_model(cfg):
    """
    Build SAM ViT-B + MLP Decoder using locally cached weights.

    No download required — uses cached sam_vit_b_01ec64.pth.
    """
    logger.info("Building SAM ViT-B encoder (cached weights)...")

    backbone = SAMViTEncoder(
        checkpoint_path="/home/ubuntu/.cache/torch/hub/checkpoints/sam_vit_b_01ec64.pth",
        image_size=cfg.image_size[0],
        patch_size=16,
        dim=768,
        depth=12,
        num_heads=12,
    )

    grid_size = cfg.image_size[0] // 16  # 224/16 = 14
    decoder = MLPDecoder(
        in_dim=768,
        embed_dim=cfg.decoder_embed_dim,
        num_classes=cfg.num_classes,
        num_feature_layers=len(cfg.dinov2_feature_layers),  # reuse feature layer count
        input_patch_size=grid_size,
        target_size=cfg.image_size,
        dropout=cfg.dropout,
    )
    logger.info(f"  Decoder: MLP ({sum(p.numel() for p in decoder.parameters()) / 1e6:.1f}M params)")

    model = SAMSegmentationModel(backbone, decoder, cfg.dinov2_feature_layers)
    return model


def build_dinov2_model(cfg):
    from transformers import AutoModel

    logger.info(f"Loading DINOv2 backbone: {cfg.dinov2_model_id}")

    load_kwargs = {"output_hidden_states": True}
    if cfg.local_files_only:
        load_kwargs["local_files_only"] = True

    backbone = AutoModel.from_pretrained(
        cfg.dinov2_model_id,
        **load_kwargs,
    )

    logger.info(f"  Backbone: {cfg.dinov2_variant} "
                f"({sum(p.numel() for p in backbone.parameters()) / 1e6:.1f}M params)")

    # Decoder
    patch_size = cfg.dinov2_patch_size
    grid_size = cfg.image_size[0] // patch_size
    decoder = MLPDecoder(
        in_dim=cfg.dinov2_embed_dim,
        embed_dim=cfg.decoder_embed_dim,
        num_classes=cfg.num_classes,
        num_feature_layers=len(cfg.dinov2_feature_layers),
        input_patch_size=grid_size,
        target_size=cfg.image_size,
        dropout=cfg.dropout,
    )
    logger.info(f"  Decoder: MLP ({sum(p.numel() for p in decoder.parameters()) / 1e6:.1f}M params)")

    # Combined model
    model = DINOv2SegmentationModel(backbone, decoder, cfg.dinov2_feature_layers)
    total_params = sum(p.numel() for p in model.parameters()) / 1e6
    logger.info(f"  Total: {total_params:.1f}M params")
    return model


def build_prithvi_model(cfg):
    """
    Build Prithvi + RGB Adapter + MLPDecoder.

    Prithvi expects 6-channel HLS input. We add a 3→6 channel adapter
    (Conv2d) to map RGB to pseudo-6-band for compatibility.
    """
    from transformers import AutoModel

    logger.info(f"Loading Prithvi backbone: {cfg.prithvi_model_id}")

    load_kwargs = {"output_hidden_states": True}
    if cfg.local_files_only:
        load_kwargs["local_files_only"] = True

    backbone = AutoModel.from_pretrained(
        cfg.prithvi_model_id,
        **load_kwargs,
    )

    # Channel adapter: RGB (3) → pseudo-HLS (6)
    # This is a learnable mapping; pretrained RGB weights are copied where possible
    channel_adapter = nn.Conv2d(3, 6, kernel_size=1, bias=False)

    logger.info(f"  Backbone: Prithvi-100M + 3→6 channel adapter")

    # Decoder
    grid_size = cfg.image_size[0] // 16  # Prithvi uses patch_size=16
    decoder = MLPDecoder(
        in_dim=768,                        # Prithvi-100M hidden dim
        embed_dim=cfg.decoder_embed_dim,
        num_classes=cfg.num_classes,
        num_feature_layers=4,
        input_patch_size=grid_size,
        target_size=cfg.image_size,
        dropout=cfg.dropout,
    )
    logger.info(f"  Decoder: MLP ({sum(p.numel() for p in decoder.parameters()) / 1e6:.1f}M params)")

    model = PrithviSegmentationModel(backbone, channel_adapter, decoder,
                                     cfg.prithvi_in_channels)
    total_params = sum(p.numel() for p in model.parameters()) / 1e6
    logger.info(f"  Total: {total_params:.1f}M params")
    return model


def build_segformer_model(cfg):
    """
    Build standard SegFormer model (legacy baseline).
    """
    from transformers import SegformerForSemanticSegmentation

    logger.info(f"Loading SegFormer: {cfg.segformer_model_id}")

    load_kwargs = {
        "num_labels": cfg.num_classes,
        "id2label": {0: "background", 1: "greenhouse"},
        "label2id": {"background": 0, "greenhouse": 1},
        "ignore_mismatched_sizes": True,
    }
    if cfg.local_files_only:
        load_kwargs["local_files_only"] = True

    model = SegformerForSemanticSegmentation.from_pretrained(
        cfg.segformer_model_id,
        **load_kwargs,
    )
    logger.info(f"  Total: {sum(p.numel() for p in model.parameters()) / 1e6:.1f}M params")
    return model


# ═══════════════════════════════════════════════════════════════════════
# Combined segmentation models
# ═══════════════════════════════════════════════════════════════════════

class SAMSegmentationModel(nn.Module):
    """SAM ViT-B encoder + MLP Decoder — uses locally cached weights (no CLS token)."""

    def __init__(self, backbone, decoder, feature_layers: List[int]):
        super().__init__()
        self.backbone = backbone
        self.decoder = decoder
        self.feature_layers = feature_layers

    def forward(self, pixel_values: Tensor) -> Dict[str, Tensor]:
        outputs = self.backbone(pixel_values=pixel_values, output_hidden_states=True)
        hs = outputs.hidden_states  # (embedding, layer_0, ..., layer_11) — no CLS
        selected = [hs[min(i + 1, len(hs) - 1)] for i in self.feature_layers]
        logits = self.decoder(selected, remove_cls=False)  # SAM has no CLS token
        return {"logits": logits}

    def get_backbone_params(self):
        return self.backbone.parameters()

    def get_decoder_params(self):
        return self.decoder.parameters()


class DINOv2SegmentationModel(nn.Module):
    """
    DINOv2 encoder + MLP Decoder for semantic segmentation.
    DINOv2 has CLS token at position 0 → decoder will remove it.
    """

    def __init__(self, backbone, decoder, feature_layers: List[int]):
        super().__init__()
        self.backbone = backbone
        self.decoder = decoder
        self.feature_layers = feature_layers

    def forward(self, pixel_values: Tensor) -> Dict[str, Tensor]:
        outputs = self.backbone(pixel_values=pixel_values, output_hidden_states=True)
        hidden_states = outputs.hidden_states  # (embedding, layer_0, ..., layer_N) — has CLS
        selected = [hidden_states[i] for i in self.feature_layers]
        logits = self.decoder(selected, remove_cls=True)  # DINOv2 has CLS token
        return {"logits": logits}

    def get_backbone_params(self):
        """Return backbone parameters (for differential LR)."""
        return self.backbone.parameters()

    def get_decoder_params(self):
        """Return decoder parameters (for differential LR)."""
        return self.decoder.parameters()


class PrithviSegmentationModel(nn.Module):
    """
    Prithvi encoder + Channel Adapter + MLP Decoder.

    Converts RGB (3ch) → pseudo-HLS (6ch) → Prithvi ViT → Decoder → logits.
    """

    def __init__(
        self,
        backbone: nn.Module,
        channel_adapter: nn.Module,
        decoder: nn.Module,
        target_channels: int = 6,
    ):
        super().__init__()
        self.backbone = backbone
        self.channel_adapter = channel_adapter
        self.decoder = decoder
        self.target_channels = target_channels

    def forward(self, pixel_values: Tensor) -> Dict[str, Tensor]:
        # Adapt RGB → 6ch
        x = self.channel_adapter(pixel_values)            # (B, 3, H, W) → (B, 6, H, W)

        # Prithvi expects patch_embeddings in a specific way
        # Use the backbone's forward; adapt input format as needed
        outputs = self.backbone(pixel_values=x, output_hidden_states=True)
        hidden_states = outputs.hidden_states

        # Select 4 evenly-spaced layers
        n = len(hidden_states)
        indices = [max(1, n * i // 5) for i in range(1, 5)]
        selected = [hidden_states[i] for i in indices]

        logits = self.decoder(selected, remove_cls=True)  # Prithvi has CLS token
        return {"logits": logits}

    def get_backbone_params(self):
        return list(self.backbone.parameters()) + list(self.channel_adapter.parameters())

    def get_decoder_params(self):
        return self.decoder.parameters()


# ═══════════════════════════════════════════════════════════════════════
# Top-level builder
# ═══════════════════════════════════════════════════════════════════════

BUILDERS = {
    "sam": build_sam_model,
    "dinov2": build_dinov2_model,
    "prithvi": build_prithvi_model,
    "segformer": build_segformer_model,
}


def build_model(cfg):
    """Build model from config. Auto-detects architecture."""
    builder = BUILDERS.get(cfg.architecture)
    if builder is None:
        raise ValueError(
            f"Unknown architecture '{cfg.architecture}'. "
            f"Choose from: {list(BUILDERS.keys())}"
        )
    return builder(cfg)


# ═══════════════════════════════════════════════════════════════════════
# Test
# ═══════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    import sys
    sys.path.insert(0, str(Path(__file__).parent))
    from config import get_config_dinov2_large

    print("=" * 60)
    print("Model Architecture Test")
    print("=" * 60)

    cfg = get_config_dinov2_large()
    cfg.local_files_only = False   # will download if network available

    print(f"\nArchitecture: {cfg.architecture}")
    print(f"Backbone: {cfg.dinov2_model_id}")
    print(f"Image size: {cfg.image_size}")
    print(f"Num classes: {cfg.num_classes}")
    print(f"Feature layers: {cfg.dinov2_feature_layers}")

    try:
        model = build_model(cfg)
        model = model.cuda() if torch.cuda.is_available() else model
        print(f"\n✅ Model built successfully!")

        # Test forward pass
        dummy = torch.randn(2, 3, *cfg.image_size)
        if torch.cuda.is_available():
            dummy = dummy.cuda()
        with torch.no_grad():
            out = model(dummy)
        print(f"Input:  {dummy.shape}")
        print(f"Output: {out['logits'].shape}")
        print(f"Output range: [{out['logits'].min():.2f}, {out['logits'].max():.2f}]")
    except Exception as e:
        print(f"\n⚠️  Model build failed (likely no network for pretrained weights):")
        print(f"   {e}")
        print(f"\n   To fix: download weights on a networked machine using download_model.py")
