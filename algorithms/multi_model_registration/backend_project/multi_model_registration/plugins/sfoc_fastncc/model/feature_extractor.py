"""Steerable Filters of first- and second-Order Channels (SFOC).

The implementation follows Eqs. (1)-(7) and Fig. 2 of Ye et al. (2022):
- first-order Gaussian derivative basis at sigma=[0.6, 0.8, 1.0];
- six synthesized orientations 0:30:150 degrees, summed across scales;
- second-order basis at sigma=1.5 and three synthesized orientations;
- parallel dilated Gaussian smoothing at dilation rates [1, 2, 3];
- separate normalization of first- and second-order channel groups;
- final 9-channel dense descriptor.

All filters are fixed buffers.  The module has no trainable parameters and runs
with ordinary PyTorch operators on CUDA, ROCm, or CPU.
"""

from __future__ import annotations

import math
from typing import Iterable, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F


def _coordinate_grid(kernel_size: int, *, dtype=torch.float32) -> tuple[torch.Tensor, torch.Tensor]:
    radius = kernel_size // 2
    axis = torch.arange(-radius, radius + 1, dtype=dtype)
    yy, xx = torch.meshgrid(axis, axis, indexing="ij")
    return xx, yy


def _gaussian_kernel(sigma: float, kernel_size: int) -> torch.Tensor:
    xx, yy = _coordinate_grid(kernel_size)
    kernel = torch.exp(-(xx.square() + yy.square()) / (2.0 * sigma * sigma))
    kernel = kernel / kernel.sum().clamp_min(torch.finfo(kernel.dtype).eps)
    return kernel


def _first_derivative_kernels(sigma: float, kernel_size: int) -> tuple[torch.Tensor, torch.Tensor]:
    xx, yy = _coordinate_grid(kernel_size)
    exp_term = torch.exp(-(xx.square() + yy.square()) / (2.0 * sigma * sigma))
    scale = -1.0 / (2.0 * math.pi * sigma**4)
    gx = scale * xx * exp_term
    gy = scale * yy * exp_term
    # Finite truncation can leave a tiny DC component. Remove it explicitly.
    gx = gx - gx.mean()
    gy = gy - gy.mean()
    return gx, gy


def _second_derivative_basis(sigma: float, kernel_size: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return the three basis filters written in Eq. (5) of the paper.

    G_2^0   = Gxx
    G_2^60  = Gyy - Gxy
    G_2^120 = Gyy + Gxy
    """

    xx, yy = _coordinate_grid(kernel_size)
    exp_term = torch.exp(-(xx.square() + yy.square()) / (2.0 * sigma * sigma))
    common = -1.0 / (2.0 * math.pi * sigma**4)
    gxx = common * (1.0 - xx.square() / (sigma * sigma)) * exp_term
    gyy = common * (1.0 - yy.square() / (sigma * sigma)) * exp_term
    gxy = (xx * yy / (2.0 * math.pi * sigma**6)) * exp_term
    gxx = gxx - gxx.mean()
    gyy = gyy - gyy.mean()
    gxy = gxy - gxy.mean()
    return gxx, gyy - gxy, gyy + gxy


def _same_pad(kernel_size: int, dilation: int = 1) -> int:
    return dilation * (kernel_size // 2)


def _depthwise_dilated_gaussian(
    x: torch.Tensor,
    kernel: torch.Tensor,
    dilations: Sequence[int],
) -> torch.Tensor:
    channels = int(x.shape[1])
    weight = kernel.to(device=x.device, dtype=x.dtype).view(1, 1, *kernel.shape)
    weight = weight.expand(channels, 1, -1, -1).contiguous()
    result = torch.zeros_like(x)
    for dilation in dilations:
        pad = _same_pad(int(kernel.shape[-1]), int(dilation))
        padded = F.pad(x, (pad, pad, pad, pad), mode="reflect")
        result = result + F.conv2d(
            padded,
            weight,
            bias=None,
            stride=1,
            padding=0,
            dilation=int(dilation),
            groups=channels,
        )
    return result


class SFOCFeatureExtractor(nn.Module):
    """Fixed 9-channel SFOC descriptor extractor."""

    def __init__(
        self,
        first_sigmas: Iterable[float] = (0.6, 0.8, 1.0),
        second_sigma: float = 1.5,
        first_kernel_size: int = 7,
        second_kernel_size: int = 11,
        smooth_kernel_size: int = 5,
        first_smooth_sigma: float = 1.0,
        second_smooth_sigma: float = 1.5,
        dilations: Sequence[int] = (1, 2, 3),
        absolute_responses: bool = True,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        first_sigmas = tuple(float(v) for v in first_sigmas)
        if first_sigmas != (0.6, 0.8, 1.0):
            # Non-default values are permitted for controlled experiments.
            if len(first_sigmas) != 3:
                raise ValueError("SFOC requires exactly three first-order scales")
        for name, value in (
            ("first_kernel_size", first_kernel_size),
            ("second_kernel_size", second_kernel_size),
            ("smooth_kernel_size", smooth_kernel_size),
        ):
            if int(value) <= 0 or int(value) % 2 == 0:
                raise ValueError(f"{name} must be a positive odd integer")
        if not dilations or any(int(v) <= 0 for v in dilations):
            raise ValueError("dilations must contain positive integers")

        first_basis = []
        for sigma in first_sigmas:
            gx, gy = _first_derivative_kernels(sigma, int(first_kernel_size))
            first_basis.extend((gx, gy))
        self.register_buffer(
            "first_basis",
            torch.stack(first_basis, dim=0).unsqueeze(1),
            persistent=True,
        )

        second_basis = _second_derivative_basis(float(second_sigma), int(second_kernel_size))
        self.register_buffer(
            "second_basis",
            torch.stack(second_basis, dim=0).unsqueeze(1),
            persistent=True,
        )
        self.register_buffer(
            "first_smooth_kernel",
            _gaussian_kernel(float(first_smooth_sigma), int(smooth_kernel_size)),
            persistent=True,
        )
        self.register_buffer(
            "second_smooth_kernel",
            _gaussian_kernel(float(second_smooth_sigma), int(smooth_kernel_size)),
            persistent=True,
        )

        first_angles = torch.arange(6, dtype=torch.float32) * (math.pi / 6.0)
        self.register_buffer("first_cos", first_angles.cos(), persistent=True)
        self.register_buffer("first_sin", first_angles.sin(), persistent=True)

        second_angles = torch.tensor((0.0, 2.0 * math.pi / 6.0, 4.0 * math.pi / 6.0))
        second_coeff = torch.stack(
            (
                second_angles.cos().square(),
                second_angles.sin().square(),
                -2.0 * second_angles.sin() * second_angles.cos(),
            ),
            dim=1,
        )
        self.register_buffer("second_coeff", second_coeff, persistent=True)

        self.dilations = tuple(int(v) for v in dilations)
        self.absolute_responses = bool(absolute_responses)
        self.eps = float(eps)
        self.first_kernel_size = int(first_kernel_size)
        self.second_kernel_size = int(second_kernel_size)

    @staticmethod
    def to_grayscale(image: torch.Tensor) -> torch.Tensor:
        if image.ndim != 4:
            raise ValueError(f"SFOC expects BCHW input, got shape={tuple(image.shape)}")
        if image.shape[1] == 1:
            return image
        if image.shape[1] >= 3:
            # RGB luminance; extra bands are deliberately ignored because the
            # framework's normalized matcher input is normally one or three channels.
            weights = image.new_tensor((0.2989, 0.5870, 0.1140)).view(1, 3, 1, 1)
            return (image[:, :3] * weights).sum(dim=1, keepdim=True)
        return image.mean(dim=1, keepdim=True)

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        image = self.to_grayscale(image).to(dtype=torch.float32)

        first_pad = self.first_kernel_size // 2
        first_raw = F.conv2d(
            F.pad(image, (first_pad, first_pad, first_pad, first_pad), mode="reflect"),
            self.first_basis.to(device=image.device, dtype=image.dtype),
        )
        # [B, 3 scales, 2 basis responses, H, W]
        b, _, h, w = first_raw.shape
        first_raw = first_raw.view(b, 3, 2, h, w)
        gx = first_raw[:, :, 0]
        gy = first_raw[:, :, 1]
        first_channels = []
        for cos_theta, sin_theta in zip(self.first_cos, self.first_sin):
            response = cos_theta.to(image.dtype) * gx + sin_theta.to(image.dtype) * gy
            first_channels.append(response.sum(dim=1))
        first = torch.stack(first_channels, dim=1)
        del first_raw, gx, gy, first_channels

        second_pad = self.second_kernel_size // 2
        second_raw = F.conv2d(
            F.pad(image, (second_pad, second_pad, second_pad, second_pad), mode="reflect"),
            self.second_basis.to(device=image.device, dtype=image.dtype),
        )
        second_channels = []
        for coeff in self.second_coeff:
            coeff = coeff.to(device=image.device, dtype=image.dtype)
            second_channels.append(
                coeff[0] * second_raw[:, 0]
                + coeff[1] * second_raw[:, 1]
                + coeff[2] * second_raw[:, 2]
            )
        second = torch.stack(second_channels, dim=1)
        del second_raw, second_channels

        if self.absolute_responses:
            # Magnitude representation is robust to contrast reversal between modalities.
            first = first.abs()
            second = second.abs()

        first = _depthwise_dilated_gaussian(
            first, self.first_smooth_kernel, self.dilations
        )
        second = _depthwise_dilated_gaussian(
            second, self.second_smooth_kernel, self.dilations
        )

        # The paper states that first- and second-order groups are normalized
        # independently before stacking. Pixel-wise L2 normalization preserves
        # the dense descriptor's directional distribution without global-image leakage.
        first = first / first.square().sum(dim=1, keepdim=True).add(self.eps).sqrt()
        second = second / second.square().sum(dim=1, keepdim=True).add(self.eps).sqrt()
        return torch.cat((first, second), dim=1)
