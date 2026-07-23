from __future__ import annotations

import math
from typing import Iterable, Sequence

import torch
from torch import nn
import torch.nn.functional as F


def _grid(size: int) -> tuple[torch.Tensor, torch.Tensor]:
    axis = torch.arange(-(size // 2), size // 2 + 1, dtype=torch.float32)
    yy, xx = torch.meshgrid(axis, axis, indexing="ij")
    return xx, yy


def _gaussian(sigma: float, size: int) -> torch.Tensor:
    xx, yy = _grid(size)
    kernel = torch.exp(-(xx.square() + yy.square()) / (2.0 * sigma * sigma))
    return kernel / kernel.sum().clamp_min(torch.finfo(kernel.dtype).eps)


def _first(sigma: float, size: int) -> tuple[torch.Tensor, torch.Tensor]:
    xx, yy = _grid(size)
    exponential = torch.exp(-(xx.square() + yy.square()) / (2.0 * sigma * sigma))
    scale = -1.0 / (2.0 * math.pi * sigma**4)
    gx, gy = scale * xx * exponential, scale * yy * exponential
    return gx - gx.mean(), gy - gy.mean()


def _second(sigma: float, size: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    xx, yy = _grid(size)
    exponential = torch.exp(-(xx.square() + yy.square()) / (2.0 * sigma * sigma))
    common = -1.0 / (2.0 * math.pi * sigma**4)
    gxx = common * (1.0 - xx.square() / sigma**2) * exponential
    gyy = common * (1.0 - yy.square() / sigma**2) * exponential
    gxy = xx * yy / (2.0 * math.pi * sigma**6) * exponential
    gxx, gyy, gxy = gxx - gxx.mean(), gyy - gyy.mean(), gxy - gxy.mean()
    return gxx, gyy - gxy, gyy + gxy


def _smooth(x: torch.Tensor, kernel: torch.Tensor, dilations: Sequence[int]) -> torch.Tensor:
    channels = x.shape[1]
    weight = kernel.to(x).view(1, 1, *kernel.shape).expand(channels, 1, -1, -1)
    output = torch.zeros_like(x)
    for dilation in dilations:
        pad = dilation * (kernel.shape[-1] // 2)
        output += F.conv2d(
            F.pad(x, (pad, pad, pad, pad), mode="reflect"),
            weight,
            dilation=dilation,
            groups=channels,
        )
    return output


class SFOCFeatureExtractor(nn.Module):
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
        first_sigmas = tuple(float(value) for value in first_sigmas)
        if len(first_sigmas) != 3:
            raise ValueError("SFOC requires exactly three first-order scales")
        first_basis = []
        for sigma in first_sigmas:
            first_basis.extend(_first(sigma, first_kernel_size))
        self.register_buffer("first_basis", torch.stack(first_basis).unsqueeze(1))
        self.register_buffer("second_basis", torch.stack(_second(second_sigma, second_kernel_size)).unsqueeze(1))
        self.register_buffer("first_smooth_kernel", _gaussian(first_smooth_sigma, smooth_kernel_size))
        self.register_buffer("second_smooth_kernel", _gaussian(second_smooth_sigma, smooth_kernel_size))
        angles = torch.arange(6, dtype=torch.float32) * math.pi / 6.0
        self.register_buffer("first_cos", angles.cos())
        self.register_buffer("first_sin", angles.sin())
        angles2 = torch.tensor((0.0, math.pi / 3.0, 2.0 * math.pi / 3.0))
        self.register_buffer(
            "second_coeff",
            torch.stack((angles2.cos().square(), angles2.sin().square(), -2 * angles2.sin() * angles2.cos()), 1),
        )
        self.first_kernel_size = first_kernel_size
        self.second_kernel_size = second_kernel_size
        self.dilations = tuple(int(value) for value in dilations)
        self.absolute_responses = bool(absolute_responses)
        self.eps = float(eps)

    @staticmethod
    def to_grayscale(image: torch.Tensor) -> torch.Tensor:
        if image.ndim != 4:
            raise ValueError("SFOC input must be BCHW")
        if image.shape[1] == 1:
            return image
        if image.shape[1] >= 3:
            weight = image.new_tensor((0.2989, 0.5870, 0.1140)).view(1, 3, 1, 1)
            return (image[:, :3] * weight).sum(1, keepdim=True)
        return image.mean(1, keepdim=True)

    def forward(self, image: torch.Tensor, *, output_dtype: torch.dtype | None = None) -> torch.Tensor:
        requested_dtype = output_dtype or image.dtype
        with torch.autocast(device_type=image.device.type, enabled=False):
            gray = self.to_grayscale(image).float()
            pad = self.first_kernel_size // 2
            raw = F.conv2d(F.pad(gray, (pad, pad, pad, pad), mode="reflect"), self.first_basis)
            batch, _, height, width = raw.shape
            raw = raw.view(batch, 3, 2, height, width)
            gx, gy = raw[:, :, 0], raw[:, :, 1]
            first = torch.stack(
                [(cosine * gx + sine * gy).sum(1) for cosine, sine in zip(self.first_cos, self.first_sin)], 1
            )
            pad = self.second_kernel_size // 2
            raw2 = F.conv2d(F.pad(gray, (pad, pad, pad, pad), mode="reflect"), self.second_basis)
            second = torch.stack(
                [coeff[0] * raw2[:, 0] + coeff[1] * raw2[:, 1] + coeff[2] * raw2[:, 2] for coeff in self.second_coeff], 1
            )
            if self.absolute_responses:
                first, second = first.abs(), second.abs()
            first = _smooth(first, self.first_smooth_kernel, self.dilations)
            second = _smooth(second, self.second_smooth_kernel, self.dilations)
            first = first / first.square().sum(1, keepdim=True).add(self.eps).sqrt()
            second = second / second.square().sum(1, keepdim=True).add(self.eps).sqrt()
            output = torch.cat((first, second), 1)
            if not torch.isfinite(output).all():
                raise FloatingPointError("SFOC produced NaN or Inf")
        return output.to(dtype=requested_dtype)
