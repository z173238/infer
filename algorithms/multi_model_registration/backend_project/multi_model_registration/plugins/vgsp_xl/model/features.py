from __future__ import annotations

import math
from typing import Tuple

import torch
from torch import nn
import torch.nn.functional as F


def _group_count(channels: int, maximum: int = 8) -> int:
    for groups in range(min(maximum, channels), 0, -1):
        if channels % groups == 0:
            return groups
    return 1


class VectorGradientStructure(nn.Module):
    def __init__(self, blur_kernel: int = 5):
        super().__init__()
        if blur_kernel <= 0 or blur_kernel % 2 == 0:
            raise ValueError("blur_kernel must be a positive odd integer")
        sobel_x = torch.tensor(
            [[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]]
        ) / 8.0
        sobel_y = sobel_x.t()
        self.register_buffer("sobel_x", sobel_x.view(1, 1, 3, 3), persistent=False)
        self.register_buffer("sobel_y", sobel_y.view(1, 1, 3, 3), persistent=False)
        self.blur_kernel = int(blur_kernel)

    @staticmethod
    def _gray(image: torch.Tensor) -> torch.Tensor:
        if image.ndim != 4:
            raise ValueError("image must be BCHW")
        if image.shape[1] == 1:
            return image
        if image.shape[1] >= 3:
            weights = image.new_tensor([0.299, 0.587, 0.114]).view(1, 3, 1, 1)
            return (image[:, :3] * weights).sum(dim=1, keepdim=True)
        return image.mean(dim=1, keepdim=True)

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        gray = self._gray(image)
        gx = F.conv2d(gray, self.sobel_x, padding=1)
        gy = F.conv2d(gray, self.sobel_y, padding=1)
        magnitude = torch.sqrt(gx.square() + gy.square() + 1e-8)
        angle2_cos = (gx.square() - gy.square()) / (magnitude.square() + 1e-6)
        angle2_sin = 2.0 * gx * gy / (magnitude.square() + 1e-6)
        pad = self.blur_kernel // 2
        jxx = F.avg_pool2d(gx.square(), self.blur_kernel, stride=1, padding=pad)
        jyy = F.avg_pool2d(gy.square(), self.blur_kernel, stride=1, padding=pad)
        jxy = F.avg_pool2d(gx * gy, self.blur_kernel, stride=1, padding=pad)
        trace = jxx + jyy
        delta = torch.sqrt((jxx - jyy).square() + 4.0 * jxy.square() + 1e-8)
        lambda_max = 0.5 * (trace + delta)
        lambda_min = 0.5 * (trace - delta)
        coherence = delta / (trace + 1e-6)
        return torch.cat(
            [gx, gy, torch.log1p(magnitude), angle2_cos, angle2_sin,
             torch.log1p(lambda_max), torch.log1p(lambda_min), coherence], dim=1
        )


class LearnablePhaseBank(nn.Module):
    def __init__(self, scales: int = 4, orientations: int = 8, kernel_size: int = 15):
        super().__init__()
        if kernel_size % 2 == 0:
            raise ValueError("kernel_size must be odd")
        real, imag = self._make_gabor_bank(scales, orientations, kernel_size)
        self.real_weight = nn.Parameter(real)
        self.imag_weight = nn.Parameter(imag)
        self.scales = int(scales)
        self.orientations = int(orientations)
        self.kernel_size = int(kernel_size)

    @staticmethod
    def _make_gabor_bank(scales: int, orientations: int, kernel_size: int) -> Tuple[torch.Tensor, torch.Tensor]:
        radius = kernel_size // 2
        yy, xx = torch.meshgrid(
            torch.arange(-radius, radius + 1, dtype=torch.float32),
            torch.arange(-radius, radius + 1, dtype=torch.float32), indexing="ij"
        )
        real_kernels, imag_kernels = [], []
        for scale in range(scales):
            sigma = 2.0 + 1.25 * scale
            frequency = 0.24 / (1.0 + 0.55 * scale)
            for orient in range(orientations):
                theta = math.pi * orient / orientations
                xr = xx * math.cos(theta) + yy * math.sin(theta)
                yr = -xx * math.sin(theta) + yy * math.cos(theta)
                envelope = torch.exp(-(xr.square() + 0.5 * yr.square()) / (2.0 * sigma * sigma))
                phase = 2.0 * math.pi * frequency * xr
                real_kernel = envelope * torch.cos(phase)
                imag_kernel = envelope * torch.sin(phase)
                real_kernel -= real_kernel.mean()
                real_kernel /= real_kernel.norm().clamp_min(1e-6)
                imag_kernel -= imag_kernel.mean()
                imag_kernel /= imag_kernel.norm().clamp_min(1e-6)
                real_kernels.append(real_kernel)
                imag_kernels.append(imag_kernel)
        return torch.stack(real_kernels).unsqueeze(1), torch.stack(imag_kernels).unsqueeze(1)

    @staticmethod
    def _gray(image: torch.Tensor) -> torch.Tensor:
        if image.shape[1] == 1:
            return image
        return image[:, :3].mean(dim=1, keepdim=True)

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        gray = self._gray(image)
        padding = self.kernel_size // 2
        real = F.conv2d(gray, self.real_weight, padding=padding)
        imag = F.conv2d(gray, self.imag_weight, padding=padding)
        amplitude = torch.sqrt(real.square() + imag.square() + 1e-8)
        phase_cos = real / (amplitude + 1e-6)
        phase_sin = imag / (amplitude + 1e-6)
        batch, _, height, width = amplitude.shape
        amplitude = amplitude.view(batch, self.scales, self.orientations, height, width)
        phase_cos = phase_cos.view_as(amplitude)
        phase_sin = phase_sin.view_as(amplitude)
        energy = amplitude.mean(dim=1)
        phase_cos = (phase_cos * amplitude).sum(dim=1) / (amplitude.sum(dim=1) + 1e-6)
        phase_sin = (phase_sin * amplitude).sum(dim=1) / (amplitude.sum(dim=1) + 1e-6)
        return torch.cat([torch.log1p(energy), phase_cos, phase_sin], dim=1)
