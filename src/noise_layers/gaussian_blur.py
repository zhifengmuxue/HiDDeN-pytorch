from __future__ import annotations

import math
import random

import torch
import torch.nn.functional as F
from torch import Tensor, nn


class GaussianBlur(nn.Module):
    """每次前向传播随机采样 sigma 的可微高斯模糊层。"""

    def __init__(self, kernel_size: int, sigma_range: tuple[float, float]) -> None:
        super().__init__()
        if kernel_size % 2 == 0:
            raise ValueError("GaussianBlur kernel_size must be odd.")
        self.kernel_size = kernel_size
        self.sigma_min = sigma_range[0]
        self.sigma_max = sigma_range[1]

    def _build_kernel(self, device: torch.device, dtype: torch.dtype) -> Tensor:
        sigma = random.uniform(self.sigma_min, self.sigma_max)
        radius = self.kernel_size // 2
        coords = torch.arange(-radius, radius + 1, device=device, dtype=dtype)
        kernel_1d = torch.exp(-(coords**2) / (2 * sigma**2))
        kernel_1d = kernel_1d / kernel_1d.sum()
        kernel_2d = torch.outer(kernel_1d, kernel_1d)
        kernel_2d = kernel_2d / kernel_2d.sum()
        return kernel_2d

    def forward(self, encoded_image: Tensor, _: Tensor) -> Tensor:
        kernel_2d = self._build_kernel(encoded_image.device, encoded_image.dtype)
        kernel = kernel_2d.view(1, 1, self.kernel_size, self.kernel_size)
        kernel = kernel.expand(encoded_image.shape[1], 1, self.kernel_size, self.kernel_size)
        padded = F.pad(encoded_image, [self.kernel_size // 2] * 4, mode="reflect")
        return F.conv2d(padded, kernel, groups=encoded_image.shape[1])
