from __future__ import annotations

import math
import random

import torch
from torch import Tensor, nn


class Cropout(nn.Module):
    """按 Lua 原实现的语义，将一个随机方形区域回填为原图。"""

    def __init__(self, cropout_ratio_range: tuple[float, float]) -> None:
        super().__init__()
        self.ratio_min = cropout_ratio_range[0]
        self.ratio_max = cropout_ratio_range[1]

    def forward(self, encoded_image: Tensor, cover_image: Tensor) -> Tensor:
        _, _, height, width = encoded_image.shape
        cropout_ratio = random.uniform(self.ratio_min, self.ratio_max)
        square_width = max(1, int(math.floor(math.sqrt(cropout_ratio * height * width))))
        square_width = min(square_width, height, width)

        start_x = random.randint(0, width - square_width)
        start_y = random.randint(0, height - square_width)

        mask = torch.ones((1, 1, height, width), device=encoded_image.device, dtype=encoded_image.dtype)
        mask[:, :, start_y : start_y + square_width, start_x : start_x + square_width] = 0.0
        return encoded_image * mask + cover_image * (1.0 - mask)
