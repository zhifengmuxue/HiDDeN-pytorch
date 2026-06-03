from __future__ import annotations

import random

import torch
from torch import Tensor, nn


class Dropout(nn.Module):
    """按 Lua 原实现语义，将部分编码结果回填为原图。"""

    def __init__(self, keep_ratio_range: tuple[float, float] | None = None, replace_prob_range: tuple[float, float] | None = None) -> None:
        super().__init__()
        if replace_prob_range is not None:
            self.keep_min = 1.0 - replace_prob_range[1]
            self.keep_max = 1.0 - replace_prob_range[0]
        elif keep_ratio_range is not None:
            self.keep_min = keep_ratio_range[0]
            self.keep_max = keep_ratio_range[1]
        else:
            raise ValueError("Either keep_ratio_range or replace_prob_range must be provided.")

    def forward(self, encoded_image: Tensor, cover_image: Tensor) -> Tensor:
        keep_ratio = random.uniform(self.keep_min, self.keep_max)
        mask = (torch.rand_like(encoded_image) < keep_ratio).to(dtype=encoded_image.dtype)
        return encoded_image * mask + cover_image * (1.0 - mask)
