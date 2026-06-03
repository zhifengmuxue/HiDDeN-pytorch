from __future__ import annotations

import torch.nn.functional as F
from torch import Tensor, nn


class Resize(nn.Module):
    """对齐 Lua resize transmitter 的双线性缩放。"""

    def __init__(self, output_size: int) -> None:
        super().__init__()
        self.output_size = int(output_size)

    def forward(self, encoded_image: Tensor, _: Tensor) -> Tensor:
        return F.interpolate(
            encoded_image,
            size=(self.output_size, self.output_size),
            mode="bilinear",
            align_corners=False,
        )
