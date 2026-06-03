from __future__ import annotations

from torch import Tensor, nn


class Identity(nn.Module):
    def forward(self, encoded_image: Tensor, _: Tensor) -> Tensor:
        return encoded_image
