from __future__ import annotations

from torch import Tensor, nn

from src.noise_layers.common import get_random_rectangle_inside


class Crop(nn.Module):
    """在解码前对编码图像进行随机裁剪。"""

    def __init__(
        self,
        height_ratio_range: tuple[float, float],
        width_ratio_range: tuple[float, float],
    ) -> None:
        super().__init__()
        self.height_ratio_range = height_ratio_range
        self.width_ratio_range = width_ratio_range

    def forward(self, encoded_image: Tensor, _: Tensor) -> Tensor:
        h_start, h_end, w_start, w_end = get_random_rectangle_inside(
            encoded_image,
            self.height_ratio_range,
            self.width_ratio_range,
        )
        return encoded_image[:, :, h_start:h_end, w_start:w_end].clone()
