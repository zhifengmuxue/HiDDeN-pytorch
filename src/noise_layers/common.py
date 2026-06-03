from __future__ import annotations

import random

from torch import Tensor


def random_float(min_value: float, max_value: float) -> float:
    return random.random() * (max_value - min_value) + min_value


def get_random_rectangle_inside(
    image: Tensor,
    height_ratio_range: tuple[float, float],
    width_ratio_range: tuple[float, float],
) -> tuple[int, int, int, int]:
    image_height = image.shape[2]
    image_width = image.shape[3]

    remaining_height = round(random_float(height_ratio_range[0], height_ratio_range[1]) * image_height)
    remaining_width = round(random_float(width_ratio_range[0], width_ratio_range[1]) * image_width)
    remaining_height = max(1, min(image_height, remaining_height))
    remaining_width = max(1, min(image_width, remaining_width))

    if remaining_height == image_height:
        height_start = 0
    else:
        height_start = random.randint(0, image_height - remaining_height)

    if remaining_width == image_width:
        width_start = 0
    else:
        width_start = random.randint(0, image_width - remaining_width)

    return height_start, height_start + remaining_height, width_start, width_start + remaining_width
