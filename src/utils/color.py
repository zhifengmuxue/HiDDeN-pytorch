from __future__ import annotations

from torch import Tensor


def rgb_to_yuv(image_rgb: Tensor, uv_offset: float = 0.5) -> Tensor:
    image_yuv = image_rgb.clone()
    image_yuv[:, 0, :, :] = 0.299 * image_rgb[:, 0, :, :] + 0.587 * image_rgb[:, 1, :, :] + 0.114 * image_rgb[:, 2, :, :]
    image_yuv[:, 1, :, :] = -0.14713 * image_rgb[:, 0, :, :] - 0.28886 * image_rgb[:, 1, :, :] + 0.436 * image_rgb[:, 2, :, :]
    image_yuv[:, 2, :, :] = 0.615 * image_rgb[:, 0, :, :] - 0.51499 * image_rgb[:, 1, :, :] - 0.10001 * image_rgb[:, 2, :, :]
    image_yuv[:, 1:, :, :] = image_yuv[:, 1:, :, :] + uv_offset
    return image_yuv


def yuv_to_rgb(image_yuv: Tensor, uv_offset: float = 0.5) -> Tensor:
    shifted = image_yuv.clone()
    shifted[:, 1:, :, :] = shifted[:, 1:, :, :] - uv_offset
    image_rgb = shifted.clone()
    image_rgb[:, 0, :, :] = shifted[:, 0, :, :] + 1.13983 * shifted[:, 2, :, :]
    image_rgb[:, 1, :, :] = shifted[:, 0, :, :] - 0.39465 * shifted[:, 1, :, :] - 0.58060 * shifted[:, 2, :, :]
    image_rgb[:, 2, :, :] = shifted[:, 0, :, :] + 2.03211 * shifted[:, 1, :, :]
    return image_rgb.clamp(0.0, 1.0)


def model_to_display(image: Tensor, color_mode: str, uv_offset: float = 0.5) -> Tensor:
    if color_mode.lower() == "yuv":
        return yuv_to_rgb(image, uv_offset=uv_offset)
    return image.clamp(0.0, 1.0)
