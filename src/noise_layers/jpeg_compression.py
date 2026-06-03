from __future__ import annotations

import io
import math

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch import Tensor, nn

from src.utils import rgb_to_yuv, yuv_to_rgb


def _c(index: int) -> float:
    return 1.0 / math.sqrt(2.0) if index == 0 else 1.0


def _build_dct_filters() -> np.ndarray:
    filters = np.zeros((64, 1, 8, 8), dtype=np.float32)
    for u in range(8):
        for v in range(8):
            for x in range(8):
                for y in range(8):
                    filters[u * 8 + v, 0, x, y] = (
                        0.25
                        * _c(u)
                        * _c(v)
                        * math.cos((2 * (x + 1) - 1) * u * math.pi / 16.0)
                        * math.cos((2 * (y + 1) - 1) * v * math.pi / 16.0)
                    )
    return filters


QMY = np.array(
    [
        [16, 11, 10, 16, 24, 40, 51, 61],
        [12, 12, 14, 19, 26, 58, 60, 55],
        [14, 13, 16, 24, 40, 57, 69, 56],
        [14, 17, 22, 29, 51, 87, 80, 62],
        [18, 22, 37, 56, 68, 109, 103, 77],
        [24, 35, 55, 64, 81, 104, 113, 92],
        [49, 64, 78, 87, 103, 121, 120, 101],
        [72, 92, 95, 98, 112, 100, 103, 99],
    ],
    dtype=np.float32,
)

QMUV = np.array(
    [
        [17, 18, 24, 47, 99, 99, 99, 99],
        [18, 21, 26, 66, 99, 99, 99, 99],
        [24, 26, 56, 99, 99, 99, 99, 99],
        [47, 66, 99, 99, 99, 99, 99, 99],
        [99, 99, 99, 99, 99, 99, 99, 99],
        [99, 99, 99, 99, 99, 99, 99, 99],
        [99, 99, 99, 99, 99, 99, 99, 99],
        [99, 99, 99, 99, 99, 99, 99, 99],
    ],
    dtype=np.float32,
)


def _cutoff_mask(cutoff_bound: int, device: torch.device, dtype: torch.dtype) -> Tensor:
    mask = torch.ones((8, 8), device=device, dtype=dtype)
    start = max(0, min(8, int(cutoff_bound) - 1))
    if start < 8:
        mask[start:, :] = 0.0
        mask[:, start:] = 0.0
    return mask.reshape(1, 64, 1, 1)


def _quantization_matrix(is_y_channel: bool, quality: int) -> np.ndarray:
    matrix = QMY if is_y_channel else QMUV
    if quality < 50:
        scale = 5000.0 / quality
    else:
        scale = 200.0 - 2.0 * quality
    return (scale * matrix + 50.0) / 100.0


def _dropout_matrix(is_y_channel: bool, quality: int) -> np.ndarray:
    quant = np.clip(_quantization_matrix(is_y_channel, quality), 1.0, 128.0)
    cap = 1.0 - np.log(quant) / 7.0
    return np.clip(np.square(cap), 0.1, 0.9).astype(np.float32)


def _tensor_to_pil(image_tensor: Tensor) -> Image.Image:
    array = image_tensor.detach().clamp(0.0, 1.0).permute(1, 2, 0).cpu().numpy()
    return Image.fromarray(np.clip(np.round(array * 255.0), 0, 255).astype(np.uint8))


def _pil_to_tensor(image: Image.Image, device: torch.device, dtype: torch.dtype) -> Tensor:
    array = np.asarray(image, dtype=np.float32) / 255.0
    if array.ndim == 2:
        array = np.repeat(array[:, :, None], 3, axis=2)
    return torch.from_numpy(array).permute(2, 0, 1).to(device=device, dtype=dtype)


def _apply_actual_jpeg(image: Tensor, quality: int, input_color_mode: str, uv_offset: float) -> Tensor:
    if input_color_mode == "yuv" and image.shape[1] == 3:
        rgb_image = yuv_to_rgb(image, uv_offset=uv_offset)
    else:
        rgb_image = image.clamp(0.0, 1.0)

    outputs: list[Tensor] = []
    for sample in rgb_image:
        buffer = io.BytesIO()
        pil_image = _tensor_to_pil(sample)
        pil_image.save(buffer, format="JPEG", quality=quality)
        buffer.seek(0)
        decompressed = Image.open(buffer).convert("RGB")
        outputs.append(_pil_to_tensor(decompressed, device=image.device, dtype=image.dtype))

    stacked = torch.stack(outputs, dim=0)
    if input_color_mode == "yuv" and stacked.shape[1] == 3:
        return rgb_to_yuv(stacked, uv_offset=uv_offset)
    return stacked


class _JpegNondiffSte(torch.autograd.Function):
    @staticmethod
    def forward(ctx: torch.autograd.function.FunctionCtx, image: Tensor, quality: int, input_color_mode: str, uv_offset: float) -> Tensor:
        return _apply_actual_jpeg(image, quality, input_color_mode, uv_offset)

    @staticmethod
    def backward(ctx: torch.autograd.function.FunctionCtx, grad_output: Tensor) -> tuple[Tensor, None, None, None]:
        return grad_output, None, None, None


class JpegCompression(nn.Module):
    def __init__(
        self,
        mode: str = "jpegu",
        jpeg_quality: int = 50,
        jpeg_cutoff: int = 5,
        jpegu_y_dropout: float = 0.0,
        jpegu_y_cutoff: int = 5,
        jpegu_uv_dropout: float = 0.0,
        jpegu_uv_cutoff: int = 3,
        jpegq_fix: bool = False,
        input_color_mode: str = "yuv",
        uv_offset: float = 0.5,
    ) -> None:
        super().__init__()
        self.mode = mode.lower()
        self.jpeg_quality = int(jpeg_quality)
        self.jpeg_cutoff = int(jpeg_cutoff)
        self.jpegu_y_dropout = float(jpegu_y_dropout)
        self.jpegu_y_cutoff = int(jpegu_y_cutoff)
        self.jpegu_uv_dropout = float(jpegu_uv_dropout)
        self.jpegu_uv_cutoff = int(jpegu_uv_cutoff)
        self.jpegq_fix = bool(jpegq_fix)
        self.input_color_mode = input_color_mode.lower()
        self.uv_offset = float(uv_offset)
        self.register_buffer("dct_filters", torch.from_numpy(_build_dct_filters()))

    def _to_working_space(self, image: Tensor) -> Tensor:
        if self.input_color_mode == "yuv" or image.shape[1] != 3:
            return image
        return rgb_to_yuv(image, uv_offset=self.uv_offset)

    def _from_working_space(self, image: Tensor) -> Tensor:
        if self.input_color_mode == "yuv" or image.shape[1] != 3:
            return image.clamp(0.0, 1.0)
        return yuv_to_rgb(image, uv_offset=self.uv_offset)

    def _apply_dct(self, image: Tensor) -> Tensor:
        channels: list[Tensor] = []
        filters = self.dct_filters.to(dtype=image.dtype)
        for channel_index in range(image.shape[1]):
            channel = image[:, channel_index : channel_index + 1, :, :]
            channels.append(F.conv2d(channel, filters, stride=8).unsqueeze(1))
        return torch.cat(channels, dim=1)

    def _apply_idct(self, coeffs: Tensor) -> Tensor:
        channels: list[Tensor] = []
        filters = self.dct_filters.to(dtype=coeffs.dtype)
        for channel_index in range(coeffs.shape[1]):
            channel_coeffs = coeffs[:, channel_index, :, :, :]
            channels.append(F.conv_transpose2d(channel_coeffs, filters, stride=8))
        return torch.cat(channels, dim=1)

    def _apply_dropout_cutoff(self, coeffs: Tensor, dropout_rate: float, cutoff_bound: int) -> Tensor:
        cutoff = _cutoff_mask(cutoff_bound, coeffs.device, coeffs.dtype)
        masked = coeffs * cutoff
        if dropout_rate > 0.0:
            random_mask = torch.bernoulli(torch.full_like(masked, 1.0 - dropout_rate))
            masked = masked * random_mask
        return masked

    def _apply_quality_mask(self, coeffs: Tensor, is_y_channel: bool) -> Tensor:
        dropout = torch.from_numpy(_dropout_matrix(is_y_channel, self.jpeg_quality)).to(device=coeffs.device, dtype=coeffs.dtype)
        random_mask = torch.rand_like(coeffs)
        keep_mask = (random_mask <= dropout.reshape(1, 64, 1, 1)).to(dtype=coeffs.dtype)
        if self.jpegq_fix:
            keep_mask[:, 0, :, :] = 1.0
        return coeffs * keep_mask

    def _compress_differentiable(self, image: Tensor) -> Tensor:
        pad_height = (8 - image.shape[2] % 8) % 8
        pad_width = (8 - image.shape[3] % 8) % 8
        padded = F.pad(image, (0, pad_width, 0, pad_height))
        coeffs = self._apply_dct(padded)

        processed_channels: list[Tensor] = []
        for channel_index in range(coeffs.shape[1]):
            channel_coeffs = coeffs[:, channel_index, :, :, :]
            if self.mode == "jpegq" or self.mode == "jpegq+":
                processed = self._apply_quality_mask(channel_coeffs, is_y_channel=channel_index == 0)
            elif self.mode == "jpegu":
                if channel_index == 0:
                    processed = self._apply_dropout_cutoff(channel_coeffs, self.jpegu_y_dropout, self.jpegu_y_cutoff)
                else:
                    processed = self._apply_dropout_cutoff(channel_coeffs, self.jpegu_uv_dropout, self.jpegu_uv_cutoff)
            else:
                processed = self._apply_dropout_cutoff(channel_coeffs, 0.0, self.jpeg_cutoff)
            processed_channels.append(processed.unsqueeze(1))

        reconstructed = self._apply_idct(torch.cat(processed_channels, dim=1))
        if pad_height > 0:
            reconstructed = reconstructed[:, :, :-pad_height, :]
        if pad_width > 0:
            reconstructed = reconstructed[:, :, :, :-pad_width]
        return reconstructed

    def forward(self, encoded_image: Tensor, _: Tensor) -> Tensor:
        if self.mode == "jpegn":
            return _JpegNondiffSte.apply(encoded_image, self.jpeg_quality, self.input_color_mode, self.uv_offset)

        working = self._to_working_space(encoded_image)
        reconstructed = self._compress_differentiable(working)
        return self._from_working_space(reconstructed)
