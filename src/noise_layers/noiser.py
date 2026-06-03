from __future__ import annotations

import random
from typing import Any

from torch import Tensor, nn

from src.noise_layers.crop import Crop
from src.noise_layers.cropout import Cropout
from src.noise_layers.dropout import Dropout
from src.noise_layers.gaussian_blur import GaussianBlur
from src.noise_layers.identity import Identity
from src.noise_layers.jpeg_compression import JpegCompression


class Noiser(nn.Module):
    def __init__(self, noise_layers: list[nn.Module], selection_mode: str = "fixed") -> None:
        super().__init__()
        self.noise_layers = nn.ModuleList(list(noise_layers))
        self.selection_mode = selection_mode

    def forward(self, encoded_image: Tensor, cover_image: Tensor) -> Tensor:
        if not self.noise_layers:
            return encoded_image
        if self.selection_mode == "random":
            selected_layer = random.choice(list(self.noise_layers))
        else:
            selected_layer = self.noise_layers[0]
        return selected_layer(encoded_image, cover_image)


def _build_noise_layer(layer_type: str, layer_config: dict[str, Any]) -> nn.Module:
    normalized_type = layer_type.lower()
    if normalized_type == "identity":
        return Identity()
    if normalized_type == "gaussian" or normalized_type == "gaussian_blur":
        sigma = float(layer_config.get("transmission_gaussian_sigma", layer_config.get("sigma", layer_config.get("sigma_min", 1.0))))
        sigma_max = float(layer_config.get("sigma_max", sigma))
        kernel_size = int(layer_config.get("kernel_size", 2 * int((2 * sigma_max) + 0.999999) + 1))
        return GaussianBlur(kernel_size=kernel_size, sigma_range=(sigma, sigma_max))
    if normalized_type == "dropout":
        dropout_prob = float(layer_config.get("transmission_dropout", layer_config.get("dropout_prob", 0.4)))
        return Dropout(replace_prob_range=(dropout_prob, dropout_prob))
    if normalized_type == "cropout":
        cropout_ratio = float(layer_config.get("transmission_cropout", layer_config.get("cropout_ratio", 0.4)))
        return Cropout(cropout_ratio_range=(cropout_ratio, cropout_ratio))
    if normalized_type == "crop":
        crop_size = float(layer_config.get("transmission_crop_size", layer_config.get("crop_size", 0.5)))
        return Crop(height_ratio_range=(crop_size, crop_size), width_ratio_range=(crop_size, crop_size))
    if normalized_type in {"jpeg", "jpeg_test", "jpegn", "jpegu", "jpegq", "jpegq+"}:
        return JpegCompression(
            mode=normalized_type,
            jpeg_quality=int(layer_config.get("transmission_jpeg_quality", layer_config.get("transmissionJPEGQuality", 50))),
            jpeg_cutoff=int(layer_config.get("transmission_jpeg_cutoff", layer_config.get("transmissionJPEGCutoff", 5))),
            jpegu_y_dropout=float(layer_config.get("transmission_jpegu_yd", layer_config.get("transmissionJPEGU_yd", 0.0))),
            jpegu_y_cutoff=int(layer_config.get("transmission_jpegu_yc", layer_config.get("transmissionJPEGU_yc", 5))),
            jpegu_uv_dropout=float(layer_config.get("transmission_jpegu_uvd", layer_config.get("transmissionJPEGU_uvd", 0.0))),
            jpegu_uv_cutoff=int(layer_config.get("transmission_jpegu_uvc", layer_config.get("transmissionJPEGU_uvc", 3))),
            jpegq_fix=normalized_type == "jpegq+",
            input_color_mode=str(layer_config.get("input_color_mode", "yuv")),
            uv_offset=float(layer_config.get("uv_offset", 0.5)),
        )
    raise ValueError(f"Unsupported noise layer type: {layer_type}")


def build_noiser(config: dict[str, Any] | None) -> Noiser:
    config = config or {}
    transmission_noise_type = str(config.get("transmission_noise_type", "")).strip().lower()
    if transmission_noise_type:
        return Noiser([_build_noise_layer(transmission_noise_type, config)], selection_mode="fixed")

    include_identity = bool(config.get("include_identity", True))
    layer_configs = list(config.get("layers", []))
    layers: list[nn.Module] = []

    if include_identity:
        layers.append(Identity())
    for layer_config in layer_configs:
        layers.append(_build_noise_layer(str(layer_config["type"]), layer_config))

    if not layers:
        layers.append(Identity())
    return Noiser(layers, selection_mode="random")
