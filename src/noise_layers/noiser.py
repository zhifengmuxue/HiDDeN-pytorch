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
from src.noise_layers.quantization import Quantization
from src.noise_layers.resize import Resize


class Noiser(nn.Module):
    def __init__(self, noise_layers: list[nn.Module], selection_mode: str = "fixed") -> None:
        super().__init__()
        self.noise_layers = nn.ModuleList(list(noise_layers))
        self.selection_mode = selection_mode
        self.current_index = 0

    def advance_selection(self) -> None:
        if self.selection_mode == "round_robin" and self.noise_layers:
            self.current_index = (self.current_index + 1) % len(self.noise_layers)

    def forward(self, encoded_image: Tensor, cover_image: Tensor) -> Tensor:
        if not self.noise_layers:
            return encoded_image
        if self.selection_mode == "random":
            selected_layer = random.choice(list(self.noise_layers))
        elif self.selection_mode == "round_robin":
            selected_layer = self.noise_layers[self.current_index]
        else:
            selected_layer = self.noise_layers[0]
        return selected_layer(encoded_image, cover_image)


class SequentialNoise(nn.Module):
    def __init__(self, noise_layers: list[nn.Module]) -> None:
        super().__init__()
        self.noise_layers = nn.ModuleList(list(noise_layers))

    def forward(self, encoded_image: Tensor, cover_image: Tensor) -> Tensor:
        current = encoded_image
        for layer in self.noise_layers:
            current = layer(current, cover_image)
        return current


def _normalize_crop_size(crop_size: float, image_size: int | None) -> float:
    if crop_size <= 1.0:
        return crop_size
    if image_size is None or image_size <= 0:
        return min(1.0, crop_size)
    return min(1.0, crop_size / float(image_size))


def _merge_layer_config(base_config: dict[str, Any], overrides: dict[str, Any]) -> dict[str, Any]:
    merged = dict(base_config)
    merged.update(overrides)
    return merged


def _build_combined_recipe(recipe: str, base_config: dict[str, Any]) -> list[dict[str, Any]]:
    normalized_recipe = recipe.strip().lower()
    recipe_options: dict[str, list[dict[str, Any]]] = {
        "all_noise": [
            {"transmission_noise_type": "identity"},
            {"transmission_noise_type": "dropout", "transmission_dropout": 0.3},
            {"transmission_noise_type": "dropout", "transmission_dropout": 0.7},
            {"transmission_noise_type": "cropout", "transmission_cropout": 0.3},
            {"transmission_noise_type": "cropout", "transmission_cropout": 0.7},
            {"transmission_noise_type": "crop", "transmission_crop_size": 0.3},
            {"transmission_noise_type": "crop", "transmission_crop_size": 0.7},
            {"transmission_noise_type": "gaussian", "transmission_gaussian_sigma": 2.0},
            {"transmission_noise_type": "gaussian", "transmission_gaussian_sigma": 4.0},
            {
                "transmission_noise_type": "jpegu",
                "transmission_jpegu_yd": 0.0,
                "transmission_jpegu_yc": 5,
                "transmission_jpegu_uvd": 0.0,
                "transmission_jpegu_uvc": 3,
            },
            {"transmission_noise_type": "jpegq", "transmission_jpeg_quality": 90},
        ],
        "crop_drop": [
            {"transmission_noise_type": "identity"},
            {"transmission_noise_type": "cropsize", "transmission_crop_size": 24},
            {"transmission_noise_type": "dropoutcrop", "transmission_crop_size": 24, "transmission_dropout": 0.6},
        ],
        "jpeg_combined": [
            {"transmission_noise_type": "identity"},
            {"transmission_noise_type": "jpegq", "transmission_jpeg_quality": 50},
            {
                "transmission_noise_type": "jpegu",
                "transmission_jpegu_yd": 0.0,
                "transmission_jpegu_yc": 5,
                "transmission_jpegu_uvd": 0.0,
                "transmission_jpegu_uvc": 3,
            },
        ],
        "gaussian_combined": [
            {"transmission_noise_type": "identity"},
            {"transmission_noise_type": "gaussian", "transmission_gaussian_sigma": 2.0},
            {"transmission_noise_type": "gaussian", "transmission_gaussian_sigma": 4.0},
        ],
        "crop+drop": [
            {"transmission_noise_type": "identity"},
            {"transmission_noise_type": "cropsize", "transmission_crop_size": 24},
            {"transmission_noise_type": "dropout", "transmission_dropout": 0.5},
        ],
        "resize": [
            {"transmission_noise_type": "identity"},
            {"transmission_noise_type": "resize", "transmission_outsize": 64},
            {"transmission_noise_type": "resize", "transmission_outsize": 80},
            {"transmission_noise_type": "resize", "transmission_outsize": 96},
            {"transmission_noise_type": "resize", "transmission_outsize": 112},
            {"transmission_noise_type": "resize", "transmission_outsize": 144},
            {"transmission_noise_type": "resize", "transmission_outsize": 160},
            {"transmission_noise_type": "resize", "transmission_outsize": 176},
            {"transmission_noise_type": "resize", "transmission_outsize": 192},
            {"transmission_noise_type": "resize", "transmission_outsize": 208},
            {"transmission_noise_type": "resize", "transmission_outsize": 224},
            {"transmission_noise_type": "resize", "transmission_outsize": 240},
            {"transmission_noise_type": "resize", "transmission_outsize": 256},
        ],
    }
    if normalized_recipe not in recipe_options:
        raise ValueError(f"Unsupported combined transmitter recipe: {recipe}")
    return [_merge_layer_config(base_config, option) for option in recipe_options[normalized_recipe]]


def _build_concatenated_recipe(recipe: str, base_config: dict[str, Any]) -> list[dict[str, Any]]:
    single_transmitters: dict[str, dict[str, Any]] = {
        "dropout0.8": {"transmission_noise_type": "dropout", "transmission_dropout": 0.8},
        "cropout0.8": {"transmission_noise_type": "cropout", "transmission_cropout": 0.8},
        "crop0.8": {"transmission_noise_type": "crop", "transmission_crop_size": 0.8},
        "gaussian2": {"transmission_noise_type": "gaussian", "transmission_gaussian_sigma": 2.0},
        "jpegn": {"transmission_noise_type": "jpegn", "transmission_jpeg_quality": 90},
    }
    parts = [part.strip().lower() for part in recipe.split("_") if part.strip()]
    if len(parts) != 2:
        raise ValueError(f"Concatenated transmitter recipe must contain exactly two parts: {recipe}")
    if parts[0] == parts[1]:
        raise ValueError(f"Concatenated transmitter recipe must combine two different noise types: {recipe}")
    layers: list[dict[str, Any]] = []
    for part in parts:
        if part not in single_transmitters:
            raise ValueError(f"Unsupported concatenated transmitter part: {part}")
        layers.append(_merge_layer_config(base_config, single_transmitters[part]))
    return layers


def _build_noise_layer(layer_type: str, layer_config: dict[str, Any]) -> nn.Module:
    normalized_type = layer_type.lower()
    image_size = int(layer_config.get("image_size", 0) or 0)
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
    if normalized_type == "crop" or normalized_type == "cropsize":
        crop_size = float(layer_config.get("transmission_crop_size", layer_config.get("crop_size", 0.5)))
        crop_size = _normalize_crop_size(crop_size, image_size)
        return Crop(height_ratio_range=(crop_size, crop_size), width_ratio_range=(crop_size, crop_size))
    if normalized_type == "dropoutcrop":
        dropout_prob = float(layer_config.get("transmission_dropout", layer_config.get("dropout_prob", 0.4)))
        crop_size = float(layer_config.get("transmission_crop_size", layer_config.get("crop_size", 0.5)))
        crop_size = _normalize_crop_size(crop_size, image_size)
        return SequentialNoise(
            [
                Dropout(replace_prob_range=(dropout_prob, dropout_prob)),
                Crop(height_ratio_range=(crop_size, crop_size), width_ratio_range=(crop_size, crop_size)),
            ]
        )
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
    if normalized_type == "cropjpeg":
        crop_size = _normalize_crop_size(0.5, image_size)
        return SequentialNoise(
            [
                JpegCompression(
                    mode="jpegu",
                    jpeg_quality=int(layer_config.get("transmission_jpeg_quality", layer_config.get("transmissionJPEGQuality", 50))),
                    jpeg_cutoff=int(layer_config.get("transmission_jpeg_cutoff", layer_config.get("transmissionJPEGCutoff", 5))),
                    jpegu_y_dropout=float(layer_config.get("transmission_jpegu_yd", layer_config.get("transmissionJPEGU_yd", 0.0))),
                    jpegu_y_cutoff=int(layer_config.get("transmission_jpegu_yc", layer_config.get("transmissionJPEGU_yc", 5))),
                    jpegu_uv_dropout=float(layer_config.get("transmission_jpegu_uvd", layer_config.get("transmissionJPEGU_uvd", 0.0))),
                    jpegu_uv_cutoff=int(layer_config.get("transmission_jpegu_uvc", layer_config.get("transmissionJPEGU_uvc", 3))),
                    input_color_mode=str(layer_config.get("input_color_mode", "yuv")),
                    uv_offset=float(layer_config.get("uv_offset", 0.5)),
                ),
                Crop(height_ratio_range=(crop_size, crop_size), width_ratio_range=(crop_size, crop_size)),
            ]
        )
    if normalized_type == "quantization":
        return Quantization()
    if normalized_type == "resize":
        out_size = int(layer_config.get("transmission_outsize", layer_config.get("transmissionOutsize", image_size or 128)))
        return Resize(out_size)
    raise ValueError(f"Unsupported noise layer type: {layer_type}")


def build_noiser(config: dict[str, Any] | None) -> Noiser:
    config = config or {}
    transmission_noise_type = str(config.get("transmission_noise_type", "")).strip().lower()
    if transmission_noise_type:
        recipe_name = str(
            config.get("transmission_recipe", config.get("transmission_noise_recipe", config.get("recipe", "")))
        ).strip()
        if transmission_noise_type == "combined":
            recipe_configs = _build_combined_recipe(recipe_name or "all_noise", config)
            layers = [_build_noise_layer(str(layer_config["transmission_noise_type"]), layer_config) for layer_config in recipe_configs]
            return Noiser(layers, selection_mode="round_robin")
        if transmission_noise_type == "concatenated":
            recipe_configs = _build_concatenated_recipe(recipe_name, config)
            return Noiser(
                [SequentialNoise([_build_noise_layer(str(layer_config["transmission_noise_type"]), layer_config) for layer_config in recipe_configs])],
                selection_mode="fixed",
            )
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
