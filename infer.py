# 用法示例：
# python infer.py --config configs/hidden_base.yaml --input dataset\train2014\example.jpg
# python infer.py --config configs/hidden_base.yaml --input dataset\train2014\example.jpg --message 010101010101010101010101010101
# python infer.py --config configs/hidden_base.yaml --input dataset\train2014\example.jpg --checkpoint run\hidden_baseline\checkpoints\epoch_010.pt

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any

import torch
from PIL import Image
from torchvision import transforms
from torchvision.utils import save_image

from src.config import load_config
from src.models import HiddenModel
from src.utils import find_preferred_checkpoint, load_checkpoint, model_to_display, rgb_to_yuv


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="单张图片加水印并解码消息。")
    parser.add_argument("--config", type=str, default="configs/hidden_base.yaml", help="实验配置文件路径。")
    parser.add_argument("--input", type=str, required=True, help="输入图片路径。")
    parser.add_argument("--checkpoint", type=str, default="", help="checkpoint 路径，不传则自动加载最新断点。")
    parser.add_argument("--message", type=str, default="", help="要嵌入的二进制消息，例如 010011。")
    parser.add_argument("--keep-size", action="store_true", help="保持输入图片原始尺寸，不缩放到 image_size。")
    parser.add_argument("--output-dir", type=str, default="", help="输出目录，不传则写入 run/<实验名>/inference。")
    return parser.parse_args()


def build_device(config: dict) -> torch.device:
    requested_device = str(config["experiment"].get("device", "cuda"))
    if requested_device == "cuda" and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def build_model(config: dict, device: torch.device) -> HiddenModel:
    model_cfg = config["model"]
    dataset_cfg = config["dataset"]
    noise_config = dict(config.get("noise", {}) or {})
    noise_config.setdefault("image_size", int(dataset_cfg["image_size"]))
    noise_config.setdefault("input_color_mode", str(dataset_cfg.get("color_mode", "rgb")).lower())
    noise_config.setdefault("uv_offset", float(dataset_cfg.get("uv_offset", 0.5)))
    model = HiddenModel(
        message_length=int(model_cfg["message_length"]),
        encoder_feature_depth=int(model_cfg.get("encoder_feature_depth", model_cfg.get("encoder_channels", 64))),
        encoder_pre_message_convolutions=int(
            model_cfg.get("encoder_pre_message_convolutions", model_cfg.get("encoder_blocks", 4) - 1)
        ),
        encoder_post_message_convolutions=int(model_cfg.get("encoder_post_message_convolutions", 1)),
        decoder_feature_depth=int(model_cfg.get("decoder_feature_depth", model_cfg.get("decoder_channels", 64))),
        decoder_convolutions=int(model_cfg.get("decoder_convolutions", model_cfg.get("decoder_blocks", 7) - 1)),
        adversary_feature_depth=int(model_cfg.get("adversary_feature_depth", model_cfg.get("discriminator_channels", 64))),
        adversary_convolutions=int(
            model_cfg.get("adversary_convolutions", model_cfg.get("discriminator_blocks", 3) - 1)
        ),
        noise_config=noise_config,
    )
    return model.to(device)


def load_image(
    image_path: str | Path,
    image_size: int,
    color_mode: str = "rgb",
    uv_offset: float = 0.5,
    keep_size: bool = False,
) -> tuple[torch.Tensor, Image.Image]:
    path = Path(image_path)
    image = Image.open(path).convert("RGB")
    transform_steps: list[Any] = []
    if not keep_size:
        transform_steps.append(transforms.Resize((image_size, image_size)))
    transform_steps.append(transforms.ToTensor())
    transform = transforms.Compose(transform_steps)
    image_tensor = transform(image).unsqueeze(0)
    if color_mode.lower() == "yuv":
        image_tensor = rgb_to_yuv(image_tensor, uv_offset=uv_offset)
    return image_tensor, image


def build_message_tensor(message: str, message_length: int, device: torch.device) -> tuple[torch.Tensor, str]:
    if message:
        if any(bit not in {"0", "1"} for bit in message):
            raise ValueError("消息只能包含 0 和 1。")
        if len(message) != message_length:
            raise ValueError(f"消息长度必须等于 {message_length}。")
        bit_string = message
    else:
        random.seed()
        bit_string = "".join(random.choice("01") for _ in range(message_length))

    values = [float(bit) for bit in bit_string]
    tensor = torch.tensor(values, dtype=torch.float32, device=device).unsqueeze(0)
    return tensor, bit_string


def build_output_dir(config: dict, output_dir: str) -> Path:
    if output_dir:
        return Path(output_dir)
    run_root = Path(config["paths"]["run_root"])
    experiment_name = str(config["experiment"]["name"])
    return run_root / experiment_name / "inference"


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    device = build_device(config)
    image_size = int(config["dataset"]["image_size"])
    message_length = int(config["model"]["message_length"])
    color_mode = str(config["dataset"].get("color_mode", "rgb")).lower()
    uv_offset = float(config["dataset"].get("uv_offset", 0.5))

    model = build_model(config, device)
    checkpoint_path = args.checkpoint
    if not checkpoint_path:
        resolved_checkpoint = find_preferred_checkpoint(Path(config["paths"]["run_root"]) / config["experiment"]["name"] / "checkpoints")
        if resolved_checkpoint is None:
            raise FileNotFoundError("未找到可用 checkpoint，请先训练模型或手动传入 --checkpoint。")
        checkpoint_path = str(resolved_checkpoint)

    load_checkpoint(checkpoint_path, model=model, map_location=device)
    model.eval()

    output_dir = build_output_dir(config, args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    image_tensor, _ = load_image(args.input, image_size, color_mode=color_mode, uv_offset=uv_offset, keep_size=args.keep_size)
    image_tensor = image_tensor.to(device)
    message_tensor, input_message = build_message_tensor(args.message, message_length, device)

    with torch.no_grad():
        encoded_image = model.encoder(image_tensor, message_tensor)
        decoded_message = model.decode(encoded_image)

    encoded_image_clamped = encoded_image.clamp(0.0, 1.0)
    difference = (encoded_image_clamped - image_tensor).abs()
    difference_vis = difference / difference.max().clamp_min(1e-8)
    display_input = model_to_display(image_tensor.cpu(), color_mode, uv_offset)
    display_encoded = model_to_display(encoded_image_clamped.cpu(), color_mode, uv_offset)
    preview = torch.cat(
        [
            display_input,
            display_encoded,
            difference_vis.cpu(),
        ],
        dim=0,
    )

    input_image_path = Path(args.input)
    stem = input_image_path.stem
    watermarked_path = output_dir / f"{stem}_watermarked.png"
    diff_path = output_dir / f"{stem}_diff.png"
    preview_path = output_dir / f"{stem}_preview.png"
    meta_path = output_dir / f"{stem}_result.json"

    save_image(display_encoded, str(watermarked_path))
    save_image(difference_vis.cpu(), str(diff_path))
    save_image(preview, str(preview_path), nrow=3)

    decoded_bits = "".join(str(int(bit)) for bit in decoded_message.squeeze(0).cpu().tolist())
    bit_errors = sum(src != dst for src, dst in zip(input_message, decoded_bits))

    result = {
        "input_image": str(Path(args.input).resolve()),
        "checkpoint": str(Path(checkpoint_path).resolve()),
        "image_size": image_size,
        "input_message": input_message,
        "decoded_message": decoded_bits,
        "bit_errors": bit_errors,
        "watermarked_image": str(watermarked_path.resolve()),
        "difference_image": str(diff_path.resolve()),
        "preview_image": str(preview_path.resolve()),
    }
    meta_path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"已加载 checkpoint: {checkpoint_path}")
    print(f"输入消息:   {input_message}")
    print(f"解码消息:   {decoded_bits}")
    print(f"错误比特数: {bit_errors}")
    print(f"水印图已保存: {watermarked_path}")
    print(f"差分图已保存: {diff_path}")
    print(f"预览图已保存: {preview_path}")
    print(f"结果信息已保存: {meta_path}")


if __name__ == "__main__":
    main()
