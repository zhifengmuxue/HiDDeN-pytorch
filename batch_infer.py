# 用法示例：
# python batch_infer.py --config configs/hidden_base.yaml --input-dir dataset\train2014 --limit 10
# python batch_infer.py --config configs/hidden_base.yaml --input-dir dataset\train2014 --message 010101010101010101010101010101
# python batch_infer.py --config configs/hidden_base.yaml --input-dir dataset\train2014 --pattern *.jpg --checkpoint run\hidden_baseline\checkpoints\epoch_010.pt

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torchvision.utils import save_image

from infer import build_device, build_message_tensor, build_model, build_output_dir, load_image
from src.config import load_config
from src.utils import find_preferred_checkpoint, load_checkpoint, model_to_display


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="批量为图片加水印并解码消息。")
    parser.add_argument("--config", type=str, default="configs/hidden_base.yaml", help="实验配置文件路径。")
    parser.add_argument("--input-dir", type=str, required=True, help="输入图片目录。")
    parser.add_argument("--checkpoint", type=str, default="", help="checkpoint 路径，不传则自动加载最新断点。")
    parser.add_argument("--message", type=str, default="", help="要嵌入的二进制消息，例如 010011。")
    parser.add_argument("--keep-size", action="store_true", help="保持输入图片原始尺寸，不缩放到 image_size。")
    parser.add_argument("--output-dir", type=str, default="", help="输出目录，不传则写入 run/<实验名>/batch_inference。")
    parser.add_argument("--pattern", type=str, default="*", help="文件匹配模式，例如 *.jpg。")
    parser.add_argument("--limit", type=int, default=0, help="最多处理多少张图，0 表示全部处理。")
    return parser.parse_args()


def resolve_checkpoint_path(config: dict, checkpoint_path: str) -> str:
    if checkpoint_path:
        return checkpoint_path
    resolved_checkpoint = find_preferred_checkpoint(Path(config["paths"]["run_root"]) / config["experiment"]["name"] / "checkpoints")
    if resolved_checkpoint is None:
        raise FileNotFoundError("未找到可用 checkpoint，请先训练模型或手动传入 --checkpoint。")
    return str(resolved_checkpoint)


def collect_images(input_dir: str | Path, pattern: str, limit: int) -> list[Path]:
    root = Path(input_dir)
    if not root.exists():
        raise FileNotFoundError(f"输入目录不存在：{root}")

    candidates = sorted(path for path in root.rglob(pattern) if path.suffix.lower() in IMAGE_EXTENSIONS)
    if limit > 0:
        candidates = candidates[:limit]
    if not candidates:
        raise FileNotFoundError(f"目录中未找到匹配图片：{root}")
    return candidates


def build_batch_output_dir(config: dict, output_dir: str) -> Path:
    if output_dir:
        return Path(output_dir)
    return build_output_dir(config, "") / "batch"


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    device = build_device(config)
    image_size = int(config["dataset"]["image_size"])
    message_length = int(config["model"]["message_length"])
    color_mode = str(config["dataset"].get("color_mode", "rgb")).lower()
    uv_offset = float(config["dataset"].get("uv_offset", 0.5))

    model = build_model(config, device)
    checkpoint_path = resolve_checkpoint_path(config, args.checkpoint)
    load_checkpoint(checkpoint_path, model=model, map_location=device)
    model.eval()

    output_dir = build_batch_output_dir(config, args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    image_paths = collect_images(args.input_dir, args.pattern, args.limit)

    summary: list[dict[str, object]] = []
    total_bit_errors = 0

    for index, image_path in enumerate(image_paths, start=1):
        image_tensor, _ = load_image(image_path, image_size, color_mode=color_mode, uv_offset=uv_offset, keep_size=args.keep_size)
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

        stem = image_path.stem
        watermarked_path = output_dir / f"{stem}_watermarked.png"
        diff_path = output_dir / f"{stem}_diff.png"
        preview_path = output_dir / f"{stem}_preview.png"

        save_image(display_encoded, str(watermarked_path))
        save_image(difference_vis.cpu(), str(diff_path))
        save_image(preview, str(preview_path), nrow=3)

        decoded_bits = "".join(str(int(bit)) for bit in decoded_message.squeeze(0).cpu().tolist())
        bit_errors = sum(src != dst for src, dst in zip(input_message, decoded_bits))
        total_bit_errors += bit_errors

        summary.append(
            {
                "input_image": str(image_path.resolve()),
                "input_message": input_message,
                "decoded_message": decoded_bits,
                "bit_errors": bit_errors,
                "watermarked_image": str(watermarked_path.resolve()),
                "difference_image": str(diff_path.resolve()),
                "preview_image": str(preview_path.resolve()),
            }
        )
        print(f"[{index}/{len(image_paths)}] 已处理: {image_path.name}，错误比特数: {bit_errors}")

    summary_path = output_dir / "batch_result.json"
    result = {
        "checkpoint": str(Path(checkpoint_path).resolve()),
        "image_size": image_size,
        "image_count": len(image_paths),
        "average_bit_errors": total_bit_errors / len(image_paths),
        "items": summary,
    }
    summary_path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"已加载 checkpoint: {checkpoint_path}")
    print(f"共处理图片: {len(image_paths)}")
    print(f"平均错误比特数: {result['average_bit_errors']:.4f}")
    print(f"批量结果已保存: {summary_path}")


if __name__ == "__main__":
    main()
