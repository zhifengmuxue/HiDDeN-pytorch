# 用法示例：
# python eval_stegalyzer.py --config configs/hidden_base.yaml
# python eval_stegalyzer.py --config configs/hidden_base.yaml --name independent_stegalyzer
# python eval_stegalyzer.py --config configs/hidden_base.yaml --watermark-checkpoint run\hidden_lua_aligned\checkpoints\epoch_001.pt --checkpoint run\hidden_lua_aligned\stegalyzer\independent_stegalyzer\checkpoints\epoch_010.pt

from __future__ import annotations

import argparse
import json
from pathlib import Path

from infer import build_device
from src.config import load_config
from src.engine.stegalyzer import (
    build_cover_dataloader,
    build_frozen_watermark_model,
    build_stegalyzer_model,
    build_stegalyzer_root,
    evaluate_stegalyzer,
    load_stegalyzer_metadata,
    resolve_watermark_checkpoint,
)
from src.utils import find_preferred_checkpoint, load_checkpoint


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="评估独立 stegalyzer，并输出 secrecy 指标。")
    parser.add_argument("--config", type=str, default="configs/hidden_base.yaml", help="主 watermark 配置文件路径。")
    parser.add_argument("--watermark-checkpoint", type=str, default="", help="已训练 watermark 模型的 checkpoint。")
    parser.add_argument("--checkpoint", type=str, default="", help="独立 stegalyzer checkpoint。")
    parser.add_argument("--name", type=str, default="independent_stegalyzer", help="独立 stegalyzer 实验名。")
    parser.add_argument("--split", type=str, default="val", choices=["train", "val"], help="评估数据划分。")
    parser.add_argument("--batch-size", type=int, default=0, help="评估 batch size，0 表示沿用 metadata 或主配置。")
    parser.add_argument("--feature-depth", type=int, default=0, help="检测器特征通道数，0 表示沿用 metadata 或主配置。")
    parser.add_argument("--convolutions", type=int, default=0, help="检测器卷积层数，0 表示沿用 metadata 或主配置。")
    parser.add_argument("--limit", type=int, default=0, help="最多评估多少张 cover 图，0 表示全部。")
    parser.add_argument("--message", type=str, default="", help="固定嵌入消息，不传则使用 metadata 或随机消息。")
    parser.add_argument(
        "--image-kind",
        type=str,
        default="",
        choices=["", "encoded", "noised"],
        help="评估时使用编码图还是 noiser 输出图；默认优先沿用训练 metadata。",
    )
    parser.add_argument("--output", type=str, default="", help="评估结果 JSON 路径。")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    root_dir = build_stegalyzer_root(config, args.name)
    metadata = load_stegalyzer_metadata(root_dir)

    watermark_checkpoint = args.watermark_checkpoint or str(metadata.get("watermark_checkpoint", ""))
    watermark_checkpoint = resolve_watermark_checkpoint(config, watermark_checkpoint)

    stegalyzer_checkpoint = args.checkpoint
    if not stegalyzer_checkpoint:
        resolved_checkpoint = find_preferred_checkpoint(root_dir / "checkpoints")
        if resolved_checkpoint is None:
            raise FileNotFoundError("未找到 stegalyzer checkpoint，请先训练或手动传入 --checkpoint。")
        stegalyzer_checkpoint = str(resolved_checkpoint)

    device = build_device(config)
    batch_size = args.batch_size or int(metadata.get("batch_size", config["training"]["batch_size"]))
    feature_depth = args.feature_depth or int(
        metadata.get("feature_depth", config["model"].get("adversary_feature_depth", 64))
    )
    convolutions = args.convolutions or int(
        metadata.get("convolutions", config["model"].get("adversary_convolutions", 2))
    )
    fixed_message = args.message if args.message else str(metadata.get("fixed_message", ""))
    image_kind = args.image_kind or str(metadata.get("image_kind", "encoded"))

    loader = build_cover_dataloader(
        config=config,
        split=args.split,
        batch_size=batch_size,
        shuffle=False,
        limit=args.limit,
    )
    watermark_model = build_frozen_watermark_model(config, device, watermark_checkpoint)
    stegalyzer = build_stegalyzer_model(config, device, feature_depth=feature_depth, convolutions=convolutions)
    load_checkpoint(stegalyzer_checkpoint, model=stegalyzer, map_location=device)

    metrics = evaluate_stegalyzer(
        stegalyzer=stegalyzer,
        watermark_model=watermark_model,
        loader=loader,
        device=device,
        message_length=int(config["model"]["message_length"]),
        image_kind=image_kind,
        fixed_message=fixed_message,
    )

    result = {
        "task": "stegalyzer_secrecy",
        "watermark_checkpoint": str(Path(watermark_checkpoint).resolve()),
        "stegalyzer_checkpoint": str(Path(stegalyzer_checkpoint).resolve()),
        "split": args.split,
        "num_pairs": len(loader.dataset),
        "num_samples": len(loader.dataset) * 2,
        "message_length": int(config["model"]["message_length"]),
        "image_size": int(config["dataset"]["image_size"]),
        "image_kind": image_kind,
        "metrics": metrics,
    }

    output_path = Path(args.output) if args.output else (root_dir / "evaluation" / f"{args.split}_metrics.json")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"watermark checkpoint: {watermark_checkpoint}")
    print(f"stegalyzer checkpoint: {stegalyzer_checkpoint}")
    print(f"split: {args.split} ({len(loader.dataset)} pairs)")
    print(f"image_kind: {image_kind}")
    print(f"Detection_Accuracy: {metrics['Detection_Accuracy']:.6f}")
    print(f"Detection_Error: {metrics['Detection_Error']:.6f}")
    print(f"cover_TN: {metrics['cover_TN']:.6f}")
    print(f"stego_TP: {metrics['stego_TP']:.6f}")
    print(f"评估结果已保存: {output_path}")


if __name__ == "__main__":
    main()
