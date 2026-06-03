# 用法示例：
# python train_stegalyzer.py --config configs/hidden_base.yaml
# python train_stegalyzer.py --config configs/hidden_base.yaml --watermark-checkpoint run\hidden_lua_aligned\checkpoints\epoch_001.pt
# python train_stegalyzer.py --config configs/hidden_base.yaml --name secrecy_encoded --epochs 20

from __future__ import annotations

import argparse

from src.config import load_config
from src.engine.stegalyzer import StegalyzerTrainer, build_stegalyzer_root, resolve_watermark_checkpoint
from src.utils import find_latest_checkpoint


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="训练独立 stegalyzer，用于 secrecy / steganalysis 实验。")
    parser.add_argument("--config", type=str, default="configs/hidden_base.yaml", help="主 watermark 配置文件路径。")
    parser.add_argument("--watermark-checkpoint", type=str, default="", help="已训练 watermark 模型的 checkpoint。")
    parser.add_argument("--resume", type=str, default="", help="继续训练独立 stegalyzer 的 checkpoint。")
    parser.add_argument("--name", type=str, default="independent_stegalyzer", help="独立 stegalyzer 实验名。")
    parser.add_argument("--epochs", type=int, default=0, help="训练轮数，0 表示沿用主配置 training.epochs。")
    parser.add_argument("--batch-size", type=int, default=0, help="独立 stegalyzer 的 batch size，0 表示沿用主配置。")
    parser.add_argument("--learning-rate", type=float, default=0.0, help="独立 stegalyzer 的学习率，0 表示沿用主配置。")
    parser.add_argument("--feature-depth", type=int, default=0, help="检测器特征通道数，0 表示沿用 adversary_feature_depth。")
    parser.add_argument("--convolutions", type=int, default=0, help="检测器卷积层数，0 表示沿用 adversary_convolutions。")
    parser.add_argument("--save-interval", type=int, default=0, help="checkpoint 保存间隔，0 表示沿用主配置。")
    parser.add_argument("--train-limit", type=int, default=0, help="训练集最多使用多少张 cover 图，0 表示全部。")
    parser.add_argument("--val-limit", type=int, default=0, help="验证集最多使用多少张 cover 图，0 表示全部。")
    parser.add_argument("--message", type=str, default="", help="固定嵌入消息，不传则每个 batch 随机采样。")
    parser.add_argument(
        "--image-kind",
        type=str,
        default="encoded",
        choices=["encoded", "noised"],
        help="stegalyzer 使用编码图还是经过 noiser 的图作为正类。",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    watermark_checkpoint = resolve_watermark_checkpoint(config, args.watermark_checkpoint)
    trainer = StegalyzerTrainer(
        config=config,
        watermark_checkpoint=watermark_checkpoint,
        name=args.name,
        feature_depth=args.feature_depth,
        convolutions=args.convolutions,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        train_limit=args.train_limit,
        val_limit=args.val_limit,
        fixed_message=args.message,
        image_kind=args.image_kind,
    )

    checkpoint_path = args.resume or ""
    if not checkpoint_path:
        latest_checkpoint = find_latest_checkpoint(build_stegalyzer_root(config, args.name) / "checkpoints")
        if latest_checkpoint is not None:
            checkpoint_path = str(latest_checkpoint)

    if checkpoint_path:
        checkpoint = trainer.resume_from_checkpoint(checkpoint_path)
        print(f"已从 stegalyzer checkpoint 恢复训练: {checkpoint_path} (epoch={checkpoint.get('epoch', 0)})")

    epochs = args.epochs if args.epochs > 0 else int(config["training"]["epochs"])
    save_interval = args.save_interval if args.save_interval > 0 else int(config["training"]["save_interval"])
    trainer.fit(epochs=epochs, save_interval=save_interval)


if __name__ == "__main__":
    main()
