# 这个实验在做什么：
# 1. 基于已经训练好的 HiDDeN watermark 模型，单独训练一个独立 stegalyzer。
# 2. 这个检测器不复用主训练里的 adversary，而是单独做 secrecy / steganalysis 实验。
# 3. 典型用途是评估“原图 vs 嵌水印图”是否容易被独立检测器分辨出来。
#
# 用法：
# python exp/exp19_stegalyzer.py --watermark-checkpoint run\hidden_lua_aligned\checkpoints\epoch_001.pt
# python exp/exp19_stegalyzer.py --watermark-checkpoint run\hidden_lua_aligned\checkpoints\epoch_001.pt --image-kind noised --epochs 20

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from train_stegalyzer import main as train_stegalyzer_main


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="运行独立 stegalyzer / secrecy 训练实验。")
    parser.add_argument("--config", type=str, default="configs/hidden_base.yaml", help="基础配置文件路径。")
    parser.add_argument("--watermark-checkpoint", type=str, required=True, help="已训练 watermark 模型的 checkpoint。")
    parser.add_argument("--resume", type=str, default="", help="继续训练独立 stegalyzer 的 checkpoint。")
    parser.add_argument("--epochs", type=int, default=0, help="覆盖独立 stegalyzer 的训练轮数，0 表示沿用配置。")
    parser.add_argument("--batch-size", type=int, default=0, help="覆盖独立 stegalyzer 的 batch size。")
    parser.add_argument("--learning-rate", type=float, default=0.0, help="覆盖独立 stegalyzer 的学习率。")
    parser.add_argument("--feature-depth", type=int, default=0, help="覆盖检测器特征通道数。")
    parser.add_argument("--convolutions", type=int, default=0, help="覆盖检测器卷积层数。")
    parser.add_argument("--save-interval", type=int, default=0, help="覆盖 checkpoint 保存间隔。")
    parser.add_argument("--train-limit", type=int, default=0, help="训练集最多使用多少张 cover 图。")
    parser.add_argument("--val-limit", type=int, default=0, help="验证集最多使用多少张 cover 图。")
    parser.add_argument("--message", type=str, default="", help="固定嵌入消息，不传则每个 batch 随机采样。")
    parser.add_argument(
        "--image-kind",
        type=str,
        default="encoded",
        choices=["encoded", "noised"],
        help="正类使用编码图还是经过 noiser 的图。",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    sys.argv = [
        "train_stegalyzer.py",
        "--config",
        args.config,
        "--name",
        "hidden_exp_stegalyzer",
        "--watermark-checkpoint",
        args.watermark_checkpoint,
        "--image-kind",
        args.image_kind,
    ]
    if args.resume:
        sys.argv.extend(["--resume", args.resume])
    if args.epochs > 0:
        sys.argv.extend(["--epochs", str(args.epochs)])
    if args.batch_size > 0:
        sys.argv.extend(["--batch-size", str(args.batch_size)])
    if args.learning_rate > 0:
        sys.argv.extend(["--learning-rate", str(args.learning_rate)])
    if args.feature_depth > 0:
        sys.argv.extend(["--feature-depth", str(args.feature_depth)])
    if args.convolutions > 0:
        sys.argv.extend(["--convolutions", str(args.convolutions)])
    if args.save_interval > 0:
        sys.argv.extend(["--save-interval", str(args.save_interval)])
    if args.train_limit > 0:
        sys.argv.extend(["--train-limit", str(args.train_limit)])
    if args.val_limit > 0:
        sys.argv.extend(["--val-limit", str(args.val_limit)])
    if args.message:
        sys.argv.extend(["--message", args.message])
    train_stegalyzer_main()


if __name__ == "__main__":
    main()
