from __future__ import annotations

import argparse

from src.config import load_config
from src.engine.trainer import Trainer
from src.utils import find_latest_checkpoint


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="训练图像水印模型。")
    parser.add_argument(
        "--config",
        type=str,
        default="configs/hidden_base.yaml",
        help="实验配置文件路径。",
    )
    parser.add_argument(
        "--resume",
        type=str,
        default="",
        help="要恢复训练的 checkpoint 路径。",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    trainer = Trainer(config)
    checkpoint_path = args.resume or ""
    if not checkpoint_path:
        latest_checkpoint = find_latest_checkpoint(trainer.checkpoint_dir)
        if latest_checkpoint is not None:
            checkpoint_path = str(latest_checkpoint)

    if checkpoint_path:
        checkpoint = trainer.resume_from_checkpoint(checkpoint_path)
        print(f"已从 checkpoint 恢复训练: {checkpoint_path} (epoch={checkpoint.get('epoch', 0)})")
    trainer.fit()


if __name__ == "__main__":
    main()
