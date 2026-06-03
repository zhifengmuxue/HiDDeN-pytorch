from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import load_config
from src.engine.trainer import Trainer
from src.utils import find_latest_checkpoint


def build_parser(description: str) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--config", type=str, default="configs/hidden_base.yaml", help="基础配置文件路径。")
    parser.add_argument("--resume", type=str, default="", help="继续训练的 checkpoint 路径。")
    parser.add_argument("--epochs", type=int, default=0, help="覆盖配置中的总训练轮数，0 表示不覆盖。")
    parser.add_argument("--batch-size", type=int, default=0, help="覆盖配置中的 batch size，0 表示不覆盖。")
    parser.add_argument("--learning-rate", type=float, default=0.0, help="覆盖配置中的学习率，0 表示不覆盖。")
    parser.add_argument("--message-length", type=int, default=0, help="覆盖配置中的消息长度，0 表示不覆盖。")
    parser.add_argument(
        "--adversary-gradient-scale",
        type=float,
        default=float("nan"),
        help="覆盖配置中的 adversary_gradient_scale，默认不覆盖。",
    )
    parser.add_argument("--device", type=str, default="", help="覆盖配置中的设备，例如 cuda 或 cpu。")
    return parser


def _deep_update(target: dict[str, Any], updates: dict[str, Any]) -> None:
    for key, value in updates.items():
        if isinstance(value, dict) and isinstance(target.get(key), dict):
            _deep_update(target[key], value)
        else:
            target[key] = value


def run_experiment(
    args: argparse.Namespace,
    experiment_name: str,
    noise_type: str,
    extra_updates: dict[str, Any] | None = None,
) -> None:
    config = load_config(args.config)
    config["experiment"]["name"] = experiment_name
    config.setdefault("noise", {})
    config["noise"]["transmission_noise_type"] = noise_type

    if args.epochs > 0:
        config["training"]["epochs"] = int(args.epochs)
    if args.batch_size > 0:
        config["training"]["batch_size"] = int(args.batch_size)
    if args.learning_rate > 0:
        config["training"]["learning_rate"] = float(args.learning_rate)
    if args.message_length > 0:
        config["model"]["message_length"] = int(args.message_length)
    if args.adversary_gradient_scale == args.adversary_gradient_scale:
        config["loss"]["adversary_gradient_scale"] = float(args.adversary_gradient_scale)
    if args.device:
        config["experiment"]["device"] = args.device
    if extra_updates:
        _deep_update(config, extra_updates)

    trainer = Trainer(config)
    checkpoint_path = args.resume or ""
    if not checkpoint_path:
        latest_checkpoint = find_latest_checkpoint(trainer.checkpoint_dir)
        if latest_checkpoint is not None:
            checkpoint_path = str(latest_checkpoint)

    if checkpoint_path:
        checkpoint = trainer.resume_from_checkpoint(checkpoint_path)
        print(f"已从 checkpoint 恢复训练: {checkpoint_path} (epoch={checkpoint.get('epoch', 0)})")

    print(f"开始实验: {experiment_name}")
    print(f"噪声类型: {noise_type}")
    trainer.fit()
