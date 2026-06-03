# 这个实验在做什么：
# 1. 对已经训练好的 checkpoint，在真实 jpegn 路径下做评估。
# 2. 典型用途是：用 jpegu 或 jpegq 训练，再用 jpegn 测试。
# 3. 这是论文里“可导近似训练，真实 JPEG 测试”的关键评估入口。
#
# 用法：
# python exp/exp18_jpegn_eval.py --config configs/hidden_base.yaml --checkpoint run\hidden_exp_jpegu_train\checkpoints\epoch_010.pt
# python exp/exp18_jpegn_eval.py --config configs/hidden_base.yaml --checkpoint run\hidden_exp_jpegq_train\checkpoints\epoch_010.pt --split val

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from eval import main as eval_main


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="在真实 JPEGN 路径下评估指定 checkpoint。")
    parser.add_argument("--config", type=str, default="configs/hidden_base.yaml", help="基础配置文件路径。")
    parser.add_argument("--checkpoint", type=str, required=True, help="要评估的 checkpoint 路径。")
    parser.add_argument("--split", type=str, default="val", choices=["train", "val"], help="评估数据划分。")
    parser.add_argument("--limit", type=int, default=0, help="最多评估多少张图，0 表示全部。")
    parser.add_argument("--batch-size", type=int, default=0, help="评估 batch size，0 表示沿用训练配置。")
    parser.add_argument("--output", type=str, default="", help="评估结果 JSON 路径。")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    sys.argv = [
        "eval.py",
        "--config",
        args.config,
        "--checkpoint",
        args.checkpoint,
        "--split",
        args.split,
        "--noise-type",
        "jpegn",
    ]
    if args.limit > 0:
        sys.argv.extend(["--limit", str(args.limit)])
    if args.batch_size > 0:
        sys.argv.extend(["--batch-size", str(args.batch_size)])
    if args.output:
        sys.argv.extend(["--output", args.output])
    eval_main()


if __name__ == "__main__":
    main()
