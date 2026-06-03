# 这个实验在做什么：
# 1. 用 jpegq 作为可导量化近似路径训练模型。
# 2. 主要用于和 jpegu 训练结果做横向对比。
# 3. 训练完成后，同样建议再切到真实 jpegn 路径评估。
#
# 用法：
# python exp/exp17_jpegq_train.py
# python exp/exp17_jpegq_train.py --resume run\hidden_exp_identity\checkpoints\epoch_005.pt

from __future__ import annotations

from _common import build_parser, run_experiment


def main() -> None:
    parser = build_parser("运行 HiDDeN JPEGQ 近似训练实验。")
    args = parser.parse_args()
    run_experiment(args, experiment_name="hidden_exp_jpegq_train", noise_type="jpegq")


if __name__ == "__main__":
    main()
