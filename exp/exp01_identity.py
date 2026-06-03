# 这个实验在做什么：
# 1. 用 identity transmitter 训练无攻击基线。
# 2. 检查编码器、解码器和判别器主干是否能正常收敛。
# 3. 适合作为后续鲁棒性实验的 warm start 起点。
#
# 用法：
# python exp/exp01_identity.py
# python exp/exp01_identity.py --resume run\hidden_exp_identity\checkpoints\epoch_005.pt

from __future__ import annotations

from _common import build_parser, run_experiment


def main() -> None:
    parser = build_parser("运行 HiDDeN identity 基线实验。")
    args = parser.parse_args()
    run_experiment(args, experiment_name="hidden_exp_identity", noise_type="identity")


if __name__ == "__main__":
    main()
