# 这个实验在做什么：
# 1. 在 quantization transmitter 下训练离散化鲁棒性。
# 2. 主要评估像素量化误差对水印恢复的影响。
# 3. 这个实验对应 Lua 原版中的 quantization 噪声路径。
#
# 用法：
# python exp/exp09_quantization.py --resume run\hidden_exp_identity\checkpoints\epoch_005.pt

from __future__ import annotations

from _common import build_parser, run_experiment


def main() -> None:
    parser = build_parser("运行 HiDDeN quantization 鲁棒性实验。")
    args = parser.parse_args()
    run_experiment(args, experiment_name="hidden_exp_quantization", noise_type="quantization")


if __name__ == "__main__":
    main()
