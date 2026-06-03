# 这个实验在做什么：
# 1. 在 jpegq transmitter 下训练基于量化矩阵的频域 dropout 鲁棒性。
# 2. 主要观察量化强度变化对 BER 和 PSNR 的影响。
# 3. 适合和 jpegu 实验做横向对比。
#
# 用法：
# python exp/exp07_jpegq.py --resume run\hidden_exp_identity\checkpoints\epoch_005.pt

from __future__ import annotations

from _common import build_parser, run_experiment


def main() -> None:
    parser = build_parser("运行 HiDDeN JPEGQ 鲁棒性实验。")
    args = parser.parse_args()
    run_experiment(args, experiment_name="hidden_exp_jpegq", noise_type="jpegq")


if __name__ == "__main__":
    main()
