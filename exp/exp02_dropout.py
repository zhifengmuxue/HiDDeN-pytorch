# 这个实验在做什么：
# 1. 在 dropout transmitter 下训练消息恢复鲁棒性。
# 2. 主要观察随机像素替换为原图后，消息 BER 能否保持稳定。
# 3. 通常建议从 identity 基线权重继续训练。
#
# 用法：
# python exp/exp02_dropout.py --resume run\hidden_exp_identity\checkpoints\epoch_005.pt

from __future__ import annotations

from _common import build_parser, run_experiment


def main() -> None:
    parser = build_parser("运行 HiDDeN dropout 鲁棒性实验。")
    args = parser.parse_args()
    run_experiment(args, experiment_name="hidden_exp_dropout", noise_type="dropout")


if __name__ == "__main__":
    main()
