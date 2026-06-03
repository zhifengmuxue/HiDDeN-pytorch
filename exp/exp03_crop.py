# 这个实验在做什么：
# 1. 在 crop transmitter 下训练裁剪攻击鲁棒性。
# 2. 主要评估图像只保留局部区域时，解码器能否恢复消息。
# 3. 适合观察 message loss 和 BER 在局部视野破坏下的变化。
#
# 用法：
# python exp/exp03_crop.py --resume run\hidden_exp_identity\checkpoints\epoch_005.pt

from __future__ import annotations

from _common import build_parser, run_experiment


def main() -> None:
    parser = build_parser("运行 HiDDeN crop 鲁棒性实验。")
    args = parser.parse_args()
    run_experiment(args, experiment_name="hidden_exp_crop", noise_type="crop")


if __name__ == "__main__":
    main()
