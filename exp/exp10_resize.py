# 这个实验在做什么：
# 1. 在 resize transmitter 下训练缩放鲁棒性。
# 2. 主要评估图像经过空间重采样后，消息还能否稳定恢复。
# 3. 适合作为裁剪和 JPEG 之间的一个几何失真实验。
#
# 用法：
# python exp/exp10_resize.py --resume run\hidden_exp_identity\checkpoints\epoch_005.pt

from __future__ import annotations

from _common import build_parser, run_experiment


def main() -> None:
    parser = build_parser("运行 HiDDeN resize 鲁棒性实验。")
    args = parser.parse_args()
    run_experiment(args, experiment_name="hidden_exp_resize", noise_type="resize")


if __name__ == "__main__":
    main()
