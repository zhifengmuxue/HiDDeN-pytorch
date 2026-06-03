# 这个实验在做什么：
# 1. 在 cropout transmitter 下训练遮挡恢复能力。
# 2. 主要评估局部区域被原图覆盖后，模型还能恢复多少消息。
# 3. 这个实验和论文中的遮挡类攻击最接近。
#
# 用法：
# python exp/exp04_cropout.py --resume run\hidden_exp_identity\checkpoints\epoch_005.pt

from __future__ import annotations

from _common import build_parser, run_experiment


def main() -> None:
    parser = build_parser("运行 HiDDeN cropout 鲁棒性实验。")
    args = parser.parse_args()
    run_experiment(args, experiment_name="hidden_exp_cropout", noise_type="cropout")


if __name__ == "__main__":
    main()
