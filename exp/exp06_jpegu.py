# 这个实验在做什么：
# 1. 在 jpegu transmitter 下训练更接近 Lua 原版的 JPEG 频域鲁棒性。
# 2. Y 和 UV 通道会使用不同的 dropout 与 cutoff 参数。
# 3. 这是当前最推荐的作者风格 JPEG 实验入口。
#
# 用法：
# python exp/exp06_jpegu.py --resume run\hidden_exp_identity\checkpoints\epoch_005.pt

from __future__ import annotations

from _common import build_parser, run_experiment


def main() -> None:
    parser = build_parser("运行 HiDDeN JPEGU 鲁棒性实验。")
    args = parser.parse_args()
    run_experiment(args, experiment_name="hidden_exp_jpegu", noise_type="jpegu")


if __name__ == "__main__":
    main()
