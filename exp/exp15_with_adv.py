# 这个实验在做什么：
# 1. 显式保留 adversarial training，使用默认 adversary_gradient_scale=0.1。
# 2. 主要用于和 no_adv 实验做一一对应的消融对比。
# 3. 建议与 exp14_no_adv.py 使用相同训练轮数和数据设置。
#
# 用法：
# python exp/exp15_with_adv.py
# python exp/exp15_with_adv.py --resume run\hidden_exp_identity\checkpoints\epoch_005.pt

from __future__ import annotations

from _common import build_parser, run_experiment


def main() -> None:
    parser = build_parser("运行 HiDDeN 含 adversary 的对照实验。")
    args = parser.parse_args()
    run_experiment(
        args,
        experiment_name="hidden_exp_with_adv",
        noise_type="identity",
        extra_updates={"loss": {"adversary_gradient_scale": 0.1}},
    )


if __name__ == "__main__":
    main()
