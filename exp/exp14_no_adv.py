# 这个实验在做什么：
# 1. 显式关闭 adversarial training，将 adversary_gradient_scale 设为 0。
# 2. 主要用于观察不加对抗约束时，PSNR、BER 和 NC 会怎样变化。
# 3. 这是论文里“对抗训练是否改善视觉质量”这一问题的基础消融入口。
#
# 用法：
# python exp/exp14_no_adv.py
# python exp/exp14_no_adv.py --resume run\hidden_exp_identity\checkpoints\epoch_005.pt

from __future__ import annotations

from _common import build_parser, run_experiment


def main() -> None:
    parser = build_parser("运行 HiDDeN 无 adversary 消融实验。")
    args = parser.parse_args()
    run_experiment(
        args,
        experiment_name="hidden_exp_no_adv",
        noise_type="identity",
        extra_updates={"loss": {"adversary_gradient_scale": 0.0}},
    )


if __name__ == "__main__":
    main()
