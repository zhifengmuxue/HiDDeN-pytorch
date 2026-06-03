# 这个实验在做什么：
# 1. 在 gaussian_blur transmitter 下训练模糊鲁棒性。
# 2. 主要观察频率细节被抹掉后，消息恢复性能和图像失真之间的权衡。
# 3. 适合作为进入 JPEG 类频域实验前的中间过渡。
#
# 用法：
# python exp/exp05_gaussian.py --resume run\hidden_exp_identity\checkpoints\epoch_005.pt

from __future__ import annotations

from _common import build_parser, run_experiment


def main() -> None:
    parser = build_parser("运行 HiDDeN gaussian_blur 鲁棒性实验。")
    args = parser.parse_args()
    run_experiment(args, experiment_name="hidden_exp_gaussian", noise_type="gaussian_blur")


if __name__ == "__main__":
    main()
