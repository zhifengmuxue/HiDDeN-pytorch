# 这个实验在做什么：
# 1. 在 jpegn transmitter 下训练实际 JPEG 压缩鲁棒性。
# 2. 这个路径会经过真实 JPEG 编码和解码，速度最慢，但最接近实际压缩攻击。
# 3. 适合在主干已经收敛后再做 finetune。
#
# 用法：
# python exp/exp08_jpegn.py --resume run\hidden_exp_identity\checkpoints\epoch_005.pt

from __future__ import annotations

from _common import build_parser, run_experiment


def main() -> None:
    parser = build_parser("运行 HiDDeN JPEGN 鲁棒性实验。")
    args = parser.parse_args()
    run_experiment(args, experiment_name="hidden_exp_jpegn", noise_type="jpegn")


if __name__ == "__main__":
    main()
