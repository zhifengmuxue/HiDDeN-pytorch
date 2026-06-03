# 这个实验在做什么：
# 1. 用 jpegu 作为可导近似 JPEG 路径训练模型。
# 2. 这是当前最接近 Lua 原版 JPEG 训练语义的推荐入口。
# 3. 训练完成后，建议再用 exp18_jpegn_eval.py 在真实 JPEG 路径下测试。
#
# 用法：
# python exp/exp16_jpegu_train.py
# python exp/exp16_jpegu_train.py --resume run\hidden_exp_identity\checkpoints\epoch_005.pt

from __future__ import annotations

from _common import build_parser, run_experiment


def main() -> None:
    parser = build_parser("运行 HiDDeN JPEGU 近似训练实验。")
    args = parser.parse_args()
    run_experiment(args, experiment_name="hidden_exp_jpegu_train", noise_type="jpegu")


if __name__ == "__main__":
    main()
