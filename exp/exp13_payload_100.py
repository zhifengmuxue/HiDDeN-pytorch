# 这个实验在做什么：
# 1. 将消息长度固定为 100 bit，构建较高容量的 BPP 扫描点。
# 2. 主要用于观察高容量下图像失真增加和 BER 恶化的趋势。
# 3. 建议在较低 payload 实验跑通后再启动。
#
# 用法：
# python exp/exp13_payload_100.py
# python exp/exp13_payload_100.py --resume run\hidden_exp_identity\checkpoints\epoch_005.pt

from __future__ import annotations

from _common import build_parser, run_experiment


def main() -> None:
    parser = build_parser("运行 HiDDeN 100-bit payload 扫描实验。")
    args = parser.parse_args()
    run_experiment(
        args,
        experiment_name="hidden_exp_payload_100",
        noise_type="identity",
        extra_updates={"model": {"message_length": 100}},
    )


if __name__ == "__main__":
    main()
