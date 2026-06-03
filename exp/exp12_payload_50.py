# 这个实验在做什么：
# 1. 将消息长度固定为 50 bit，构建中等容量的 BPP 扫描点。
# 2. 主要用于观察容量提升后图像质量和消息恢复难度的变化。
# 3. 适合和 10 bit、100 bit 实验一起做 payload 曲线。
#
# 用法：
# python exp/exp12_payload_50.py
# python exp/exp12_payload_50.py --resume run\hidden_exp_identity\checkpoints\epoch_005.pt

from __future__ import annotations

from _common import build_parser, run_experiment


def main() -> None:
    parser = build_parser("运行 HiDDeN 50-bit payload 扫描实验。")
    args = parser.parse_args()
    run_experiment(
        args,
        experiment_name="hidden_exp_payload_50",
        noise_type="identity",
        extra_updates={"model": {"message_length": 50}},
    )


if __name__ == "__main__":
    main()
