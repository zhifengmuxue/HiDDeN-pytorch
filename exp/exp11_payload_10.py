# 这个实验在做什么：
# 1. 将消息长度固定为 10 bit，构建低 BPP 容量基线。
# 2. 主要用于观察低容量下的 PSNR、BER 和 NC 表现。
# 3. 适合和更高 payload 实验做容量-失真-恢复能力对照。
#
# 用法：
# python exp/exp11_payload_10.py
# python exp/exp11_payload_10.py --resume run\hidden_exp_identity\checkpoints\epoch_005.pt

from __future__ import annotations

from _common import build_parser, run_experiment


def main() -> None:
    parser = build_parser("运行 HiDDeN 10-bit payload 扫描实验。")
    args = parser.parse_args()
    run_experiment(
        args,
        experiment_name="hidden_exp_payload_10",
        noise_type="identity",
        extra_updates={"model": {"message_length": 10}},
    )


if __name__ == "__main__":
    main()
