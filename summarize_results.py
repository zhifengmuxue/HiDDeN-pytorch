# 用法示例：
# python summarize_results.py
# python summarize_results.py --split val
# python summarize_results.py --output-md run\summary\robustness_table.md --output-csv run\summary\robustness_table.csv

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any


DEFAULT_COLUMNS = [
    "experiment",
    "label",
    "split",
    "eval_noise_type",
    "message_length",
    "image_size",
    "adversary_gradient_scale",
    "BPP",
    "PSNR",
    "image_PSNR_Y",
    "image_PSNR_U",
    "image_PSNR_V",
    "Bit_Accuracy",
    "message_BER",
    "message_NC",
    "Detection_Accuracy",
    "Detection_Error",
    "checkpoint",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="汇总多个实验目录下的 evaluation JSON，并生成 Markdown/CSV 表格。")
    parser.add_argument("--run-root", type=str, default="run", help="实验输出根目录。")
    parser.add_argument("--split", type=str, default="", choices=["", "train", "val"], help="只汇总指定 split。")
    parser.add_argument("--pattern", type=str, default="*_metrics.json", help="evaluation 目录下的文件匹配模式。")
    parser.add_argument(
        "--sort-by",
        type=str,
        default="split,bpp,label",
        help="排序字段，逗号分隔，可选 experiment,label,split,message_length,image_size,bpp,psnr,ber,nc。",
    )
    parser.add_argument("--output-md", type=str, default="", help="Markdown 输出路径。")
    parser.add_argument("--output-csv", type=str, default="", help="CSV 输出路径。")
    return parser.parse_args()


def _infer_label(experiment_name: str) -> str:
    prefix = "hidden_exp_"
    if experiment_name.startswith(prefix):
        return experiment_name[len(prefix) :]
    return experiment_name


def _collect_rows(run_root: Path, split: str, pattern: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for metric_file in sorted(run_root.glob(f"*/evaluation/{pattern}")):
        try:
            payload = json.loads(metric_file.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            print(f"跳过无法解析的文件: {metric_file} ({exc})")
            continue

        row_split = str(payload.get("split", ""))
        if split and row_split != split:
            continue

        experiment_name = metric_file.parents[1].name
        metrics = dict(payload.get("metrics", {}) or {})
        row: dict[str, Any] = {
            "experiment": experiment_name,
            "label": _infer_label(experiment_name),
            "split": row_split,
            "checkpoint": str(payload.get("checkpoint", "")),
            "eval_noise_type": payload.get("eval_noise_type", ""),
            "message_length": payload.get("message_length", ""),
            "image_size": payload.get("image_size", ""),
            "adversary_gradient_scale": payload.get("adversary_gradient_scale", ""),
            "source_json": str(metric_file.resolve()),
        }
        row.update(metrics)
        rows.append(row)
    return rows


def _as_float(value: Any) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return float("inf")


def _as_int(value: Any) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return 10**9


def _sort_rows(rows: list[dict[str, Any]], sort_by: str) -> None:
    alias_map = {
        "experiment": lambda row: str(row.get("experiment", "")),
        "label": lambda row: str(row.get("label", "")),
        "split": lambda row: str(row.get("split", "")),
        "eval_noise_type": lambda row: str(row.get("eval_noise_type", "")),
        "message_length": lambda row: _as_int(row.get("message_length", "")),
        "image_size": lambda row: _as_int(row.get("image_size", "")),
        "adversary_gradient_scale": lambda row: _as_float(row.get("adversary_gradient_scale", "")),
        "bpp": lambda row: _as_float(row.get("BPP", "")),
        "psnr": lambda row: _as_float(row.get("PSNR", "")),
        "ber": lambda row: _as_float(row.get("message_BER", "")),
        "nc": lambda row: _as_float(row.get("message_NC", "")),
    }
    keys = [item.strip().lower() for item in sort_by.split(",") if item.strip()]
    if not keys:
        keys = ["split", "bpp", "label"]

    def build_key(row: dict[str, Any]) -> tuple[Any, ...]:
        values: list[Any] = []
        for key in keys:
            extractor = alias_map.get(key)
            if extractor is None:
                values.append(str(row.get(key, "")))
            else:
                values.append(extractor(row))
        values.append(str(row.get("experiment", "")))
        return tuple(values)

    rows.sort(key=build_key)


def _format_value(value: Any) -> str:
    if isinstance(value, float):
        return f"{value:.6f}"
    return str(value)


def _build_markdown(rows: list[dict[str, Any]], columns: list[str]) -> str:
    if not rows:
        return "# 实验结果汇总\n\n当前未找到匹配的 evaluation 结果。\n"

    lines = [
        "# 实验结果汇总",
        "",
        f"- 实验数: {len(rows)}",
        "",
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join(["---"] * len(columns)) + " |",
    ]
    for row in rows:
        values = [_format_value(row.get(column, "")) for column in columns]
        lines.append("| " + " | ".join(values) + " |")
    lines.append("")
    return "\n".join(lines)


def _write_csv(csv_path: Path, rows: list[dict[str, Any]], columns: list[str]) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns + ["source_json"])
        writer.writeheader()
        for row in rows:
            writer.writerow({name: row.get(name, "") for name in columns + ["source_json"]})


def main() -> None:
    args = parse_args()
    run_root = Path(args.run_root)
    rows = _collect_rows(run_root, args.split, args.pattern)
    _sort_rows(rows, args.sort_by)

    summary_dir = run_root / "summary"
    output_md = Path(args.output_md) if args.output_md else summary_dir / "robustness_table.md"
    output_csv = Path(args.output_csv) if args.output_csv else summary_dir / "robustness_table.csv"

    markdown = _build_markdown(rows, DEFAULT_COLUMNS)
    output_md.parent.mkdir(parents=True, exist_ok=True)
    output_md.write_text(markdown, encoding="utf-8")
    _write_csv(output_csv, rows, DEFAULT_COLUMNS)

    print(f"已汇总实验数: {len(rows)}")
    print(f"Markdown 已保存: {output_md}")
    print(f"CSV 已保存: {output_csv}")


if __name__ == "__main__":
    main()
