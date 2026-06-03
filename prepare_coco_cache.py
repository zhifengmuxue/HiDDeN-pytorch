from __future__ import annotations

import argparse
import json
import random
from datetime import datetime
from pathlib import Path

import torch
from PIL import Image
from torchvision import transforms
from tqdm import tqdm

from src.datasets import collect_image_paths
from src.utils import rgb_to_yuv


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="预生成与 Lua coco_prep.lua 对齐的 COCO 缓存数据。")
    parser.add_argument("--input-dir", type=str, default="dataset/train2014", help="原始 COCO 图片目录。")
    parser.add_argument(
        "--save-prefix",
        type=str,
        default="dataset/cache/yuv_",
        help="缓存文件前缀，最终会生成 *_coco_train.pt / *_coco_dev.pt / *_coco_test.pt / *_coco_debug.pt。",
    )
    parser.add_argument("--train-size", type=int, default=10000, help="训练集样本数。")
    parser.add_argument("--dev-size", type=int, default=1000, help="开发集样本数。")
    parser.add_argument("--test-size", type=int, default=1000, help="测试集样本数。")
    parser.add_argument("--debug-size", type=int, default=100, help="调试集样本数。")
    parser.add_argument("--seed", type=int, default=1234, help="随机种子。")
    parser.add_argument("--no-random", action="store_true", help="按排序后的文件顺序截取，而不是随机抽样。")
    parser.add_argument("--image-size", type=int, default=128, help="输出图像边长。")
    parser.add_argument("--channels", type=int, default=3, help="输出通道数，当前仅支持 3。")
    parser.add_argument("--mode", type=str, default="yuv", choices=["rgb", "yuv"], help="缓存色彩空间。")
    parser.add_argument("--uv-offset", type=float, default=0.5, help="YUV 模式下 U/V 偏移量。")
    return parser.parse_args()


def _build_transform(image_size: int) -> transforms.Compose:
    return transforms.Compose([transforms.Resize((image_size, image_size)), transforms.ToTensor()])


def _load_image(image_path: Path, transform: transforms.Compose, mode: str, uv_offset: float) -> torch.Tensor:
    with Image.open(image_path) as image:
        tensor = transform(image.convert("RGB"))
    if mode == "yuv":
        tensor = rgb_to_yuv(tensor.unsqueeze(0), uv_offset=uv_offset).squeeze(0)
    return tensor


def _select_image_paths(image_paths: list[Path], total_size: int, seed: int, no_random: bool) -> list[Path]:
    if len(image_paths) < total_size:
        raise ValueError(f"图片数量不足，至少需要 {total_size} 张，当前仅找到 {len(image_paths)} 张。")
    if no_random:
        return image_paths[:total_size]

    shuffled = list(image_paths)
    random.Random(seed).shuffle(shuffled)
    return shuffled[:total_size]


def _save_split(tensor: torch.Tensor, file_path: Path) -> None:
    file_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(tensor.contiguous(), file_path)


def main() -> None:
    args = parse_args()
    if args.channels != 3:
        raise ValueError("当前仅支持 3 通道图像缓存。")

    input_dir = Path(args.input_dir)
    if not input_dir.exists():
        raise FileNotFoundError(f"输入目录不存在: {input_dir}")

    image_paths = collect_image_paths(input_dir)
    total_size = args.train_size + args.dev_size + args.test_size + args.debug_size
    selected_paths = _select_image_paths(image_paths, total_size, args.seed, args.no_random)

    transform = _build_transform(args.image_size)
    all_data = torch.empty((total_size, args.channels, args.image_size, args.image_size), dtype=torch.float32)

    for index, image_path in enumerate(tqdm(selected_paths, desc="预处理 COCO", unit="img")):
        all_data[index] = _load_image(image_path, transform, args.mode, args.uv_offset)

    save_prefix = Path(args.save_prefix)
    prefix_parent = save_prefix.parent
    prefix_stem = save_prefix.name

    slice_index = 0
    split_sizes = {
        "train": args.train_size,
        "dev": args.dev_size,
        "test": args.test_size,
        "debug": args.debug_size,
    }
    for split_name, split_size in split_sizes.items():
        split_tensor = all_data[slice_index : slice_index + split_size].clone()
        _save_split(split_tensor, prefix_parent / f"{prefix_stem}coco_{split_name}.pt")
        slice_index += split_size

    info = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "input_dir": str(input_dir),
        "save_prefix": str(save_prefix),
        "seed": args.seed,
        "no_random": args.no_random,
        "image_size": args.image_size,
        "channels": args.channels,
        "mode": args.mode,
        "uv_offset": args.uv_offset,
        "split_sizes": split_sizes,
        "source_count": len(image_paths),
        "selected_example_files": [str(path) for path in selected_paths[:10]],
    }
    info_path = prefix_parent / f"{prefix_stem}coco_dataset_info.json"
    info_path.write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")

    print("缓存生成完成:")
    for split_name in split_sizes:
        print(prefix_parent / f"{prefix_stem}coco_{split_name}.pt")
    print(info_path)


if __name__ == "__main__":
    main()
