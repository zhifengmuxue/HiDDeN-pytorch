# 用法示例：
# python eval.py --config configs/hidden_base.yaml
# python eval.py --config configs/hidden_base.yaml --checkpoint run\hidden_lua_aligned\checkpoints\epoch_001.pt
# python eval.py --config configs/hidden_base.yaml --split train --limit 512
# python eval.py --config configs/hidden_base.yaml --checkpoint run\hidden_exp_jpegu_train\checkpoints\epoch_010.pt --noise-type jpegn

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor
from torch.utils.data import DataLoader
from tqdm import tqdm

from infer import build_device, build_model
from src.config import load_config
from src.datasets import ImageFolderDataset, collect_image_paths
from src.utils import find_preferred_checkpoint, load_checkpoint


MSG_CONFUSION_THRESHOLDS = [0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4]
IMG_CONFUSION_THRESHOLDS = [1.0 / 256, 1.0 / 128, 1.0 / 64, 1.0 / 32, 1.0 / 16, 1.0 / 8, 1.0 / 4]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="按 HiDDeN 原版 tester.lua 风格评估模型。")
    parser.add_argument("--config", type=str, default="configs/hidden_base.yaml", help="实验配置文件路径。")
    parser.add_argument("--checkpoint", type=str, default="", help="checkpoint 路径，不传则自动加载最新断点。")
    parser.add_argument("--split", type=str, default="val", choices=["train", "val"], help="评估数据划分。")
    parser.add_argument("--noise-type", type=str, default="", help="评估时临时覆盖 transmission_noise_type。")
    parser.add_argument("--input-dir", type=str, default="", help="显式指定评估图片目录，传入后忽略 split。")
    parser.add_argument("--limit", type=int, default=0, help="最多评估多少张图，0 表示全部。")
    parser.add_argument("--batch-size", type=int, default=0, help="评估 batch size，0 表示沿用训练配置。")
    parser.add_argument("--output", type=str, default="", help="评估结果 JSON 路径。")
    parser.add_argument("--message", type=str, default="", help="固定消息比特串，不传则每个 batch 随机采样。")
    return parser.parse_args()


def _resolve_checkpoint_path(config: dict[str, Any], checkpoint_path: str) -> str:
    if checkpoint_path:
        return checkpoint_path
    resolved_checkpoint = find_preferred_checkpoint(Path(config["paths"]["run_root"]) / config["experiment"]["name"] / "checkpoints")
    if resolved_checkpoint is None:
        raise FileNotFoundError("未找到可用 checkpoint，请先训练模型或手动传入 --checkpoint。")
    return str(resolved_checkpoint)


def _build_eval_paths(config: dict[str, Any], split: str, input_dir: str, limit: int) -> tuple[Path, list[Path]]:
    dataset_root = Path(config["paths"]["dataset_root"])
    dataset_cfg = config["dataset"]
    train_dir = dataset_root / str(dataset_cfg["train_dir"])
    val_dir = dataset_root / str(dataset_cfg.get("val_dir", "val2014"))

    if input_dir:
        root = Path(input_dir)
        image_paths = collect_image_paths(root)
        if limit > 0:
            image_paths = image_paths[:limit]
        if not image_paths:
            raise FileNotFoundError(f"评估目录中未找到图片: {root}")
        return root, image_paths

    train_paths = collect_image_paths(train_dir)
    if not train_paths:
        raise FileNotFoundError(f"训练目录中未找到图片: {train_dir}")

    if val_dir.exists():
        val_paths = collect_image_paths(val_dir)
        if val_paths and split == "val":
            if limit > 0:
                val_paths = val_paths[:limit]
            return val_dir, val_paths
        if split == "train":
            if limit > 0:
                train_paths = train_paths[:limit]
            return train_dir, train_paths

    shuffled_paths = list(train_paths)
    random.Random(int(config["experiment"]["seed"])).shuffle(shuffled_paths)
    val_count = max(1, int(len(shuffled_paths) * float(dataset_cfg.get("val_split_ratio", 0.05))))
    if val_count >= len(shuffled_paths):
        val_count = max(1, len(shuffled_paths) - 1)
    val_paths = shuffled_paths[:val_count]
    train_subset = shuffled_paths[val_count:]
    selected_paths = val_paths if split == "val" else train_subset
    if limit > 0:
        selected_paths = selected_paths[:limit]
    if not selected_paths:
        raise ValueError("评估集为空，请检查 split 或 limit 设置。")
    return train_dir, selected_paths


def _build_dataloader(config: dict[str, Any], args: argparse.Namespace) -> DataLoader[Tensor]:
    dataset_cfg = config["dataset"]
    batch_size = args.batch_size if args.batch_size > 0 else int(config["training"]["batch_size"])
    root, image_paths = _build_eval_paths(config, args.split, args.input_dir, args.limit)
    dataset = ImageFolderDataset(
        root=root,
        image_size=int(dataset_cfg["image_size"]),
        image_paths=image_paths,
        color_mode=str(dataset_cfg.get("color_mode", "rgb")),
        uv_offset=float(dataset_cfg.get("uv_offset", 0.5)),
    )
    num_workers = int(dataset_cfg.get("num_workers", 0))
    loader_kwargs: dict[str, Any] = {
        "batch_size": batch_size,
        "shuffle": False,
        "num_workers": num_workers,
        "pin_memory": torch.cuda.is_available(),
    }
    if num_workers > 0:
        loader_kwargs["persistent_workers"] = bool(dataset_cfg.get("persistent_workers", True))
        loader_kwargs["prefetch_factor"] = int(dataset_cfg.get("prefetch_factor", 4))
    return DataLoader(dataset, **loader_kwargs)


def _build_messages(message: str, batch_size: int, message_length: int, device: torch.device, seed: int) -> Tensor:
    if message:
        if any(bit not in {"0", "1"} for bit in message):
            raise ValueError("消息只能包含 0 和 1。")
        if len(message) != message_length:
            raise ValueError(f"消息长度必须等于 {message_length}。")
        values = torch.tensor([float(bit) for bit in message], dtype=torch.float32, device=device)
        return values.unsqueeze(0).repeat(batch_size, 1)
    generator = torch.Generator()
    generator.manual_seed(seed)
    return torch.randint(0, 2, (batch_size, message_length), generator=generator).to(device).float()


def _compute_normalized_correlation(message_in: Tensor, message_out: Tensor) -> Tensor:
    centered_in = message_in - 0.5
    centered_out = message_out - 0.5
    numerator = (centered_in * centered_out).sum(dim=1)
    denominator = centered_in.norm(dim=1) * centered_out.norm(dim=1)
    return numerator / denominator.clamp_min(1e-8)


def _compute_psnr_channel(image_in: Tensor, image_out: Tensor, channel_index: int) -> Tensor:
    diff = image_in[:, channel_index : channel_index + 1, :, :] - image_out[:, channel_index : channel_index + 1, :, :]
    mse = diff.square().mean(dim=(1, 2, 3)).clamp_min(1e-12)
    return 20.0 * torch.log10(torch.tensor(1.0, device=image_in.device)) - 10.0 * torch.log10(mse)


def _relative_distortion(original: Tensor, new: Tensor) -> Tensor:
    abs_diff = (original - new).abs()
    return abs_diff.mean() / (original.abs().mean() + 1e-5)


def _init_metric_sums() -> dict[str, float]:
    return {
        "BPP": 0.0,
        "loss": 0.0,
        "PSNR": 0.0,
        "rel_image_distortion": 0.0,
        "image_diff_mean": 0.0,
        "image_diff_max": 0.0,
        "image_diff_var": 0.0,
        "image_diff_L2": 0.0,
        "image_PSNR_Y": 0.0,
        "image_PSNR_U": 0.0,
        "image_PSNR_V": 0.0,
        "rel_message_distortion": 0.0,
        "message_diff_mean": 0.0,
        "message_diff_max": 0.0,
        "message_diff_var": 0.0,
        "message_diff_L2": 0.0,
        "Bit_Accuracy": 0.0,
        "message_BER": 0.0,
        "message_NC": 0.0,
        "Detection_Accuracy": 0.0,
        "Detection_Error": 0.0,
        "adv_loss": 0.0,
        "adv_TP": 0.0,
        "adv_TN": 0.0,
        "bitwise_error": 0.0,
    }


def _update_confusion(confusion: dict[float, float], abs_tensor: Tensor, thresholds: list[float]) -> None:
    for threshold in thresholds:
        confusion[threshold] += float((abs_tensor >= threshold).sum().item())


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    if args.noise_type:
        config.setdefault("noise", {})
        config["noise"]["transmission_noise_type"] = args.noise_type
    device = build_device(config)
    model = build_model(config, device)
    checkpoint_path = _resolve_checkpoint_path(config, args.checkpoint)
    load_checkpoint(checkpoint_path, model=model, map_location=device)
    model.eval()

    loader = _build_dataloader(config, args)
    message_length = int(config["model"]["message_length"])
    image_size = int(config["dataset"]["image_size"])
    eval_noise_type = str(config.get("noise", {}).get("transmission_noise_type", "identity"))
    adversary_gradient_scale = float(
        config["loss"].get("adversary_gradient_scale", config["loss"].get("adversarial_weight", 0.001))
    )
    loss_cfg = config["loss"]
    generated_label = 0
    cover_label = 1
    bpp = float(message_length) / float(image_size * image_size)

    metrics = _init_metric_sums()
    msg_confusion = {threshold: 0.0 for threshold in MSG_CONFUSION_THRESHOLDS}
    img_confusion = {threshold: 0.0 for threshold in IMG_CONFUSION_THRESHOLDS}
    msg_numel = 0
    img_numel = 0
    eval_message_seed = int(config["experiment"]["seed"]) + 10_000

    progress = tqdm(loader, desc=f"eval {args.split}", leave=False)
    with torch.no_grad():
        for step, images in enumerate(progress, start=1):
            images = images.to(device, non_blocking=True)
            messages = _build_messages(args.message, images.size(0), message_length, device, eval_message_seed + step)

            encoded_images, noised_images, decoded_messages = model(images, messages)
            decoded_clamped = decoded_messages.clamp(0.0, 1.0)

            image_loss = F.mse_loss(encoded_images, images)
            message_loss = F.mse_loss(decoded_messages, messages)
            generator_targets = torch.full((images.size(0),), cover_label, device=device, dtype=torch.long)
            discr_logits_on_encoded = model.discriminate(encoded_images)
            adversarial_loss = F.cross_entropy(discr_logits_on_encoded, generator_targets)
            total_loss = (
                float(loss_cfg["encoder_weight"]) * image_loss
                + float(loss_cfg["decoder_weight"]) * message_loss
                + float(loss_cfg.get("adversary_gradient_scale", loss_cfg.get("adversarial_weight", 0.001)))
                * adversarial_loss
            )

            cover_targets = torch.full((images.size(0),), cover_label, device=device, dtype=torch.long)
            encoded_targets = torch.full((images.size(0),), generated_label, device=device, dtype=torch.long)
            cover_logits = model.discriminate(images)
            discr_cover_loss = F.cross_entropy(cover_logits, cover_targets)
            discr_encoded_loss = F.cross_entropy(discr_logits_on_encoded, encoded_targets)
            adv_loss = discr_cover_loss + discr_encoded_loss

            image_abs = (images - encoded_images).abs()
            msg_abs = (messages - decoded_clamped).abs()
            rel_image_distortion = _relative_distortion(images, encoded_images)
            rel_message_distortion = _relative_distortion(messages, decoded_clamped)
            msg_ber = (msg_abs >= 0.499).float().mean()
            bit_accuracy = 1.0 - msg_ber
            msg_nc = _compute_normalized_correlation(messages, decoded_clamped).mean()
            rounded = decoded_clamped.round().clamp(0.0, 1.0)
            bitwise_error = (rounded != messages).float().mean()
            adv_tp = (discr_logits_on_encoded[:, 0] >= discr_logits_on_encoded[:, 1]).float().mean()
            adv_tn = (cover_logits[:, 1] >= cover_logits[:, 0]).float().mean()
            detection_accuracy = (adv_tp + adv_tn) * 0.5
            detection_error = 1.0 - detection_accuracy
            psnr_y = _compute_psnr_channel(images, encoded_images, 0).mean()
            psnr_u = _compute_psnr_channel(images, encoded_images, 1).mean()
            psnr_v = _compute_psnr_channel(images, encoded_images, 2).mean()

            batch_metrics = {
                "BPP": torch.tensor(bpp, device=device),
                "loss": total_loss,
                "PSNR": psnr_y,
                "rel_image_distortion": rel_image_distortion,
                "image_diff_mean": image_abs.mean(),
                "image_diff_max": image_abs.max(),
                "image_diff_var": image_abs.var(unbiased=False),
                "image_diff_L2": image_abs.square().mean(),
                "image_PSNR_Y": psnr_y,
                "image_PSNR_U": psnr_u,
                "image_PSNR_V": psnr_v,
                "rel_message_distortion": rel_message_distortion,
                "message_diff_mean": msg_abs.mean(),
                "message_diff_max": msg_abs.max(),
                "message_diff_var": msg_abs.var(unbiased=False),
                "message_diff_L2": msg_abs.square().mean(),
                "Bit_Accuracy": bit_accuracy,
                "message_BER": msg_ber,
                "message_NC": msg_nc,
                "Detection_Accuracy": detection_accuracy,
                "Detection_Error": detection_error,
                "adv_loss": adv_loss,
                "adv_TP": adv_tp,
                "adv_TN": adv_tn,
                "bitwise_error": bitwise_error,
            }

            for key, value in batch_metrics.items():
                metrics[key] += float(value.item())

            _update_confusion(msg_confusion, msg_abs, MSG_CONFUSION_THRESHOLDS)
            _update_confusion(img_confusion, image_abs, IMG_CONFUSION_THRESHOLDS)
            msg_numel += msg_abs.numel()
            img_numel += image_abs.numel()

            progress.set_postfix(
                loss=f"{total_loss.item():.4f}",
                ber=f"{msg_ber.item():.4f}",
                psnr=f"{batch_metrics['image_PSNR_Y'].item():.2f}",
            )

    averages = {name: value / len(loader) for name, value in metrics.items()}
    result = {
        "checkpoint": str(Path(checkpoint_path).resolve()),
        "split": args.split,
        "num_batches": len(loader),
        "num_images": len(loader.dataset),
        "message_length": message_length,
        "image_size": image_size,
        "eval_noise_type": eval_noise_type,
        "adversary_gradient_scale": adversary_gradient_scale,
        "metrics": averages,
        "message_confusion": {str(k): v / max(1, msg_numel) for k, v in msg_confusion.items()},
        "image_confusion": {str(k): v / max(1, img_numel) for k, v in img_confusion.items()},
    }

    default_name = f"{args.split}_metrics.json"
    if args.noise_type:
        default_name = f"{args.split}_{eval_noise_type}_metrics.json"
    output_path = Path(args.output) if args.output else (
        Path(config["paths"]["run_root"]) / config["experiment"]["name"] / "evaluation" / default_name
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"已加载 checkpoint: {checkpoint_path}")
    print(f"评估集: {args.split} ({len(loader.dataset)} 张)")
    print(f"评估噪声: {eval_noise_type}")
    print(f"BPP: {averages['BPP']:.6f}")
    print(f"loss: {averages['loss']:.6f}")
    print(f"PSNR: {averages['PSNR']:.4f}")
    print(f"image_PSNR_Y: {averages['image_PSNR_Y']:.4f}")
    print(f"image_PSNR_U: {averages['image_PSNR_U']:.4f}")
    print(f"image_PSNR_V: {averages['image_PSNR_V']:.4f}")
    print(f"Bit_Accuracy: {averages['Bit_Accuracy']:.6f}")
    print(f"message_BER: {averages['message_BER']:.6f}")
    print(f"message_NC: {averages['message_NC']:.6f}")
    print(f"Detection_Accuracy: {averages['Detection_Accuracy']:.6f}")
    print(f"Detection_Error: {averages['Detection_Error']:.6f}")
    print(f"adv_TP: {averages['adv_TP']:.6f}")
    print(f"adv_TN: {averages['adv_TN']:.6f}")
    print(f"评估结果已保存: {output_path}")


if __name__ == "__main__":
    main()
