from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from tensorboardX import SummaryWriter
from torch import Tensor
from torch.amp import GradScaler, autocast
from torch.optim import Adam
from torch.utils.data import DataLoader
from torchvision.utils import make_grid, save_image
from tqdm import tqdm

from infer import build_device, build_model
from src.datasets import ImageFolderDataset, collect_image_paths
from src.models import HiddenDiscriminator, HiddenModel
from src.utils import find_preferred_checkpoint, load_checkpoint, model_to_display, save_checkpoint, seed_everything


COVER_LABEL = 0
STEGO_LABEL = 1


def resolve_watermark_checkpoint(config: dict[str, Any], checkpoint_path: str) -> str:
    if checkpoint_path:
        return checkpoint_path
    resolved_checkpoint = find_preferred_checkpoint(Path(config["paths"]["run_root"]) / config["experiment"]["name"] / "checkpoints")
    if resolved_checkpoint is None:
        raise FileNotFoundError("未找到 watermark checkpoint，请先训练主模型或手动传入 --watermark-checkpoint。")
    return str(resolved_checkpoint)


def build_stegalyzer_root(config: dict[str, Any], name: str) -> Path:
    root = Path(config["paths"]["run_root"]) / str(config["experiment"]["name"]) / "stegalyzer"
    return root / (name.strip() or "independent_stegalyzer")


def load_stegalyzer_metadata(root: Path) -> dict[str, Any]:
    metadata_path = root / "metadata.json"
    if not metadata_path.exists():
        return {}
    return json.loads(metadata_path.read_text(encoding="utf-8"))


def _save_stegalyzer_metadata(root: Path, metadata: dict[str, Any]) -> None:
    metadata_path = root / "metadata.json"
    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    metadata_path.write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")


def _build_split_paths(
    config: dict[str, Any],
    split: str,
    limit: int,
) -> tuple[Path, list[Path]]:
    dataset_root = Path(config["paths"]["dataset_root"])
    dataset_cfg = config["dataset"]
    train_dir = dataset_root / str(dataset_cfg["train_dir"])
    val_dir = dataset_root / str(dataset_cfg.get("val_dir", "val2014"))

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
        raise ValueError("独立 stegalyzer 数据集为空，请检查 split 或 limit 设置。")
    return train_dir, selected_paths


def build_cover_dataloader(
    config: dict[str, Any],
    split: str,
    batch_size: int,
    shuffle: bool,
    limit: int = 0,
) -> DataLoader[Tensor]:
    dataset_cfg = config["dataset"]
    root, image_paths = _build_split_paths(config, split, limit)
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
        "shuffle": shuffle,
        "num_workers": num_workers,
        "pin_memory": torch.cuda.is_available(),
    }
    if num_workers > 0:
        loader_kwargs["persistent_workers"] = bool(dataset_cfg.get("persistent_workers", True))
        loader_kwargs["prefetch_factor"] = int(dataset_cfg.get("prefetch_factor", 4))
    return DataLoader(dataset, **loader_kwargs)


def build_message_batch(
    message: str,
    batch_size: int,
    message_length: int,
    device: torch.device,
    seed: int | None = None,
) -> Tensor:
    if message:
        if any(bit not in {"0", "1"} for bit in message):
            raise ValueError("消息只能包含 0 和 1。")
        if len(message) != message_length:
            raise ValueError(f"消息长度必须等于 {message_length}。")
        values = torch.tensor([float(bit) for bit in message], dtype=torch.float32, device=device)
        return values.unsqueeze(0).repeat(batch_size, 1)
    if seed is None:
        return torch.randint(0, 2, (batch_size, message_length), device=device).float()
    generator = torch.Generator()
    generator.manual_seed(seed)
    return torch.randint(0, 2, (batch_size, message_length), generator=generator).to(device).float()


def build_stegalyzer_model(
    config: dict[str, Any],
    device: torch.device,
    feature_depth: int = 0,
    convolutions: int = 0,
) -> HiddenDiscriminator:
    model_cfg = config["model"]
    resolved_feature_depth = feature_depth or int(
        model_cfg.get("adversary_feature_depth", model_cfg.get("discriminator_channels", 64))
    )
    resolved_convolutions = convolutions or int(
        model_cfg.get("adversary_convolutions", model_cfg.get("discriminator_blocks", 3) - 1)
    )
    return HiddenDiscriminator(
        adversary_feature_depth=resolved_feature_depth,
        adversary_convolutions=resolved_convolutions,
    ).to(device)


def build_frozen_watermark_model(
    config: dict[str, Any],
    device: torch.device,
    checkpoint_path: str,
) -> HiddenModel:
    model = build_model(config, device)
    load_checkpoint(checkpoint_path, model=model, map_location=device)
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return model


@torch.no_grad()
def generate_stego_images(
    watermark_model: HiddenModel,
    images: Tensor,
    messages: Tensor,
    image_kind: str,
) -> Tensor:
    encoded_images, noised_images, _ = watermark_model(images, messages)
    if image_kind == "noised":
        return noised_images
    return encoded_images


def build_detection_batch(images: Tensor, stego_images: Tensor) -> tuple[Tensor, Tensor]:
    labels = torch.cat(
        [
            torch.full((images.size(0),), COVER_LABEL, device=images.device, dtype=torch.long),
            torch.full((stego_images.size(0),), STEGO_LABEL, device=images.device, dtype=torch.long),
        ],
        dim=0,
    )
    batch = torch.cat([images, stego_images], dim=0)
    permutation = torch.randperm(batch.size(0), device=batch.device)
    return batch[permutation], labels[permutation]


def compute_detection_metrics(logits: Tensor, labels: Tensor) -> dict[str, Tensor]:
    loss = F.cross_entropy(logits, labels)
    predictions = logits.argmax(dim=1)
    accuracy = (predictions == labels).float().mean()

    cover_mask = labels == COVER_LABEL
    stego_mask = labels == STEGO_LABEL
    cover_tn = ((predictions == COVER_LABEL) & cover_mask).float().sum() / cover_mask.float().sum().clamp_min(1.0)
    stego_tp = ((predictions == STEGO_LABEL) & stego_mask).float().sum() / stego_mask.float().sum().clamp_min(1.0)
    detection_accuracy = accuracy
    detection_error = 1.0 - detection_accuracy
    return {
        "loss": loss,
        "Detection_Accuracy": detection_accuracy,
        "Detection_Error": detection_error,
        "cover_TN": cover_tn,
        "stego_TP": stego_tp,
    }


def build_preview_grid(images: Tensor, stego_images: Tensor, color_mode: str, uv_offset: float) -> Tensor:
    display_input = model_to_display(images[:4].cpu(), color_mode, uv_offset)
    display_stego = model_to_display(stego_images[:4].cpu(), color_mode, uv_offset)
    difference = (stego_images[:4] - images[:4]).abs()
    difference_vis = difference / difference.amax(dim=(1, 2, 3), keepdim=True).clamp_min(1e-8)
    return make_grid(torch.cat([display_input, display_stego, difference_vis.cpu()], dim=0), nrow=4)


def evaluate_stegalyzer(
    stegalyzer: HiddenDiscriminator,
    watermark_model: HiddenModel,
    loader: DataLoader[Tensor],
    device: torch.device,
    message_length: int,
    image_kind: str,
    fixed_message: str = "",
) -> dict[str, float]:
    stegalyzer.eval()
    eval_message_seed = 20_000 + message_length
    meters = {
        "loss": 0.0,
        "Detection_Accuracy": 0.0,
        "Detection_Error": 0.0,
        "cover_TN": 0.0,
        "stego_TP": 0.0,
    }
    progress = tqdm(loader, desc="stegalyzer eval", leave=False)
    with torch.no_grad():
        for step, images in enumerate(progress, start=1):
            images = images.to(device, non_blocking=True)
            messages = build_message_batch(fixed_message, images.size(0), message_length, device, eval_message_seed + step)
            stego_images = generate_stego_images(watermark_model, images, messages, image_kind)
            batch, labels = build_detection_batch(images, stego_images)
            logits = stegalyzer(batch)
            metrics = compute_detection_metrics(logits, labels)

            for name, value in metrics.items():
                meters[name] += float(value.item())

            progress.set_postfix(
                loss=f"{metrics['loss'].item():.4f}",
                acc=f"{metrics['Detection_Accuracy'].item():.4f}",
            )

    return {name: value / len(loader) for name, value in meters.items()}


class StegalyzerTrainer:
    def __init__(
        self,
        config: dict[str, Any],
        watermark_checkpoint: str,
        name: str,
        feature_depth: int = 0,
        convolutions: int = 0,
        batch_size: int = 0,
        learning_rate: float = 0.0,
        train_limit: int = 0,
        val_limit: int = 0,
        fixed_message: str = "",
        image_kind: str = "encoded",
    ) -> None:
        self.config = config
        self.device = build_device(config)
        self.use_amp = bool(config["training"].get("use_amp", True)) and self.device.type == "cuda"
        self.image_kind = image_kind if image_kind in {"encoded", "noised"} else "encoded"
        self.fixed_message = fixed_message
        self.message_length = int(config["model"]["message_length"])
        self.color_mode = str(config["dataset"].get("color_mode", "rgb")).lower()
        self.uv_offset = float(config["dataset"].get("uv_offset", 0.5))
        self.log_interval = int(config["training"].get("log_interval", 10))
        self.start_epoch = 1
        self.global_train_step = 0
        self.global_val_step = 0
        self.eval_message_seed = int(config["experiment"]["seed"]) + 20_000

        run_name = name.strip() or "independent_stegalyzer"
        self.root_dir = build_stegalyzer_root(config, run_name)
        self.log_dir = self.root_dir / "logs"
        self.checkpoint_dir = self.root_dir / "checkpoints"
        self.sample_dir = self.root_dir / "samples"
        self.evaluation_dir = self.root_dir / "evaluation"
        for directory in (self.log_dir, self.checkpoint_dir, self.sample_dir, self.evaluation_dir):
            directory.mkdir(parents=True, exist_ok=True)

        seed_everything(int(config["experiment"]["seed"]))

        resolved_batch_size = batch_size or int(config["training"]["batch_size"])
        resolved_learning_rate = learning_rate or float(config["training"]["learning_rate"])
        self.train_loader = build_cover_dataloader(
            config=config,
            split="train",
            batch_size=resolved_batch_size,
            shuffle=True,
            limit=train_limit,
        )
        self.val_loader = build_cover_dataloader(
            config=config,
            split="val",
            batch_size=resolved_batch_size,
            shuffle=False,
            limit=val_limit,
        )
        self.watermark_checkpoint = watermark_checkpoint
        self.watermark_model = build_frozen_watermark_model(config, self.device, watermark_checkpoint)
        self.model = build_stegalyzer_model(config, self.device, feature_depth, convolutions)
        self.optimizer = Adam(
            self.model.parameters(),
            lr=resolved_learning_rate,
            weight_decay=float(config["training"].get("weight_decay", 0.0)),
        )
        self.scaler = GradScaler(device="cuda", enabled=self.use_amp)
        self.writer = SummaryWriter(log_dir=str(self.log_dir))
        self.best_checkpoint_path = self.checkpoint_dir / "best.pt"
        self.best_metric_name = "Detection_Error"
        self.best_metric_value = self._load_existing_best_metric()

        metadata = {
            "watermark_experiment": str(config["experiment"]["name"]),
            "watermark_checkpoint": str(Path(watermark_checkpoint).resolve()),
            "message_length": self.message_length,
            "image_kind": self.image_kind,
            "feature_depth": int(feature_depth or config["model"].get("adversary_feature_depth", 64)),
            "convolutions": int(convolutions or config["model"].get("adversary_convolutions", 2)),
            "batch_size": resolved_batch_size,
            "learning_rate": resolved_learning_rate,
            "fixed_message": fixed_message,
        }
        _save_stegalyzer_metadata(self.root_dir, metadata)

    def resume_from_checkpoint(self, checkpoint_path: str | Path) -> dict[str, Any]:
        checkpoint = load_checkpoint(
            checkpoint_path=checkpoint_path,
            model=self.model,
            optimizer=self.optimizer,
            map_location=self.device,
        )
        last_epoch = int(checkpoint.get("epoch", 0))
        self.start_epoch = last_epoch + 1
        self.global_train_step = last_epoch * len(self.train_loader)
        self.global_val_step = last_epoch * len(self.val_loader)
        return checkpoint

    def fit(self, epochs: int, save_interval: int) -> None:
        for epoch in range(self.start_epoch, epochs + 1):
            train_metrics = self._run_epoch(epoch, training=True)
            val_metrics = self._run_epoch(epoch, training=False)

            for name, value in train_metrics.items():
                self.writer.add_scalar(f"train/{name}", value, epoch)
            for name, value in val_metrics.items():
                self.writer.add_scalar(f"val/{name}", value, epoch)

            if epoch % save_interval == 0:
                save_checkpoint(
                    checkpoint_dir=self.checkpoint_dir,
                    model=self.model,
                    optimizer=self.optimizer,
                    epoch=epoch,
                    metrics={
                        "train": train_metrics,
                        "val": val_metrics,
                        "watermark_checkpoint": self.watermark_checkpoint,
                        "image_kind": self.image_kind,
                    },
                )

            self._maybe_save_best_checkpoint(epoch, train_metrics, val_metrics)

        self.writer.close()

    def _autocast_context(self) -> Any:
        return autocast(device_type="cuda", enabled=self.use_amp)

    def _log_step_metrics(self, mode: str, metrics: dict[str, Tensor], global_step: int) -> None:
        for name, value in metrics.items():
            self.writer.add_scalar(f"{mode}_step/{name}", float(value.item()), global_step)

    def _save_preview(self, epoch: int, mode: str, images: Tensor, stego_images: Tensor) -> None:
        preview_grid = build_preview_grid(images, stego_images, self.color_mode, self.uv_offset)
        self.writer.add_image(f"{mode}/images", preview_grid, epoch)
        preview = torch.cat(
            [
                model_to_display(images[:4].cpu(), self.color_mode, self.uv_offset),
                model_to_display(stego_images[:4].cpu(), self.color_mode, self.uv_offset),
            ],
            dim=0,
        )
        save_image(preview, str(self.sample_dir / f"{mode}_epoch_{epoch:03d}.png"), nrow=4)

    def _run_epoch(self, epoch: int, training: bool) -> dict[str, float]:
        loader = self.train_loader if training else self.val_loader
        mode = "train" if training else "val"
        self.model.train(mode=training)

        meters = {
            "loss": 0.0,
            "Detection_Accuracy": 0.0,
            "Detection_Error": 0.0,
            "cover_TN": 0.0,
            "stego_TP": 0.0,
        }

        progress = tqdm(loader, desc=f"stegalyzer {mode} epoch {epoch}", leave=False)
        for step, images in enumerate(progress, start=1):
            images = images.to(self.device, non_blocking=True)
            message_seed = None if training else self.eval_message_seed + step
            messages = build_message_batch(
                self.fixed_message,
                images.size(0),
                self.message_length,
                self.device,
                seed=message_seed,
            )
            stego_images = generate_stego_images(self.watermark_model, images, messages, self.image_kind)
            batch, labels = build_detection_batch(images, stego_images)

            if training:
                self.optimizer.zero_grad(set_to_none=True)
                with self._autocast_context():
                    logits = self.model(batch)
                    metrics = compute_detection_metrics(logits, labels)
                self.scaler.scale(metrics["loss"]).backward()
                self.scaler.step(self.optimizer)
                self.scaler.update()
                if self.image_kind == "noised":
                    self.watermark_model.noiser.advance_selection()
            else:
                with torch.no_grad():
                    with self._autocast_context():
                        logits = self.model(batch)
                        metrics = compute_detection_metrics(logits, labels)

            for name, value in metrics.items():
                meters[name] += float(value.item())

            if training:
                self.global_train_step += 1
                if step % self.log_interval == 0 or step == 1 or step == len(loader):
                    self._log_step_metrics(mode, metrics, self.global_train_step)
            else:
                self.global_val_step += 1
                if step % self.log_interval == 0 or step == 1 or step == len(loader):
                    self._log_step_metrics(mode, metrics, self.global_val_step)

            if step == 1:
                self._save_preview(epoch, mode, images, stego_images)

            progress.set_postfix(
                loss=f"{metrics['loss'].item():.4f}",
                acc=f"{metrics['Detection_Accuracy'].item():.4f}",
            )

        return {name: value / len(loader) for name, value in meters.items()}

    def _load_existing_best_metric(self) -> float:
        if not self.best_checkpoint_path.exists():
            return float("inf")
        checkpoint = torch.load(self.best_checkpoint_path, map_location="cpu")
        val_metrics = dict(checkpoint.get("metrics", {}).get("val", {}) or {})
        try:
            return float(val_metrics[self.best_metric_name])
        except (KeyError, TypeError, ValueError):
            return float("inf")

    def _maybe_save_best_checkpoint(self, epoch: int, train_metrics: dict[str, float], val_metrics: dict[str, float]) -> None:
        current_metric = float(val_metrics.get(self.best_metric_name, float("inf")))
        if current_metric >= self.best_metric_value:
            return
        self.best_metric_value = current_metric
        save_checkpoint(
            checkpoint_dir=self.checkpoint_dir,
            model=self.model,
            optimizer=self.optimizer,
            epoch=epoch,
            metrics={
                "train": train_metrics,
                "val": val_metrics,
                "watermark_checkpoint": self.watermark_checkpoint,
                "image_kind": self.image_kind,
                "best_metric_name": self.best_metric_name,
                "best_metric_value": current_metric,
            },
            filename="best.pt",
        )
        print(f"已更新 stegalyzer best checkpoint: {self.best_checkpoint_path} ({self.best_metric_name}={current_metric:.6f})")
