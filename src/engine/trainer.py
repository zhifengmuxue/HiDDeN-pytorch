from __future__ import annotations

import functools
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch.amp import GradScaler, autocast
from tensorboardX import SummaryWriter
from torch import Tensor
from torch.optim import Adam
from torch.utils.data import DataLoader
from torchvision.utils import make_grid, save_image
from tqdm import tqdm

from src.datasets import ImageFolderDataset, collect_image_paths
from src.models import HiddenModel
from src.utils import load_checkpoint, model_to_display, save_checkpoint, seed_everything


def _sample_target_size(
    short_sides: list[int],
    ratios: list[tuple[int, int]],
    max_long_side: int,
) -> tuple[int, int]:
    short_side = random.choice(short_sides)
    ratio_w, ratio_h = random.choice(ratios)
    if ratio_w >= ratio_h:
        height, width = short_side, int(round(short_side * ratio_w / ratio_h))
    else:
        width, height = short_side, int(round(short_side * ratio_h / ratio_w))
    if max(height, width) > max_long_side:
        scale = max_long_side / max(height, width)
        height, width = int(round(height * scale)), int(round(width * scale))
    return height, width


def _multi_scale_collate(
    batch: list[Tensor],
    short_sides: list[int],
    ratios: list[tuple[int, int]],
    max_long_side: int,
) -> Tensor:
    height, width = _sample_target_size(short_sides, ratios, max_long_side)
    resized = [
        F.interpolate(image.unsqueeze(0), size=(height, width), mode="bilinear", align_corners=False).squeeze(0)
        for image in batch
    ]
    return torch.stack(resized)


def _make_multi_scale_collate(
    short_sides: list[int],
    ratios: list[tuple[int, int]],
    max_long_side: int,
):
    return functools.partial(_multi_scale_collate, short_sides=short_sides, ratios=ratios, max_long_side=max_long_side)


class Trainer:
    def __init__(self, config: dict[str, Any]) -> None:
        self.config = config
        self.device = self._build_device()
        self.message_length = int(config["model"]["message_length"])
        self.color_mode = str(config["dataset"].get("color_mode", "rgb")).lower()
        self.uv_offset = float(config["dataset"].get("uv_offset", 0.5))
        self.generated_label = 0
        self.cover_label = 1
        self.log_interval = int(config["training"].get("log_interval", 10))
        self.global_train_step = 0
        self.global_val_step = 0
        self.start_epoch = 1
        self.use_amp = bool(config["training"].get("use_amp", True)) and self.device.type == "cuda"
        self.eval_message_seed = int(config["experiment"]["seed"]) + 10_000

        if self.device.type == "cuda":
            torch.backends.cudnn.benchmark = True

        experiment_name = config["experiment"]["name"]
        run_root = Path(config["paths"]["run_root"])
        self.experiment_dir = run_root / experiment_name
        self.log_dir = self.experiment_dir / "logs"
        self.checkpoint_dir = self.experiment_dir / "checkpoints"
        self.sample_dir = self.experiment_dir / "samples"
        for directory in (self.log_dir, self.checkpoint_dir, self.sample_dir):
            directory.mkdir(parents=True, exist_ok=True)

        seed_everything(int(config["experiment"]["seed"]))
        self.writer = SummaryWriter(log_dir=str(self.log_dir))
        self.train_loader, self.val_loader = self._build_dataloaders()
        self.model = self._build_model()
        self.optimizer_enc_dec = Adam(
            list(self.model.encoder.parameters()) + list(self.model.decoder.parameters()),
            lr=float(config["training"]["learning_rate"]),
            weight_decay=float(config["training"]["weight_decay"]),
        )
        self.optimizer_discriminator = Adam(
            self.model.discriminator.parameters(),
            lr=float(config["training"]["learning_rate"]),
            weight_decay=float(config["training"]["weight_decay"]),
        )
        self.scaler = GradScaler(device="cuda", enabled=self.use_amp)
        self.best_checkpoint_path = self.checkpoint_dir / "best.pt"
        self.best_metric_name = "message_BER"
        self.best_metric_value = self._load_existing_best_metric()

    def _build_device(self) -> torch.device:
        requested_device = str(self.config["experiment"].get("device", "cuda"))
        if requested_device == "cuda" and torch.cuda.is_available():
            return torch.device("cuda")
        return torch.device("cpu")

    def _build_dataloaders(self) -> tuple[DataLoader[Tensor], DataLoader[Tensor]]:
        dataset_root = Path(self.config["paths"]["dataset_root"])
        dataset_cfg = self.config["dataset"]
        image_size = int(dataset_cfg["image_size"])
        num_workers = int(dataset_cfg["num_workers"])
        persistent_workers = bool(dataset_cfg.get("persistent_workers", True))
        prefetch_factor = int(dataset_cfg.get("prefetch_factor", 4))
        color_mode = str(dataset_cfg.get("color_mode", "rgb"))
        uv_offset = float(dataset_cfg.get("uv_offset", 0.5))
        batch_size = int(self.config["training"]["batch_size"])
        multi_scale = bool(dataset_cfg.get("multi_scale", False))
        train_dataset, val_dataset = self._build_datasets(
            dataset_root, dataset_cfg, image_size, color_mode, uv_offset, multi_scale=multi_scale
        )

        common_loader_kwargs: dict[str, Any] = {
            "batch_size": batch_size,
            "num_workers": num_workers,
            "pin_memory": self.device.type == "cuda",
        }
        if num_workers > 0:
            common_loader_kwargs["persistent_workers"] = persistent_workers
            common_loader_kwargs["prefetch_factor"] = prefetch_factor

        train_loader_kwargs = dict(common_loader_kwargs)
        if multi_scale:
            train_loader_kwargs["collate_fn"] = _make_multi_scale_collate(
                short_sides=[int(size) for size in dataset_cfg["short_sides"]],
                ratios=[(int(ratio[0]), int(ratio[1])) for ratio in dataset_cfg["ratios"]],
                max_long_side=int(dataset_cfg.get("max_long_side", 384)),
            )
        train_loader = DataLoader(
            train_dataset,
            shuffle=True,
            drop_last=True,
            **train_loader_kwargs,
        )
        val_loader = DataLoader(
            val_dataset,
            shuffle=False,
            **common_loader_kwargs,
        )
        return train_loader, val_loader

    def _build_datasets(
        self,
        dataset_root: Path,
        dataset_cfg: dict[str, Any],
        image_size: int,
        color_mode: str,
        uv_offset: float,
        multi_scale: bool = False,
    ) -> tuple[ImageFolderDataset, ImageFolderDataset]:
        train_dir = dataset_root / str(dataset_cfg["train_dir"])
        val_dir = dataset_root / str(dataset_cfg.get("val_dir", "val2014"))

        train_paths = collect_image_paths(train_dir)
        if not train_paths:
            raise FileNotFoundError(f"No image files found in training directory: {train_dir}")

        val_paths = collect_image_paths(val_dir) if val_dir.exists() else []
        if val_paths:
            train_dataset = ImageFolderDataset(train_dir, image_size, image_paths=train_paths, color_mode=color_mode, uv_offset=uv_offset, multi_scale=multi_scale)
            val_dataset = ImageFolderDataset(val_dir, image_size, image_paths=val_paths, color_mode=color_mode, uv_offset=uv_offset)
            return train_dataset, val_dataset

        val_split_ratio = float(dataset_cfg.get("val_split_ratio", 0.05))
        if not 0.0 < val_split_ratio < 1.0:
            raise ValueError("dataset.val_split_ratio must be between 0 and 1 when no validation directory exists.")

        shuffled_paths = list(train_paths)
        random.Random(int(self.config["experiment"]["seed"])).shuffle(shuffled_paths)
        val_count = max(1, int(len(shuffled_paths) * val_split_ratio))
        if val_count >= len(shuffled_paths):
            val_count = max(1, len(shuffled_paths) - 1)
        if val_count <= 0:
            raise ValueError("Not enough training images to create a validation split.")

        val_subset = shuffled_paths[:val_count]
        train_subset = shuffled_paths[val_count:]
        if not train_subset:
            raise ValueError("Validation split consumed the entire training set. Reduce dataset.val_split_ratio.")

        train_dataset = ImageFolderDataset(train_dir, image_size, image_paths=train_subset, color_mode=color_mode, uv_offset=uv_offset, multi_scale=multi_scale)
        val_dataset = ImageFolderDataset(train_dir, image_size, image_paths=val_subset, color_mode=color_mode, uv_offset=uv_offset)
        return train_dataset, val_dataset

    def _build_model(self) -> HiddenModel:
        model_cfg = self.config["model"]
        noise_config = dict(self.config.get("noise", {}) or {})
        noise_config.setdefault("image_size", int(self.config["dataset"]["image_size"]))
        noise_config.setdefault("input_color_mode", self.color_mode)
        noise_config.setdefault("uv_offset", self.uv_offset)
        model = HiddenModel(
            message_length=int(model_cfg["message_length"]),
            encoder_feature_depth=int(model_cfg.get("encoder_feature_depth", model_cfg.get("encoder_channels", 64))),
            encoder_pre_message_convolutions=int(
                model_cfg.get("encoder_pre_message_convolutions", model_cfg.get("encoder_blocks", 4) - 1)
            ),
            encoder_post_message_convolutions=int(model_cfg.get("encoder_post_message_convolutions", 1)),
            decoder_feature_depth=int(model_cfg.get("decoder_feature_depth", model_cfg.get("decoder_channels", 64))),
            decoder_convolutions=int(model_cfg.get("decoder_convolutions", model_cfg.get("decoder_blocks", 7) - 1)),
            adversary_feature_depth=int(
                model_cfg.get("adversary_feature_depth", model_cfg.get("discriminator_channels", 64))
            ),
            adversary_convolutions=int(
                model_cfg.get("adversary_convolutions", model_cfg.get("discriminator_blocks", 3) - 1)
            ),
            noise_config=noise_config,
        )
        return model.to(self.device)

    def _sample_messages(self, batch_size: int, step: int, training: bool) -> Tensor:
        if training:
            return torch.randint(0, 2, (batch_size, self.message_length), device=self.device).float()
        generator = torch.Generator()
        generator.manual_seed(self.eval_message_seed + step)
        return torch.randint(0, 2, (batch_size, self.message_length), generator=generator).to(self.device).float()

    def _compute_generator_losses(
        self,
        images: Tensor,
        messages: Tensor,
        encoded_images: Tensor,
        decoded_messages: Tensor,
    ) -> tuple[Tensor, dict[str, Tensor]]:
        loss_cfg = self.config["loss"]
        image_loss = F.mse_loss(encoded_images, images)
        message_loss = F.mse_loss(decoded_messages, messages)
        discriminator_logits = self.model.discriminate(encoded_images)
        generator_targets = torch.full((images.size(0),), self.cover_label, device=self.device, dtype=torch.long)
        adversarial_loss = F.cross_entropy(discriminator_logits, generator_targets)
        total_loss = (
            float(loss_cfg["encoder_weight"]) * image_loss
            + float(loss_cfg["decoder_weight"]) * message_loss
            + float(loss_cfg.get("adversary_gradient_scale", loss_cfg.get("adversarial_weight", 0.001))) * adversarial_loss
        )
        decoded_rounded = decoded_messages.detach().cpu().numpy().round().clip(0, 1)
        bitwise_error = np.abs(decoded_rounded - messages.detach().cpu().numpy()).mean()
        metrics = {
            "total_loss": total_loss.detach(),
            "image_loss": image_loss.detach(),
            "message_loss": message_loss.detach(),
            "adversarial_loss": adversarial_loss.detach(),
            "bitwise_error": torch.tensor(bitwise_error, device=self.device),
            "message_BER": torch.tensor(bitwise_error, device=self.device),
        }
        return total_loss, metrics

    def _compute_discriminator_losses(self, images: Tensor, encoded_images: Tensor) -> tuple[Tensor, Tensor]:
        cover_targets = torch.full((images.size(0),), self.cover_label, device=self.device, dtype=torch.long)
        encoded_targets = torch.full((images.size(0),), self.generated_label, device=self.device, dtype=torch.long)

        cover_logits = self.model.discriminate(images)
        encoded_logits = self.model.discriminate(encoded_images.detach())
        cover_loss = F.cross_entropy(cover_logits, cover_targets)
        encoded_loss = F.cross_entropy(encoded_logits, encoded_targets)
        return cover_loss, encoded_loss

    def _autocast_context(self) -> Any:
        return autocast(device_type="cuda", enabled=self.use_amp)

    def fit(self) -> None:
        epochs = int(self.config["training"]["epochs"])
        save_interval = int(self.config["training"]["save_interval"])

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
                    optimizer={
                        "encoder_decoder": self.optimizer_enc_dec,
                        "discriminator": self.optimizer_discriminator,
                    },
                    epoch=epoch,
                    metrics={"train": train_metrics, "val": val_metrics},
                )

            self._maybe_save_best_checkpoint(epoch, train_metrics, val_metrics)

        self.writer.close()

    def resume_from_checkpoint(self, checkpoint_path: str | Path) -> dict[str, Any]:
        checkpoint = load_checkpoint(
            checkpoint_path=checkpoint_path,
            model=self.model,
            optimizer={
                "encoder_decoder": self.optimizer_enc_dec,
                "discriminator": self.optimizer_discriminator,
            },
            map_location=self.device,
        )
        last_epoch = int(checkpoint.get("epoch", 0))
        self.start_epoch = last_epoch + 1
        self.global_train_step = last_epoch * len(self.train_loader)
        self.global_val_step = last_epoch * len(self.val_loader)
        return checkpoint

    def _log_step_metrics(self, mode: str, metrics: dict[str, Tensor], global_step: int) -> None:
        for name, value in metrics.items():
            self.writer.add_scalar(f"{mode}_step/{name}", float(value.item()), global_step)

    def _run_epoch(self, epoch: int, training: bool) -> dict[str, float]:
        loader = self.train_loader if training else self.val_loader
        mode = "train" if training else "val"
        self.model.train(mode=training)

        meters = {
            "total_loss": 0.0,
            "image_loss": 0.0,
            "message_loss": 0.0,
            "adversarial_loss": 0.0,
            "discr_cover_loss": 0.0,
            "discr_encoded_loss": 0.0,
            "bitwise_error": 0.0,
            "message_BER": 0.0,
        }

        progress = tqdm(loader, desc=f"{mode} epoch {epoch}", leave=False)
        for step, images in enumerate(progress, start=1):
            images = images.to(self.device, non_blocking=True)
            messages = self._sample_messages(images.size(0), step=step, training=training)

            if training:
                self.optimizer_discriminator.zero_grad(set_to_none=True)
                with self._autocast_context():
                    encoded_images = self.model.encoder(images, messages)
                    discr_cover_loss, discr_encoded_loss = self._compute_discriminator_losses(images, encoded_images)
                    discriminator_total = discr_cover_loss + discr_encoded_loss
                self.scaler.scale(discriminator_total).backward()
                self.scaler.step(self.optimizer_discriminator)

                self.optimizer_enc_dec.zero_grad(set_to_none=True)
                with self._autocast_context():
                    encoded_images, noised_images, decoded_messages = self.model(images, messages)
                    total_loss, metrics = self._compute_generator_losses(
                        images=images,
                        messages=messages,
                        encoded_images=encoded_images,
                        decoded_messages=decoded_messages,
                    )
                self.scaler.scale(total_loss).backward()
                self.scaler.step(self.optimizer_enc_dec)
                self.scaler.update()
            else:
                with torch.no_grad():
                    with self._autocast_context():
                        encoded_images, noised_images, decoded_messages = self.model(images, messages)
                        discr_cover_loss, discr_encoded_loss = self._compute_discriminator_losses(images, encoded_images)
                        total_loss, metrics = self._compute_generator_losses(
                            images=images,
                            messages=messages,
                            encoded_images=encoded_images,
                            decoded_messages=decoded_messages,
                        )

            metrics["discr_cover_loss"] = discr_cover_loss.detach()
            metrics["discr_encoded_loss"] = discr_encoded_loss.detach()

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
                self._save_preview(epoch, mode, images, encoded_images)
                display_input = model_to_display(images[:4].cpu(), self.color_mode, self.uv_offset)
                display_encoded = model_to_display(encoded_images[:4].cpu(), self.color_mode, self.uv_offset)
                difference = (encoded_images[:4] - images[:4]).abs()
                difference_vis = difference / difference.amax(dim=(1, 2, 3), keepdim=True).clamp_min(1e-8)
                preview_grid = make_grid(
                    torch.cat([display_input, display_encoded, difference_vis.cpu()], dim=0),
                    nrow=4,
                )
                self.writer.add_image(f"{mode}/images", preview_grid, epoch)

            progress.set_postfix(
                loss=f"{metrics['total_loss'].item():.4f}",
                biterr=f"{metrics['bitwise_error'].item():.4f}",
            )

        averages = {name: value / len(loader) for name, value in meters.items()}
        return averages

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
            optimizer={
                "encoder_decoder": self.optimizer_enc_dec,
                "discriminator": self.optimizer_discriminator,
            },
            epoch=epoch,
            metrics={
                "train": train_metrics,
                "val": val_metrics,
                "best_metric_name": self.best_metric_name,
                "best_metric_value": current_metric,
            },
            filename="best.pt",
        )
        print(f"已更新 best checkpoint: {self.best_checkpoint_path} ({self.best_metric_name}={current_metric:.6f})")

    def _save_preview(self, epoch: int, mode: str, images: Tensor, watermarked: Tensor) -> None:
        preview = torch.cat(
            [
                model_to_display(images[:4].cpu(), self.color_mode, self.uv_offset),
                model_to_display(watermarked[:4].cpu(), self.color_mode, self.uv_offset),
            ],
            dim=0,
        )
        file_path = self.sample_dir / f"{mode}_epoch_{epoch:03d}.png"
        save_image(preview, str(file_path), nrow=4)
