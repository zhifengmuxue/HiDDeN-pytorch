from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from torch import nn
from torch.optim import Optimizer


def save_checkpoint(
    checkpoint_dir: str | Path,
    model: nn.Module,
    optimizer: Optimizer | dict[str, Optimizer],
    epoch: int,
    metrics: dict[str, Any],
    filename: str = "",
) -> Path:
    checkpoint_dir = Path(checkpoint_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = checkpoint_dir / (filename or f"epoch_{epoch:03d}.pt")
    if isinstance(optimizer, dict):
        optimizer_state = {name: instance.state_dict() for name, instance in optimizer.items()}
    else:
        optimizer_state = optimizer.state_dict()
    torch.save(
        {
            "epoch": epoch,
            "model": model.state_dict(),
            "optimizer": optimizer_state,
            "metrics": metrics,
        },
        checkpoint_path,
    )
    return checkpoint_path


def load_checkpoint(
    checkpoint_path: str | Path,
    model: nn.Module,
    optimizer: Optimizer | dict[str, Optimizer] | None = None,
    map_location: str | torch.device | None = None,
) -> dict[str, Any]:
    checkpoint = torch.load(checkpoint_path, map_location=map_location)
    model.load_state_dict(checkpoint["model"])

    if optimizer is not None and "optimizer" in checkpoint:
        optimizer_state = checkpoint["optimizer"]
        if isinstance(optimizer, dict):
            if not isinstance(optimizer_state, dict):
                raise ValueError("Checkpoint optimizer state is not compatible with multiple optimizers.")
            for name, instance in optimizer.items():
                if name not in optimizer_state:
                    raise KeyError(f"Missing optimizer state for: {name}")
                instance.load_state_dict(optimizer_state[name])
        else:
            if isinstance(optimizer_state, dict) and all(isinstance(value, dict) for value in optimizer_state.values()):
                raise ValueError("Checkpoint contains multiple optimizers but a single optimizer was provided.")
            optimizer.load_state_dict(optimizer_state)

    return checkpoint


def find_latest_checkpoint(checkpoint_dir: str | Path) -> Path | None:
    checkpoint_dir = Path(checkpoint_dir)
    if not checkpoint_dir.exists():
        return None

    checkpoints = sorted(checkpoint_dir.glob("epoch_*.pt"))
    if not checkpoints:
        return None
    return checkpoints[-1]


def find_best_checkpoint(checkpoint_dir: str | Path) -> Path | None:
    checkpoint_dir = Path(checkpoint_dir)
    checkpoint_path = checkpoint_dir / "best.pt"
    if checkpoint_path.exists():
        return checkpoint_path
    return None


def find_preferred_checkpoint(checkpoint_dir: str | Path) -> Path | None:
    best_checkpoint = find_best_checkpoint(checkpoint_dir)
    if best_checkpoint is not None:
        return best_checkpoint
    return find_latest_checkpoint(checkpoint_dir)
