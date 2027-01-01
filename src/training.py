"""Training/validation primitives cho P5."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass

import torch
from torch import nn
from torch.utils.data import DataLoader

from .metrics import compute_classification_metrics


def keep_frozen_batchnorm_eval(model: nn.Module) -> None:
    """Giữ running statistics của BatchNorm frozen không đổi trong feature extraction."""
    for module in model.modules():
        if isinstance(module, nn.modules.batchnorm._BatchNorm):
            parameters = list(module.parameters())
            if parameters and not any(parameter.requires_grad for parameter in parameters):
                module.eval()


def _run_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None,
    freeze_batchnorm: bool,
    grad_clip: float | None,
) -> dict[str, float]:
    training = optimizer is not None
    if training:
        model.train()
        if freeze_batchnorm:
            keep_frozen_batchnorm_eval(model)
    else:
        model.eval()

    running_loss = 0.0
    sample_count = 0
    all_targets: list[int] = []
    all_predictions: list[int] = []
    start = time.perf_counter()
    context = torch.enable_grad() if training else torch.no_grad()
    with context:
        for images, labels in loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            if training:
                optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            if tuple(logits.shape) != (len(labels), 6):
                raise RuntimeError(f"Output shape sai trong epoch: {tuple(logits.shape)}")
            if not torch.isfinite(logits).all():
                raise RuntimeError("Logits chứa NaN/Inf; dừng epoch.")
            loss = criterion(logits, labels)
            if not math.isfinite(float(loss.detach().item())):
                raise RuntimeError("Loss chứa NaN/Inf; dừng training.")
            if training:
                loss.backward()
                if grad_clip is not None:
                    torch.nn.utils.clip_grad_norm_(
                        [parameter for parameter in model.parameters() if parameter.requires_grad], grad_clip
                    )
                optimizer.step()

            batch_size = len(labels)
            running_loss += float(loss.detach().item()) * batch_size
            sample_count += batch_size
            all_predictions.extend(logits.argmax(dim=1).detach().cpu().tolist())
            all_targets.extend(labels.detach().cpu().tolist())
    if sample_count == 0:
        raise RuntimeError("DataLoader rỗng; không thể chạy epoch.")
    result = compute_classification_metrics(all_targets, all_predictions)
    result["loss"] = running_loss / sample_count
    result["samples"] = float(sample_count)
    result["time_seconds"] = time.perf_counter() - start
    return result


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    freeze_batchnorm: bool = True,
    grad_clip: float | None = None,
) -> dict[str, float]:
    return _run_epoch(model, loader, criterion, device, optimizer, freeze_batchnorm, grad_clip)


def validate_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> dict[str, float]:
    return _run_epoch(model, loader, criterion, device, None, False, None)


@dataclass
class EarlyStopping:
    patience: int = 5
    min_delta: float = 1e-4
    best_score: float = float("-inf")
    counter: int = 0

    def __post_init__(self) -> None:
        if self.patience <= 0:
            raise ValueError("Early stopping patience phải > 0.")
        if self.min_delta < 0:
            raise ValueError("min_delta phải >= 0.")

    def step(self, score: float) -> tuple[bool, bool]:
        if not math.isfinite(score):
            raise RuntimeError("Early stopping score chứa NaN/Inf.")
        improved = score > self.best_score + self.min_delta
        if improved:
            self.best_score = score
            self.counter = 0
        else:
            self.counter += 1
        return improved, self.counter >= self.patience
