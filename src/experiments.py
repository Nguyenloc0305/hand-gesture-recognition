"""Core cho P7 controlled experiments, chỉ dùng train + validation."""

from __future__ import annotations

import copy
import json
import math
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support
from torch import nn

from .data_loader import create_dataloaders
from .evaluation import compute_final_metrics
from .model import (
    count_parameters,
    create_model,
    forward_logits,
    get_backbone_blocks,
    get_backbone_parameters,
    get_classifier_module,
)
from .preprocessing import IMAGENET_MEAN, IMAGENET_STD
from .training import EarlyStopping, keep_frozen_batchnorm_eval, train_one_epoch, validate_one_epoch
from .utils import (
    CLASS_NAMES,
    CLASS_TO_IDX,
    DEFAULT_BATCH_SIZE,
    DEFAULT_IMAGE_SIZE,
    DEFAULT_SEED,
    compute_class_counts,
    compute_class_weights,
    set_random_seed,
)


LABELS = list(range(len(CLASS_NAMES)))
EXPERIMENTS = {
    "weighted": {
        "experiment_name": "E1_weighted_feature",
        "weighted_loss": True,
        "unfreeze_last_n": 0,
        "lr": 1e-3,
        "weight_decay": 1e-4,
        "max_epochs": 20,
        "patience": 5,
        "history_name": "weighted_history.csv",
        "checkpoint_name": "best_weighted_model.pth",
        "prefix": "weighted",
        "transfer_mode": "Feature Extraction",
    },
    "finetune": {
        "experiment_name": "E2_partial_finetune",
        "weighted_loss": False,
        "unfreeze_last_n": 1,
        "lr": 1e-4,
        "weight_decay": 1e-4,
        "max_epochs": 15,
        "patience": 4,
        "history_name": "finetune_history.csv",
        "checkpoint_name": "best_finetuned_model.pth",
        "prefix": "finetune",
        "transfer_mode": "Partial Fine-tuning (last 1 logical block)",
    },
}


def load_checkpoint(path: Path, device: torch.device) -> dict[str, object]:
    if not path.is_file():
        raise FileNotFoundError(f"Không tồn tại checkpoint: {path}")
    try:
        checkpoint = torch.load(path, map_location=device, weights_only=False)
    except (OSError, RuntimeError, ValueError, EOFError) as exc:
        raise RuntimeError(f"Không đọc được checkpoint '{path}': {exc}") from exc
    if not isinstance(checkpoint, dict) or "model_state_dict" not in checkpoint:
        raise RuntimeError(f"Checkpoint '{path}' không có model_state_dict/metadata hợp lệ.")
    return checkpoint


def atomic_save_checkpoint(payload: dict[str, object], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def _classifier_state(model: nn.Module) -> dict[str, torch.Tensor]:
    return {name: value.detach().cpu().clone() for name, value in get_classifier_module(model).state_dict().items()}


def build_experiment_model(
    kind: str,
    baseline_checkpoint_path: Path,
    device: torch.device,
    seed: int,
) -> nn.Module:
    config = EXPERIMENTS[kind]
    if kind == "weighted":
        model = create_model(
            "mobilenet_v2", pretrained=True, freeze_backbone=True, unfreeze_last_n=0, seed=seed
        )
    else:
        baseline = load_checkpoint(baseline_checkpoint_path, device)
        expected = {
            "model_name": "mobilenet_v2",
            "num_classes": len(CLASS_NAMES),
            "class_names": list(CLASS_NAMES),
            "class_to_idx": CLASS_TO_IDX,
        }
        for key, value in expected.items():
            if baseline.get(key) != value:
                raise RuntimeError(f"Baseline checkpoint mismatch '{key}': {baseline.get(key)} != {value}")
        model = create_model(
            "mobilenet_v2", pretrained=False, freeze_backbone=True, unfreeze_last_n=1, seed=seed
        )
        try:
            model.load_state_dict(baseline["model_state_dict"], strict=True)
        except RuntimeError as exc:
            raise RuntimeError(f"Không load được P5 baseline vào E2 strict=True: {exc}") from exc
        baseline_classifier = {
            key.removeprefix("classifier."): value.detach().cpu()
            for key, value in baseline["model_state_dict"].items()
            if key.startswith("classifier.")
        }
        current_classifier = _classifier_state(model)
        if baseline_classifier.keys() != current_classifier.keys() or any(
            not torch.equal(baseline_classifier[key], current_classifier[key]) for key in current_classifier
        ):
            raise RuntimeError("E2 classifier đã bị reset thay vì giữ P5 baseline weights.")

    counts = count_parameters(model)
    if kind == "weighted":
        if counts["trainable"] != 7686 or any(
            parameter.requires_grad for parameter in get_backbone_parameters(model, "mobilenet_v2")
        ):
            raise RuntimeError(f"E1 freeze configuration sai: {counts}")
    else:
        blocks = get_backbone_blocks(model, "mobilenet_v2")
        if counts["trainable"] != 419846:
            raise RuntimeError(f"E2 trainable params={counts['trainable']}, kỳ vọng 419846.")
        if any(parameter.requires_grad for block in blocks[:-1] for parameter in block.parameters()):
            raise RuntimeError("E2 có earlier feature block trainable ngoài ý muốn.")
        if not any(parameter.requires_grad for parameter in blocks[-1].parameters()):
            raise RuntimeError("E2 logical feature block cuối chưa được unfreeze.")
    if not all(parameter.requires_grad for parameter in get_classifier_module(model).parameters()):
        raise RuntimeError("Classifier không trainable.")
    return model.to(device)


def create_optimizer(model: nn.Module, config: dict[str, object]) -> torch.optim.Optimizer:
    parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    if not parameters:
        raise RuntimeError("Experiment không có parameter trainable.")
    return torch.optim.AdamW(
        parameters, lr=float(config["lr"]), weight_decay=float(config["weight_decay"])
    )


def gradient_sanity_check(
    model: nn.Module,
    train_loader,
    criterion: nn.Module,
    config: dict[str, object],
    device: torch.device,
) -> None:
    sanity_model = copy.deepcopy(model).to(device)
    optimizer = create_optimizer(sanity_model, config)
    images, labels = next(iter(train_loader))
    images, labels = images.to(device), labels.to(device)
    sanity_model.train()
    keep_frozen_batchnorm_eval(sanity_model)
    optimizer.zero_grad(set_to_none=True)
    logits = forward_logits(sanity_model, images)
    loss = criterion(logits, labels)
    if not torch.isfinite(loss):
        raise RuntimeError("Experiment sanity loss chứa NaN/Inf.")
    loss.backward()
    if not all(parameter.grad is not None for parameter in get_classifier_module(sanity_model).parameters()):
        raise RuntimeError("Experiment classifier không có gradient.")
    blocks = get_backbone_blocks(sanity_model, "mobilenet_v2")
    if int(config["unfreeze_last_n"]) == 0:
        if any(parameter.grad is not None for block in blocks for parameter in block.parameters()):
            raise RuntimeError("E1 frozen backbone có gradient.")
    else:
        if any(parameter.grad is not None for block in blocks[:-1] for parameter in block.parameters()):
            raise RuntimeError("E2 earlier frozen backbone có gradient.")
        if not any(parameter.grad is not None for parameter in blocks[-1].parameters()):
            raise RuntimeError("E2 unfrozen logical block không có gradient.")
    optimizer.step()
    print(f"Gradient sanity: PASS (loss={float(loss.detach()):.6f})", flush=True)
    del sanity_model, optimizer, images, labels, logits, loss


def history_row(epoch: int, train_metrics: dict, val_metrics: dict, lr: float, seconds: float) -> dict[str, float]:
    row: dict[str, float] = {"epoch": float(epoch)}
    for prefix, metrics in (("train", train_metrics), ("val", val_metrics)):
        for key in ("loss", "accuracy", "macro_precision", "macro_recall", "macro_f1", "weighted_f1"):
            row[f"{prefix}_{key}"] = float(metrics[key])
    row["learning_rate"] = lr
    row["epoch_time_seconds"] = seconds
    return row


def save_history(history: list[dict[str, float]], path: Path) -> None:
    pd.DataFrame(history).to_csv(path, index=False, encoding="utf-8-sig")


def plot_history(history: list[dict[str, float]], output_dir: Path, prefix: str) -> None:
    frame = pd.DataFrame(history)
    for filename, title, ylabel, train_column, val_column in (
        (f"{prefix}_loss_curve.png", f"{prefix.title()} Train/Validation Loss", "Loss", "train_loss", "val_loss"),
        (f"{prefix}_f1_curve.png", f"{prefix.title()} Train/Validation Macro F1", "Macro F1", "train_macro_f1", "val_macro_f1"),
    ):
        fig, axis = plt.subplots(figsize=(8, 5))
        axis.plot(frame["epoch"], frame[train_column], marker="o", label="Train")
        axis.plot(frame["epoch"], frame[val_column], marker="o", label="Validation")
        axis.set(title=title, xlabel="Epoch", ylabel=ylabel)
        axis.legend()
        axis.grid(alpha=0.25)
        fig.tight_layout()
        fig.savefig(output_dir / filename, dpi=160)
        plt.close(fig)


def validation_predictions(model: nn.Module, val_loader, device: torch.device) -> pd.DataFrame:
    targets: list[int] = []
    predictions: list[int] = []
    confidences: list[float] = []
    model.eval()
    with torch.inference_mode():
        for images, labels in val_loader:
            logits = forward_logits(model, images.to(device))
            probabilities = torch.softmax(logits, dim=1)
            confidence, predicted = probabilities.max(dim=1)
            targets.extend(labels.tolist())
            predictions.extend(predicted.cpu().tolist())
            confidences.extend(confidence.cpu().tolist())
    if len(targets) != len(val_loader.dataset):
        raise RuntimeError("Validation prediction count mismatch.")
    frame = val_loader.dataset.frame[["filepath", "original_group"]].copy().reset_index(drop=True)
    frame["true_idx"] = targets
    frame["true_class"] = [CLASS_NAMES[index] for index in targets]
    frame["pred_idx"] = predictions
    frame["pred_class"] = [CLASS_NAMES[index] for index in predictions]
    frame["correct"] = frame["true_idx"] == frame["pred_idx"]
    frame["confidence"] = confidences
    return frame


def analyze_validation(predictions: pd.DataFrame) -> tuple[dict[str, float], pd.DataFrame, np.ndarray, pd.DataFrame]:
    metrics = compute_final_metrics(predictions)
    precision, recall, f1, support = precision_recall_fscore_support(
        predictions["true_idx"], predictions["pred_idx"], labels=LABELS, zero_division=0
    )
    per_class = pd.DataFrame(
        {"class": CLASS_NAMES, "precision": precision, "recall": recall, "f1": f1, "support": support.astype(int)}
    )
    matrix = confusion_matrix(predictions["true_idx"], predictions["pred_idx"], labels=LABELS)
    pairs: list[dict[str, object]] = []
    for true_idx, true_name in enumerate(CLASS_NAMES):
        for pred_idx, pred_name in enumerate(CLASS_NAMES):
            count = int(matrix[true_idx, pred_idx])
            if true_idx != pred_idx and count:
                pairs.append({"true_class": true_name, "pred_class": pred_name, "count": count})
    pair_frame = pd.DataFrame(pairs, columns=["true_class", "pred_class", "count"])
    if not pair_frame.empty:
        pair_frame = pair_frame.sort_values("count", ascending=False).reset_index(drop=True)
    return metrics, per_class, matrix, pair_frame


def save_confusion_matrix(matrix: np.ndarray, path: Path, title: str) -> None:
    fig, axis = plt.subplots(figsize=(8, 7))
    image = axis.imshow(matrix, interpolation="nearest", cmap="Blues")
    fig.colorbar(image, ax=axis)
    axis.set(
        xticks=np.arange(len(CLASS_NAMES)),
        yticks=np.arange(len(CLASS_NAMES)),
        xticklabels=CLASS_NAMES,
        yticklabels=CLASS_NAMES,
        xlabel="Predicted label",
        ylabel="True label",
        title=title,
    )
    threshold = matrix.max() / 2 if matrix.size else 0
    for row in range(matrix.shape[0]):
        for column in range(matrix.shape[1]):
            axis.text(
                column,
                row,
                str(int(matrix[row, column])),
                ha="center",
                va="center",
                color="white" if matrix[row, column] > threshold else "black",
            )
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def checkpoint_payload(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler,
    config: dict[str, object],
    epoch: int,
    best_val_f1: float,
    best_val_loss: float,
    best_metrics: dict[str, float],
) -> dict[str, object]:
    return {
        "experiment_name": config["experiment_name"],
        "model_name": "mobilenet_v2",
        "model_state_dict": model.state_dict(),
        "class_names": list(CLASS_NAMES),
        "class_to_idx": CLASS_TO_IDX,
        "num_classes": len(CLASS_NAMES),
        "input_size": DEFAULT_IMAGE_SIZE,
        "normalization": {"mean": list(IMAGENET_MEAN), "std": list(IMAGENET_STD)},
        "transfer_mode": config["transfer_mode"],
        "weighted_loss": config["weighted_loss"],
        "class_weights": config["class_weights"],
        "unfreeze_last_n": config["unfreeze_last_n"],
        "trainable_params": count_parameters(model)["trainable"],
        "best_epoch": epoch,
        "epoch": epoch,
        "best_val_macro_f1": best_val_f1,
        "best_val_loss": best_val_loss,
        "best_validation_metrics": best_metrics,
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "training_config": config,
        "seed": config["seed"],
    }


def run_experiment(
    kind: str,
    csv_path: Path,
    output_dir: Path,
    model_dir: Path,
    baseline_checkpoint: Path,
    device: torch.device,
    batch_size: int = DEFAULT_BATCH_SIZE,
    num_workers: int = 0,
    seed: int = DEFAULT_SEED,
) -> dict[str, object]:
    if kind not in EXPERIMENTS:
        raise ValueError(f"Experiment không hợp lệ: {kind}")
    base_config = dict(EXPERIMENTS[kind])
    output_dir.mkdir(parents=True, exist_ok=True)
    model_dir.mkdir(parents=True, exist_ok=True)
    set_random_seed(seed)
    sanity_train, _, _ = create_dataloaders(
        csv_path, batch_size, DEFAULT_IMAGE_SIZE, num_workers, seed=seed
    )
    class_counts = compute_class_counts(sanity_train.dataset.targets)
    class_weights = compute_class_weights(class_counts)
    config: dict[str, object] = {
        **base_config,
        "model_name": "mobilenet_v2",
        "batch_size": batch_size,
        "seed": seed,
        "class_names": list(CLASS_NAMES),
        "class_to_idx": CLASS_TO_IDX,
        "class_weights": {name: float(class_weights[index]) for index, name in enumerate(CLASS_NAMES)},
        "selection_metric": "validation_macro_f1",
        "scheduler": "ReduceLROnPlateau(factor=0.5, patience=2)",
        "test_used": False,
        "augmentation": "P3 baseline unchanged",
        "normalization": {"mean": list(IMAGENET_MEAN), "std": list(IMAGENET_STD)},
    }
    model = build_experiment_model(kind, baseline_checkpoint, device, seed)
    criterion = nn.CrossEntropyLoss(weight=class_weights.to(device) if bool(config["weighted_loss"]) else None)
    if kind == "weighted" and criterion.weight is None:
        raise RuntimeError("E1 weighted loss chưa active.")
    if kind == "finetune" and criterion.weight is not None:
        raise RuntimeError("E2 phải dùng unweighted CrossEntropyLoss.")
    gradient_sanity_check(model, sanity_train, criterion, config, device)
    del sanity_train

    set_random_seed(seed)
    train_loader, val_loader, _ = create_dataloaders(
        csv_path, batch_size, DEFAULT_IMAGE_SIZE, num_workers, seed=seed
    )
    optimizer = create_optimizer(model, config)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=2
    )
    early_stopping = EarlyStopping(int(config["patience"]), 1e-4)
    history: list[dict[str, float]] = []
    best_f1 = float("-inf")
    best_loss = float("inf")
    best_metrics: dict[str, float] = {}
    best_epoch = 0
    checkpoint_path = model_dir / str(config["checkpoint_name"])
    history_path = output_dir / str(config["history_name"])
    start_time = time.perf_counter()
    early_stopped = False
    for epoch in range(1, int(config["max_epochs"]) + 1):
        epoch_start = time.perf_counter()
        train_metrics = train_one_epoch(
            model, train_loader, criterion, optimizer, device, freeze_batchnorm=True
        )
        val_metrics = validate_one_epoch(model, val_loader, criterion, device)
        scheduler.step(val_metrics["macro_f1"])
        improved, should_stop = early_stopping.step(val_metrics["macro_f1"])
        if improved:
            best_f1 = float(val_metrics["macro_f1"])
            best_loss = float(val_metrics["loss"])
            best_metrics = {
                key: float(value) for key, value in val_metrics.items() if key not in {"samples", "time_seconds"}
            }
            best_epoch = epoch
            atomic_save_checkpoint(
                checkpoint_payload(model, optimizer, scheduler, config, epoch, best_f1, best_loss, best_metrics),
                checkpoint_path,
            )
        seconds = time.perf_counter() - epoch_start
        lr = float(optimizer.param_groups[0]["lr"])
        history.append(history_row(epoch, train_metrics, val_metrics, lr, seconds))
        save_history(history, history_path)
        print(
            f"{config['experiment_name']} Epoch {epoch:02d}/{config['max_epochs']} | "
            f"train loss={train_metrics['loss']:.4f} f1={train_metrics['macro_f1']:.4f} | "
            f"val loss={val_metrics['loss']:.4f} f1={val_metrics['macro_f1']:.4f} | "
            f"best={best_f1:.4f} lr={lr:.6g} time={seconds:.1f}s",
            flush=True,
        )
        if should_stop:
            early_stopped = True
            print(f"Early stopping at epoch {epoch}", flush=True)
            break
    training_time = time.perf_counter() - start_time
    if best_epoch <= 0 or not checkpoint_path.is_file():
        raise RuntimeError(f"{config['experiment_name']} không tạo best checkpoint.")

    checkpoint = load_checkpoint(checkpoint_path, device)
    reload_model = create_model(
        "mobilenet_v2",
        pretrained=False,
        freeze_backbone=True,
        unfreeze_last_n=int(config["unfreeze_last_n"]),
        seed=seed,
    ).to(device)
    reload_model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    reload_model.eval()
    sanity_images, _ = next(iter(val_loader))
    with torch.inference_mode():
        forward_logits(reload_model, sanity_images[:2].to(device))
    print("Best checkpoint reload validation sanity: PASS", flush=True)

    predictions = validation_predictions(reload_model, val_loader, device)
    analysis_metrics, per_class, matrix, pairs = analyze_validation(predictions)
    if abs(analysis_metrics["macro_f1"] - float(checkpoint["best_val_macro_f1"])) > 1e-9:
        raise RuntimeError("Reloaded best validation Macro F1 không khớp checkpoint/history.")
    prefix = str(config["prefix"])
    per_class.to_csv(output_dir / f"{prefix}_per_class_metrics.csv", index=False, encoding="utf-8-sig")
    predictions.to_csv(output_dir / f"{prefix}_val_predictions.csv", index=False, encoding="utf-8-sig")
    pairs.to_csv(output_dir / f"{prefix}_confusion_pairs.csv", index=False, encoding="utf-8-sig")
    save_confusion_matrix(
        matrix, output_dir / f"{prefix}_val_confusion_matrix.png", f"{config['experiment_name']} Validation Confusion Matrix"
    )
    plot_history(history, output_dir, prefix)

    checkpoint.update(
        {
            "validation_metrics": analysis_metrics,
            "per_class_metrics": per_class.to_dict("records"),
            "confusion_matrix": matrix.tolist(),
            "confusion_pairs": pairs.to_dict("records"),
            "training_time_seconds": training_time,
            "epochs_completed": len(history),
            "early_stopping_triggered": early_stopped,
            "checkpoint_reload": "PASS",
            "test_evaluation": "NOT PERFORMED",
        }
    )
    atomic_save_checkpoint(checkpoint, checkpoint_path)
    print(
        f"{config['experiment_name']} PASS | best epoch={best_epoch} "
        f"val Macro F1={analysis_metrics['macro_f1']:.6f}",
        flush=True,
    )
    return checkpoint


def load_experiment_summary(path: Path, device: torch.device) -> dict[str, object]:
    checkpoint = load_checkpoint(path, device)
    required = {
        "experiment_name", "validation_metrics", "per_class_metrics", "confusion_matrix",
        "best_epoch", "best_val_loss", "trainable_params", "training_time_seconds", "test_evaluation",
    }
    missing = sorted(required - set(checkpoint))
    if missing:
        raise RuntimeError(f"P7 checkpoint '{path}' thiếu analysis keys: {', '.join(missing)}")
    if checkpoint["test_evaluation"] != "NOT PERFORMED":
        raise RuntimeError(f"P7 checkpoint '{path}' có dấu hiệu dùng test evaluation.")
    return checkpoint
