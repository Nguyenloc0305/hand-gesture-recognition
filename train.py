"""P5 - Huấn luyện transfer-learning baseline và lưu checkpoint đầy đủ.

Test split chỉ được đọc số lượng từ Dataset object; script không iterate test
loader và không tính bất kỳ test metric nào.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import torch
from torch import nn

from src.data_loader import create_dataloaders
from src.model import (
    create_model,
    forward_logits,
    get_backbone_parameters,
    get_classifier_module,
    get_device,
)
from src.preprocessing import IMAGENET_MEAN, IMAGENET_STD
from src.training import EarlyStopping, keep_frozen_batchnorm_eval, train_one_epoch, validate_one_epoch
from src.utils import (
    CLASS_NAMES,
    CLASS_TO_IDX,
    DEFAULT_BATCH_SIZE,
    DEFAULT_IMAGE_SIZE,
    DEFAULT_SEED,
    compute_class_counts,
    compute_class_weights,
    set_random_seed,
)


DEFAULT_RUN_NAME = "mobilenet_v2_feature_unweighted"
CHECKPOINT_REQUIRED_KEYS = {
    "epoch",
    "model_name",
    "model_state_dict",
    "class_names",
    "class_to_idx",
    "num_classes",
    "input_size",
    "normalization",
    "pretrained",
    "freeze_backbone",
    "unfreeze_last_n",
    "optimizer_state_dict",
    "scheduler_state_dict",
    "best_val_macro_f1",
    "best_val_loss",
    "training_config",
    "seed",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train Hand Gesture Recognition baseline (P5).")
    parser.add_argument("--model", choices=("mobilenet_v2", "resnet18"), default="mobilenet_v2")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--weighted-loss", action="store_true")
    freeze_group = parser.add_mutually_exclusive_group()
    freeze_group.add_argument("--freeze-backbone", dest="freeze_backbone", action="store_true")
    freeze_group.add_argument("--no-freeze-backbone", dest="freeze_backbone", action="store_false")
    parser.set_defaults(freeze_backbone=True)
    parser.add_argument("--unfreeze-last-n", type=int, default=0)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--min-delta", type=float, default=1e-4)
    parser.add_argument("--grad-clip", type=float, default=None, help="Default OFF; ví dụ 1.0")
    parser.add_argument("--run-name", default=DEFAULT_RUN_NAME)
    parser.add_argument("--resume", type=Path, default=None)
    parser.add_argument("--csv", type=Path, default=Path("data_split.csv"))
    return parser.parse_args()


def validate_args(args: argparse.Namespace) -> None:
    if args.epochs <= 0:
        raise ValueError("epochs phải > 0.")
    if args.batch_size <= 0:
        raise ValueError("batch-size phải > 0.")
    if not math.isfinite(args.lr) or args.lr <= 0:
        raise ValueError("lr phải là số hữu hạn > 0.")
    if not math.isfinite(args.weight_decay) or args.weight_decay < 0:
        raise ValueError("weight-decay phải là số hữu hạn >= 0.")
    if args.patience <= 0:
        raise ValueError("patience phải > 0.")
    if args.unfreeze_last_n < 0:
        raise ValueError("unfreeze-last-n phải >= 0.")
    if not args.freeze_backbone and args.unfreeze_last_n:
        raise ValueError("Không dùng --unfreeze-last-n cùng --no-freeze-backbone.")
    if args.grad_clip is not None and (not math.isfinite(args.grad_clip) or args.grad_clip <= 0):
        raise ValueError("grad-clip phải là số hữu hạn > 0.")
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", args.run_name):
        raise ValueError("run-name chỉ được chứa chữ, số, dấu gạch dưới, chấm hoặc gạch ngang.")
    if not args.freeze_backbone and args.lr > 1e-3:
        print("WARNING: Full fine-tuning thường nên dùng learning rate khoảng 1e-4 hoặc nhỏ hơn.")


def resolve_run_paths(run_name: str) -> tuple[Path, Path]:
    if run_name == DEFAULT_RUN_NAME:
        return Path("outputs"), Path("models")
    return Path("outputs") / "runs" / run_name, Path("models") / run_name


def validate_p4_config(path: Path = Path("outputs/model_config.json")) -> None:
    if not path.is_file():
        raise FileNotFoundError(f"Thiếu P4 model config: {path}")
    try:
        config = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"Không đọc được P4 model config '{path}': {exc}") from exc
    expected = {
        "num_classes": len(CLASS_NAMES),
        "class_names": list(CLASS_NAMES),
        "input_size": DEFAULT_IMAGE_SIZE,
        "input_channels": 3,
    }
    for key, value in expected.items():
        if config.get(key) != value:
            raise RuntimeError(f"P4 config mismatch '{key}': {config.get(key)} != {value}")
    normalization = config.get("normalization", {})
    if normalization.get("mean") != list(IMAGENET_MEAN) or normalization.get("std") != list(IMAGENET_STD):
        raise RuntimeError("P4 normalization config không khớp preprocessing P3.")


def transfer_mode(args: argparse.Namespace) -> str:
    if not args.freeze_backbone:
        return "Full Fine-tuning"
    if args.unfreeze_last_n:
        return f"Partial Fine-tuning (last {args.unfreeze_last_n} logical blocks)"
    return "Feature Extraction"


def create_optimizer(model: nn.Module, args: argparse.Namespace) -> torch.optim.Optimizer:
    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    if not trainable:
        raise RuntimeError("Không có parameter trainable cho optimizer.")
    try:
        return torch.optim.AdamW(trainable, lr=args.lr, weight_decay=args.weight_decay)
    except (ValueError, RuntimeError) as exc:
        raise RuntimeError(f"Không tạo được AdamW optimizer: {exc}") from exc


def create_criterion(weighted_loss: bool, class_weights: torch.Tensor, device: torch.device) -> nn.Module:
    return nn.CrossEntropyLoss(weight=class_weights.to(device) if weighted_loss else None)


def run_sanity_check(
    args: argparse.Namespace,
    train_loader,
    class_weights: torch.Tensor,
    device: torch.device,
) -> None:
    """Một update độc lập; model/optimizer này bị hủy trước training thật."""
    model = create_model(
        args.model,
        pretrained=True,
        freeze_backbone=args.freeze_backbone,
        unfreeze_last_n=args.unfreeze_last_n,
        seed=args.seed,
    ).to(device)
    optimizer = create_optimizer(model, args)
    criterion = create_criterion(args.weighted_loss, class_weights, device)
    images, labels = next(iter(train_loader))
    images, labels = images.to(device), labels.to(device)
    model.train()
    if args.freeze_backbone:
        keep_frozen_batchnorm_eval(model)
    optimizer.zero_grad(set_to_none=True)
    logits = forward_logits(model, images)
    loss = criterion(logits, labels)
    if not torch.isfinite(loss):
        raise RuntimeError("Sanity loss chứa NaN/Inf.")
    loss.backward()
    classifier_parameters = list(get_classifier_module(model).parameters())
    if not classifier_parameters or not all(parameter.grad is not None for parameter in classifier_parameters):
        raise RuntimeError("Sanity check: classifier không có gradient.")
    if not all(torch.isfinite(parameter.grad).all() for parameter in classifier_parameters if parameter.grad is not None):
        raise RuntimeError("Sanity check: classifier gradient chứa NaN/Inf.")
    if args.freeze_backbone and args.unfreeze_last_n == 0:
        if any(parameter.grad is not None for parameter in get_backbone_parameters(model, args.model)):
            raise RuntimeError("Sanity check: frozen backbone vẫn có gradient.")
    optimizer.step()
    print(f"Sanity forward/backward: PASS (loss={float(loss.detach()):.6f})")
    del model, optimizer, criterion, images, labels, logits, loss


def build_training_config(
    args: argparse.Namespace,
    device: torch.device,
    train_loader,
    val_loader,
    test_loader,
    class_weights: torch.Tensor,
) -> dict[str, object]:
    return {
        "run_name": args.run_name,
        "model_name": args.model,
        "num_classes": len(CLASS_NAMES),
        "class_names": list(CLASS_NAMES),
        "class_to_idx": CLASS_TO_IDX,
        "input_size": DEFAULT_IMAGE_SIZE,
        "batch_size": args.batch_size,
        "epochs": args.epochs,
        "lr": args.lr,
        "weight_decay": args.weight_decay,
        "optimizer": "AdamW",
        "scheduler": {"name": "ReduceLROnPlateau", "mode": "max", "factor": 0.5, "patience": 2},
        "early_stopping_patience": args.patience,
        "early_stopping_min_delta": args.min_delta,
        "weighted_loss": args.weighted_loss,
        "class_weights": {name: float(class_weights[index]) for index, name in enumerate(CLASS_NAMES)},
        "freeze_backbone": args.freeze_backbone,
        "unfreeze_last_n": args.unfreeze_last_n,
        "transfer_mode": transfer_mode(args),
        "frozen_backbone_batchnorm": "eval" if args.freeze_backbone else "train",
        "grad_clip": args.grad_clip,
        "seed": args.seed,
        "device": str(device),
        "pretrained": True,
        "train_size": len(train_loader.dataset),
        "val_size": len(val_loader.dataset),
        "test_size": len(test_loader.dataset),
        "test_policy": "RESERVED FOR P6; not iterated and no P5 metrics",
        "normalization": {"mean": list(IMAGENET_MEAN), "std": list(IMAGENET_STD)},
        "augmentation": {
            "resize": "aspect-ratio preserving + symmetric padding",
            "rotation_degrees": 10,
            "affine_translate": [0.05, 0.05],
            "affine_scale": [0.95, 1.05],
            "color_jitter": {"brightness": 0.1, "contrast": 0.1, "saturation": 0.05},
            "horizontal_flip": False,
        },
    }


def checkpoint_payload(
    epoch: int,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler,
    args: argparse.Namespace,
    config: dict[str, object],
    best_val_macro_f1: float,
    best_val_loss: float,
    best_epoch: int,
    best_metrics: dict[str, float],
    early_stopping: EarlyStopping,
) -> dict[str, object]:
    return {
        "epoch": epoch,
        "model_name": args.model,
        "model_state_dict": model.state_dict(),
        "class_names": list(CLASS_NAMES),
        "class_to_idx": CLASS_TO_IDX,
        "num_classes": len(CLASS_NAMES),
        "input_size": DEFAULT_IMAGE_SIZE,
        "normalization": {"mean": list(IMAGENET_MEAN), "std": list(IMAGENET_STD)},
        "pretrained": True,
        "freeze_backbone": args.freeze_backbone,
        "unfreeze_last_n": args.unfreeze_last_n,
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "best_val_macro_f1": best_val_macro_f1,
        "best_val_loss": best_val_loss,
        "best_epoch": best_epoch,
        "best_validation_metrics": best_metrics,
        "early_stopping_counter": early_stopping.counter,
        "training_config": config,
        "seed": args.seed,
    }


def save_checkpoint(payload: dict[str, object], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def load_checkpoint(path: Path, device: torch.device) -> dict[str, object]:
    if not path.is_file():
        raise FileNotFoundError(f"Không tồn tại checkpoint: {path}")
    try:
        checkpoint = torch.load(path, map_location=device, weights_only=False)
    except (OSError, RuntimeError, ValueError, EOFError) as exc:
        raise RuntimeError(f"Checkpoint lỗi/không đọc được '{path}': {exc}") from exc
    if not isinstance(checkpoint, dict):
        raise RuntimeError("Checkpoint phải là dictionary có metadata.")
    missing = sorted(CHECKPOINT_REQUIRED_KEYS - set(checkpoint))
    if missing:
        raise RuntimeError(f"Checkpoint thiếu key: {', '.join(missing)}")
    return checkpoint


def validate_resume_checkpoint(checkpoint: dict[str, object], args: argparse.Namespace) -> None:
    expected = {
        "model_name": args.model,
        "num_classes": len(CLASS_NAMES),
        "class_names": list(CLASS_NAMES),
        "class_to_idx": CLASS_TO_IDX,
        "freeze_backbone": args.freeze_backbone,
        "unfreeze_last_n": args.unfreeze_last_n,
    }
    for key, value in expected.items():
        if checkpoint.get(key) != value:
            raise RuntimeError(f"Resume checkpoint mismatch '{key}': {checkpoint.get(key)} != {value}")


def save_history(history: list[dict[str, float]], path: Path) -> None:
    columns = [
        "epoch",
        "train_loss", "train_accuracy", "train_macro_precision", "train_macro_recall", "train_macro_f1",
        "train_weighted_f1", "val_loss", "val_accuracy", "val_macro_precision", "val_macro_recall",
        "val_macro_f1", "val_weighted_f1", "learning_rate", "epoch_time_seconds",
    ]
    pd.DataFrame(history, columns=columns).to_csv(path, index=False, encoding="utf-8-sig")


def save_curves(history: list[dict[str, float]], output_dir: Path) -> None:
    frame = pd.DataFrame(history)
    charts = [
        ("loss_curve.png", "Training and Validation Loss", "Loss", "train_loss", "val_loss"),
        ("accuracy_curve.png", "Training and Validation Accuracy", "Accuracy", "train_accuracy", "val_accuracy"),
        ("f1_curve.png", "Training and Validation Macro F1", "Macro F1", "train_macro_f1", "val_macro_f1"),
    ]
    for filename, title, ylabel, train_column, val_column in charts:
        fig, axis = plt.subplots(figsize=(8, 5))
        axis.plot(frame["epoch"], frame[train_column], marker="o", label="Train")
        axis.plot(frame["epoch"], frame[val_column], marker="o", label="Validation")
        axis.set(title=title, xlabel="Epoch", ylabel=ylabel)
        axis.legend()
        axis.grid(alpha=0.25)
        fig.tight_layout()
        fig.savefig(output_dir / filename, dpi=160)
        plt.close(fig)


def make_observation(history: list[dict[str, float]], best_epoch: int) -> list[str]:
    last = history[-1]
    observations = [f"- Best validation Macro F1 đạt ở epoch {best_epoch}."]
    if last["train_accuracy"] - last["val_accuracy"] > 0.15 or (
        max(row["val_macro_f1"] for row in history) - last["val_macro_f1"] > 0.05
    ):
        observations.append("- Có dấu hiệu possible overfitting; đây chưa phải kết luận tuyệt đối.")
    else:
        observations.append("- Validation tương đối ổn định; chưa thấy khoảng cách overfitting lớn theo heuristic đơn giản.")
    if len(history) >= 2 and history[-1]["val_macro_f1"] > history[0]["val_macro_f1"]:
        observations.append("- Validation Macro F1 đã cải thiện so với epoch đầu.")
    observations.append("- Có thể cân nhắc weighted loss hoặc partial fine-tuning như experiment riêng sau baseline.")
    observations.append("- Test set không được dùng; final test evaluation dành cho P6.")
    return observations


def write_training_report(
    path: Path,
    args: argparse.Namespace,
    device: torch.device,
    config: dict[str, object],
    history: list[dict[str, float]],
    best_epoch: int,
    best_metrics: dict[str, float],
    early_stopped: bool,
    total_time: float,
) -> None:
    weights = config["class_weights"]
    lines = [
        "=" * 40,
        "P5 TRAINING REPORT",
        "=" * 40,
        f"Run name: {args.run_name}",
        f"Model: {'MobileNetV2' if args.model == 'mobilenet_v2' else 'ResNet18'}",
        "Pretrained: YES",
        f"Transfer mode: {transfer_mode(args)}",
        f"Weighted loss: {'YES' if args.weighted_loss else 'NO'}",
        f"Device: {device}",
        f"Train samples: {config['train_size']}",
        f"Validation samples: {config['val_size']}",
        f"Test samples: {config['test_size']} (NOT USED IN P5 METRIC EVALUATION)",
        f"Batch size: {args.batch_size}",
        f"Max epochs: {args.epochs}",
        f"Epochs completed: {len(history)}",
        f"Early stopping: {'Triggered' if early_stopped else 'Not triggered'}",
        f"Best epoch: {best_epoch}",
        f"Total training time: {total_time:.2f} seconds",
        "Frozen backbone BatchNorm strategy: eval mode during training",
        "",
        "=" * 40,
        "BEST VALIDATION METRICS",
        "=" * 40,
        f"Validation Loss: {best_metrics['loss']:.6f}",
        f"Validation Accuracy: {best_metrics['accuracy']:.6f}",
        f"Validation Macro Precision: {best_metrics['macro_precision']:.6f}",
        f"Validation Macro Recall: {best_metrics['macro_recall']:.6f}",
        f"Validation Macro F1: {best_metrics['macro_f1']:.6f}",
        f"Validation Weighted F1: {best_metrics['weighted_f1']:.6f}",
        "",
        "=" * 40,
        "TRAINING CONFIG",
        "=" * 40,
        f"LR: {args.lr}",
        f"Final LR: {history[-1]['learning_rate']}",
        f"Weight decay: {args.weight_decay}",
        "Optimizer: AdamW",
        "Scheduler: ReduceLROnPlateau (validation Macro F1)",
        f"Early stopping patience: {args.patience}",
        "",
        "=" * 40,
        "CLASS IMBALANCE",
        "=" * 40,
        "Class weights: N / (C * n_i)",
    ]
    lines.extend(f"{name}: {float(weights[name]):.6f}" for name in CLASS_NAMES)
    lines.extend([f"Applied: {'YES' if args.weighted_loss else 'NO'}", "", "=" * 40, "OBSERVATION", "=" * 40])
    lines.extend(make_observation(history, best_epoch))
    lines.append("=" * 40)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def verify_best_checkpoint(
    path: Path,
    args: argparse.Namespace,
    val_loader,
    device: torch.device,
) -> dict[str, object]:
    checkpoint = load_checkpoint(path, device)
    validate_resume_checkpoint(checkpoint, args)
    model = create_model(
        args.model,
        pretrained=False,
        freeze_backbone=args.freeze_backbone,
        unfreeze_last_n=args.unfreeze_last_n,
        seed=args.seed,
    ).to(device)
    try:
        model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    except RuntimeError as exc:
        raise RuntimeError(f"Best checkpoint model_state_dict không tương thích: {exc}") from exc
    images, _ = next(iter(val_loader))
    images = images[: min(2, len(images))].to(device)
    model.eval()
    with torch.no_grad():
        logits = forward_logits(model, images)
    if tuple(logits.shape) != (len(images), len(CLASS_NAMES)):
        raise RuntimeError("Best checkpoint reload output shape sai.")
    return checkpoint


def main() -> int:
    args = parse_args()
    try:
        validate_args(args)
        validate_p4_config()
        output_dir, model_dir = resolve_run_paths(args.run_name)
        output_dir.mkdir(parents=True, exist_ok=True)
        model_dir.mkdir(parents=True, exist_ok=True)
        device = get_device()
        print(f"Device: {device}")
        if device.type == "cpu":
            print("WARNING: Training đang chạy trên CPU; thời gian huấn luyện có thể dài.")
        set_random_seed(args.seed)

        # Loader sanity riêng; sau update thử sẽ tạo lại loader/model/optimizer từ seed ban đầu.
        sanity_train, sanity_val, sanity_test = create_dataloaders(
            args.csv, args.batch_size, DEFAULT_IMAGE_SIZE, args.num_workers, seed=args.seed
        )
        train_counts = compute_class_counts(sanity_train.dataset.targets)
        class_weights = compute_class_weights(train_counts)
        run_sanity_check(args, sanity_train, class_weights, device)
        del sanity_train, sanity_val, sanity_test

        set_random_seed(args.seed)
        train_loader, val_loader, test_loader = create_dataloaders(
            args.csv, args.batch_size, DEFAULT_IMAGE_SIZE, args.num_workers, seed=args.seed
        )
        config = build_training_config(args, device, train_loader, val_loader, test_loader, class_weights)
        (output_dir / "training_config.json").write_text(
            json.dumps(config, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )

        model = create_model(
            args.model,
            pretrained=True,
            freeze_backbone=args.freeze_backbone,
            unfreeze_last_n=args.unfreeze_last_n,
            seed=args.seed,
        ).to(device)
        criterion = create_criterion(args.weighted_loss, class_weights, device)
        optimizer = create_optimizer(model, args)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="max", factor=0.5, patience=2
        )
        early_stopping = EarlyStopping(args.patience, args.min_delta)
        start_epoch = 1
        best_val_macro_f1 = float("-inf")
        best_val_loss = float("inf")
        best_epoch = 0
        best_metrics: dict[str, float] = {}
        history: list[dict[str, float]] = []
        history_path = output_dir / "training_history.csv"
        best_path = model_dir / "best_model.pth"
        last_path = model_dir / "last_model.pth"

        if args.resume is not None:
            checkpoint = load_checkpoint(args.resume, device)
            validate_resume_checkpoint(checkpoint, args)
            model.load_state_dict(checkpoint["model_state_dict"], strict=True)
            optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
            scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
            start_epoch = int(checkpoint["epoch"]) + 1
            best_val_macro_f1 = float(checkpoint["best_val_macro_f1"])
            best_val_loss = float(checkpoint["best_val_loss"])
            best_epoch = int(checkpoint.get("best_epoch", checkpoint["epoch"]))
            best_metrics = dict(checkpoint.get("best_validation_metrics", {}))
            early_stopping.best_score = best_val_macro_f1
            early_stopping.counter = int(checkpoint.get("early_stopping_counter", 0))
            if history_path.is_file():
                history = pd.read_csv(history_path).query("epoch < @start_epoch").to_dict("records")
            if start_epoch > args.epochs:
                raise ValueError(
                    f"Checkpoint đã ở epoch {start_epoch - 1}; --epochs={args.epochs} không còn epoch để chạy."
                )
            print(f"Resume từ epoch {start_epoch} (best val Macro F1={best_val_macro_f1:.6f})")

        total_start = time.perf_counter()
        early_stopped = False
        try:
            for epoch in range(start_epoch, args.epochs + 1):
                epoch_start = time.perf_counter()
                train_metrics = train_one_epoch(
                    model,
                    train_loader,
                    criterion,
                    optimizer,
                    device,
                    freeze_batchnorm=args.freeze_backbone,
                    grad_clip=args.grad_clip,
                )
                val_metrics = validate_one_epoch(model, val_loader, criterion, device)
                scheduler.step(val_metrics["macro_f1"])
                improved, should_stop = early_stopping.step(val_metrics["macro_f1"])
                if improved:
                    best_val_macro_f1 = val_metrics["macro_f1"]
                    best_val_loss = val_metrics["loss"]
                    best_epoch = epoch
                    best_metrics = {key: float(value) for key, value in val_metrics.items() if key not in {"samples", "time_seconds"}}

                learning_rate = float(optimizer.param_groups[0]["lr"])
                row = {"epoch": epoch}
                for prefix, metrics in (("train", train_metrics), ("val", val_metrics)):
                    for key in ("loss", "accuracy", "macro_precision", "macro_recall", "macro_f1", "weighted_f1"):
                        row[f"{prefix}_{key}"] = float(metrics[key])
                row["learning_rate"] = learning_rate
                row["epoch_time_seconds"] = time.perf_counter() - epoch_start
                history.append(row)

                payload = checkpoint_payload(
                    epoch,
                    model,
                    optimizer,
                    scheduler,
                    args,
                    config,
                    best_val_macro_f1,
                    best_val_loss,
                    best_epoch,
                    best_metrics,
                    early_stopping,
                )
                if improved:
                    save_checkpoint(payload, best_path)
                save_checkpoint(payload, last_path)
                save_history(history, history_path)

                print(f"\nEpoch {epoch:02d}/{args.epochs}")
                print(
                    f"Train:      Loss={train_metrics['loss']:.4f}  Accuracy={train_metrics['accuracy']:.4f}  "
                    f"Macro F1={train_metrics['macro_f1']:.4f}"
                )
                print(
                    f"Validation: Loss={val_metrics['loss']:.4f}  Accuracy={val_metrics['accuracy']:.4f}  "
                    f"Macro F1={val_metrics['macro_f1']:.4f}  Weighted F1={val_metrics['weighted_f1']:.4f}"
                )
                print(
                    f"LR={learning_rate:.6g}  Best val Macro F1={best_val_macro_f1:.4f}  "
                    f"Epoch time={row['epoch_time_seconds']:.1f}s"
                )
                if should_stop:
                    early_stopped = True
                    print(f"Early stopping tại epoch {epoch}; không cải thiện sau {args.patience} epoch.")
                    break
        except KeyboardInterrupt:
            print("Training bị dừng bởi Ctrl+C. last_model.pth của epoch hoàn tất gần nhất đã được giữ.")
            return 130

        total_time = time.perf_counter() - total_start
        if not history or best_epoch <= 0 or not best_metrics:
            raise RuntimeError("Training kết thúc nhưng không có history/best validation checkpoint hợp lệ.")
        save_curves(history, output_dir)
        write_training_report(
            output_dir / "training_report.txt",
            args,
            device,
            config,
            history,
            best_epoch,
            best_metrics,
            early_stopped,
            total_time,
        )
        best_checkpoint = verify_best_checkpoint(best_path, args, val_loader, device)
        missing = sorted(CHECKPOINT_REQUIRED_KEYS - set(best_checkpoint))
        if missing:
            raise RuntimeError(f"Best checkpoint integrity FAIL, thiếu: {', '.join(missing)}")

        print("\n" + "=" * 40)
        print("P5 PASS")
        print("=" * 40)
        print(f"\nModel:\n{'MobileNetV2' if args.model == 'mobilenet_v2' else 'ResNet18'}")
        print("\nPretrained:\nYES")
        print(f"\nTransfer mode:\n{transfer_mode(args)}")
        print(f"\nWeighted loss:\n{'YES' if args.weighted_loss else 'NO'}")
        print(f"\nDevice:\n{device}")
        print(f"\nTrain samples:\n{len(train_loader.dataset)}")
        print(f"\nValidation samples:\n{len(val_loader.dataset)}")
        print(f"\nTest samples:\n{len(test_loader.dataset)}\nRESERVED FOR P6")
        print(f"\nMax epochs:\n{args.epochs}\n\nEpochs completed:\n{len(history)}")
        print(f"\nBest epoch:\n{best_epoch}")
        print(f"\nBest Validation Loss:\n{best_metrics['loss']:.6f}")
        print(f"\nBest Validation Accuracy:\n{best_metrics['accuracy']:.6f}")
        print(f"\nBest Validation Macro F1:\n{best_metrics['macro_f1']:.6f}")
        print(f"\nBest Validation Weighted F1:\n{best_metrics['weighted_f1']:.6f}")
        print(f"\nEarly stopping:\n{'YES' if early_stopped else 'NO'}")
        print(f"\nFinal LR:\n{history[-1]['learning_rate']}")
        print(f"\nTraining time:\n{total_time:.2f} seconds")
        print(f"\nCheckpoint:\n{best_path.as_posix()}")
        print("\nBest checkpoint reload:\nPASS")
        print("\nTest evaluation:\nNOT PERFORMED")
        print("\n" + "=" * 40 + "\n\nP5 PASS")
        return 0
    except (FileNotFoundError, ValueError, RuntimeError, OSError, KeyError, json.JSONDecodeError) as exc:
        print(f"P5 ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
