"""P8 Phase B: train a fresh ImageNet MobileNetV2 classifier on detected hand ROIs only."""

from __future__ import annotations

import argparse
import copy
import json
import math
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import pandas as pd
import torch
from torch import nn

from src.experiments import (
    analyze_validation, atomic_save_checkpoint, history_row, plot_history,
    save_confusion_matrix, validation_predictions,
)
from src.model import count_parameters, create_model, forward_logits, get_device
from src.preprocessing import IMAGENET_MEAN, IMAGENET_STD
from src.roi_dataset import create_roi_dataloaders, read_and_validate_roi_manifest
from src.training import EarlyStopping, train_one_epoch, validate_one_epoch
from src.utils import CLASS_NAMES, CLASS_TO_IDX, DEFAULT_IMAGE_SIZE, DEFAULT_SEED, set_random_seed


OUTPUT_DIR = Path("outputs/p8")
MODEL_DIR = Path("models/p8")
CHECKPOINT_PATH = MODEL_DIR / "best_roi_model.pth"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train P8 ROI model; test split is unsupported.")
    parser.add_argument("--manifest", default="outputs/p8/roi_manifest.csv")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--max-epochs", type=int, default=20)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def class_weights_from_detected_train(manifest: pd.DataFrame) -> tuple[torch.Tensor, dict[str, float]]:
    train = manifest[(manifest.split == "train") & manifest.detected.astype(bool)]
    counts = train.class_name.value_counts()
    missing = [name for name in CLASS_NAMES if int(counts.get(name, 0)) == 0]
    if missing:
        raise RuntimeError(f"Zero detected training samples for classes: {missing}")
    values = [len(train) / (len(CLASS_NAMES) * int(counts[name])) for name in CLASS_NAMES]
    return torch.tensor(values, dtype=torch.float32), dict(zip(CLASS_NAMES, values))


def gradient_sanity(model: nn.Module, loader, criterion: nn.Module, device: torch.device) -> None:
    sanity = copy.deepcopy(model).to(device)
    optimizer = torch.optim.AdamW((p for p in sanity.parameters() if p.requires_grad), lr=1e-3, weight_decay=1e-4)
    images, labels = next(iter(loader)); images, labels = images.to(device), labels.to(device)
    logits = forward_logits(sanity, images); loss = criterion(logits, labels)
    optimizer.zero_grad(set_to_none=True); loss.backward()
    gradients = [p.grad for p in sanity.parameters() if p.requires_grad]
    if not gradients or not any(g is not None and torch.isfinite(g).all() and g.abs().sum() > 0 for g in gradients):
        raise RuntimeError("ROI classifier gradient sanity failed.")
    optimizer.step()
    print(f"Gradient sanity: PASS (loss={float(loss.detach()):.6f})", flush=True)


def checkpoint_payload(
    model: nn.Module, optimizer, scheduler, weights: dict[str, float], epoch: int,
    val_metrics: dict[str, float], train_coverage: float, val_coverage: float,
    args: argparse.Namespace, training_seconds: float,
) -> dict[str, object]:
    return {
        "experiment_name": "P8_mediapipe_roi", "model_name": "mobilenet_v2",
        "model_state_dict": model.state_dict(), "class_names": list(CLASS_NAMES),
        "class_to_idx": CLASS_TO_IDX, "num_classes": len(CLASS_NAMES), "input_size": DEFAULT_IMAGE_SIZE,
        "normalization": {"mean": list(IMAGENET_MEAN), "std": list(IMAGENET_STD)},
        "transfer_mode": "Feature Extraction", "unfreeze_last_n": 0,
        "roi_enabled": True, "roi_detector": "mediapipe", "roi_padding_ratio": 0.20,
        "min_detection_confidence": 0.5, "weighted_loss": True, "class_weights": weights,
        "best_epoch": epoch, "epoch": epoch, "best_val_macro_f1": float(val_metrics["macro_f1"]),
        "best_val_loss": float(val_metrics["loss"]), "best_validation_metrics": val_metrics,
        "train_detection_coverage": train_coverage, "val_detection_coverage": val_coverage,
        "trainable_params": count_parameters(model)["trainable"], "seed": args.seed,
        "test_evaluation": "NOT PERFORMED", "training_time_seconds": training_seconds,
        "training_config": {
            "optimizer": "AdamW", "lr": 1e-3, "weight_decay": 1e-4,
            "scheduler": "ReduceLROnPlateau(mode=max,factor=0.5,patience=2)",
            "max_epochs": args.max_epochs, "early_stopping_patience": args.patience,
            "checkpoint_metric": "validation_macro_f1", "augmentation": "P3 unchanged after ROI crop",
            "initialization": "ImageNet pretrained; fresh 6-class classifier; no P7 warm start",
        },
        "optimizer_state_dict": optimizer.state_dict(), "scheduler_state_dict": scheduler.state_dict(),
    }


def write_training_report(checkpoint: dict[str, object], per_class: pd.DataFrame, pairs: pd.DataFrame,
                          train_total: int, val_total: int, train_detected: int, val_detected: int) -> None:
    metrics = checkpoint["best_validation_metrics"]
    by_class = per_class.set_index("class")
    def pair(true_name: str, pred_name: str) -> int:
        match = pairs[(pairs.true_class == true_name) & (pairs.pred_class == pred_name)]
        return 0 if match.empty else int(match.iloc[0]["count"])
    effective = float(metrics["accuracy"]) * val_detected / val_total
    lines = [
        "=" * 40, "P8 ROI TRAINING REPORT", "=" * 40,
        "Model: MobileNetV2", "Input: MediaPipe Hand ROI", "Pretrained: ImageNet",
        "Transfer: Feature Extraction", "Weighted loss: YES", "ROI padding: 0.20",
        "Detection confidence: 0.50", "Test used: NO", "",
        f"Train total: {train_total}", f"Train detected: {train_detected}",
        f"Train coverage: {train_detected/train_total:.6f}", f"Validation total: {val_total}",
        f"Validation detected: {val_detected}", f"Validation coverage: {val_detected/val_total:.6f}",
        f"Class weights: {checkpoint['class_weights']}", "",
        f"Best epoch: {checkpoint['best_epoch']}", f"Val detected-subset Accuracy: {metrics['accuracy']:.6f}",
        f"Val detected-subset Macro F1: {metrics['macro_f1']:.6f}",
        f"Effective correct rate: {effective:.6f}",
        f"V Recall: {by_class.loc['V','recall']:.6f}", f"V F1: {by_class.loc['V','f1']:.6f}",
        f"Point Recall: {by_class.loc['Point','recall']:.6f}", f"Point F1: {by_class.loc['Point','f1']:.6f}",
        f"V -> Point: {pair('V','Point')}", f"Point -> V: {pair('Point','V')}",
        f"Training time: {checkpoint['training_time_seconds']:.2f} seconds", "",
        "Classifier metrics apply only to detected validation samples; effective correct rate counts detector failures as system failures.",
        "Test evaluation: NOT PERFORMED", "=" * 40,
    ]
    (OUTPUT_DIR / "roi_training_report.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    args = parse_args()
    if args.batch_size <= 0 or args.num_workers < 0 or args.max_epochs <= 0 or args.patience <= 0:
        raise ValueError("Invalid positive training configuration.")
    phase = json.loads((OUTPUT_DIR / "phase_a_status.json").read_text(encoding="utf-8"))
    if not phase.get("training_allowed"):
        raise RuntimeError("P8 Phase A NOT PASS; ROI training is blocked.")
    print("WARNING: P8 ROI training may take significant time on CPU. Test is not loaded.", flush=True)
    set_random_seed(args.seed); device = get_device(); print(f"Device: {device}", flush=True)
    manifest = read_and_validate_roi_manifest(args.manifest)
    train_total, val_total = int((manifest.split == "train").sum()), int((manifest.split == "val").sum())
    train_detected = int(((manifest.split == "train") & manifest.detected.astype(bool)).sum())
    val_detected = int(((manifest.split == "val") & manifest.detected.astype(bool)).sum())
    train_loader, val_loader = create_roi_dataloaders(args.manifest, args.batch_size, num_workers=args.num_workers, seed=args.seed)
    weight_tensor, weight_dict = class_weights_from_detected_train(manifest)
    model = create_model("mobilenet_v2", pretrained=True, freeze_backbone=True, unfreeze_last_n=0, seed=args.seed).to(device)
    counts = count_parameters(model)
    if counts["trainable"] != 7686:
        raise RuntimeError(f"ROI feature-extraction trainable count mismatch: {counts}")
    criterion = nn.CrossEntropyLoss(weight=weight_tensor.to(device))
    gradient_sanity(model, train_loader, criterion, device)
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=1e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=2)
    early = EarlyStopping(patience=args.patience)
    history: list[dict[str, float]] = []; training_start = time.perf_counter()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True); MODEL_DIR.mkdir(parents=True, exist_ok=True)
    for epoch in range(1, args.max_epochs + 1):
        epoch_start = time.perf_counter()
        train_metrics = train_one_epoch(model, train_loader, criterion, optimizer, device, freeze_batchnorm=True)
        val_metrics = validate_one_epoch(model, val_loader, criterion, device)
        scheduler.step(val_metrics["macro_f1"])
        improved, should_stop = early.step(val_metrics["macro_f1"])
        history.append(history_row(epoch, train_metrics, val_metrics, optimizer.param_groups[0]["lr"], time.perf_counter()-epoch_start))
        pd.DataFrame(history).to_csv(OUTPUT_DIR / "roi_training_history.csv", index=False, encoding="utf-8-sig")
        if improved:
            payload = checkpoint_payload(
                model, optimizer, scheduler, weight_dict, epoch, val_metrics,
                train_detected/train_total, val_detected/val_total, args, time.perf_counter()-training_start,
            )
            atomic_save_checkpoint(payload, CHECKPOINT_PATH)
        print(f"Epoch {epoch:02d}/{args.max_epochs} train_f1={train_metrics['macro_f1']:.6f} "
              f"val_f1={val_metrics['macro_f1']:.6f} val_loss={val_metrics['loss']:.6f} "
              f"best={'YES' if improved else 'NO'}", flush=True)
        if should_stop:
            print(f"Early stopping at epoch {epoch}.", flush=True); break
    plot_history(history, OUTPUT_DIR, "roi")
    checkpoint = torch.load(CHECKPOINT_PATH, map_location=device, weights_only=False)
    reload_model = create_model("mobilenet_v2", pretrained=False, freeze_backbone=True, seed=args.seed).to(device).eval()
    reload_model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    images, _ = next(iter(val_loader)); logits = forward_logits(reload_model, images.to(device))
    if logits.shape[1] != 6 or not torch.isfinite(logits).all():
        raise RuntimeError("Best ROI checkpoint reload sanity failed.")
    print("Best checkpoint reload sanity: PASS", flush=True)
    predictions = validation_predictions(reload_model, val_loader, device)
    metrics, per_class, matrix, pairs = analyze_validation(predictions)
    predictions.to_csv(OUTPUT_DIR / "roi_val_predictions.csv", index=False, encoding="utf-8-sig")
    per_class.to_csv(OUTPUT_DIR / "roi_val_per_class_metrics.csv", index=False, encoding="utf-8-sig")
    save_confusion_matrix(matrix, OUTPUT_DIR / "roi_val_confusion_matrix.png", "P8 ROI Detected Validation Confusion Matrix")
    write_training_report(checkpoint, per_class, pairs, train_total, val_total, train_detected, val_detected)
    print(f"P8 ROI TRAINING PASS: best_epoch={checkpoint['best_epoch']}, val_macro_f1={metrics['macro_f1']:.6f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
