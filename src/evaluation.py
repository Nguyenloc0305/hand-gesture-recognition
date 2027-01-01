"""Các helper inference và phân tích final test set cho P6."""

from __future__ import annotations

import hashlib
import math
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    precision_score,
    recall_score,
)

from .model import create_model, forward_logits
from .preprocessing import IMAGENET_MEAN, IMAGENET_STD
from .utils import CLASS_NAMES, CLASS_TO_IDX, DEFAULT_IMAGE_SIZE


CHECKPOINT_KEYS = {
    "epoch",
    "model_name",
    "model_state_dict",
    "class_names",
    "class_to_idx",
    "num_classes",
    "input_size",
    "normalization",
    "best_val_macro_f1",
}
LABELS = list(range(len(CLASS_NAMES)))


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_and_validate_checkpoint(path: Path, device: torch.device) -> dict[str, object]:
    if not path.is_file():
        raise FileNotFoundError(f"Không tồn tại best checkpoint: {path}")
    try:
        checkpoint = torch.load(path, map_location=device, weights_only=False)
    except (OSError, RuntimeError, ValueError, EOFError) as exc:
        raise RuntimeError(f"Checkpoint corrupt/không đọc được '{path}': {exc}") from exc
    if not isinstance(checkpoint, dict):
        raise RuntimeError("Checkpoint phải là dictionary có metadata.")
    missing = sorted(CHECKPOINT_KEYS - set(checkpoint))
    if missing:
        raise RuntimeError(f"Checkpoint thiếu key: {', '.join(missing)}")
    expected = {
        "model_name": "mobilenet_v2",
        "num_classes": len(CLASS_NAMES),
        "class_names": list(CLASS_NAMES),
        "class_to_idx": CLASS_TO_IDX,
        "input_size": DEFAULT_IMAGE_SIZE,
    }
    for key, value in expected.items():
        if checkpoint.get(key) != value:
            raise RuntimeError(f"Checkpoint mismatch '{key}': {checkpoint.get(key)} != {value}")
    normalization = checkpoint.get("normalization", {})
    if normalization.get("mean") != list(IMAGENET_MEAN) or normalization.get("std") != list(IMAGENET_STD):
        raise RuntimeError("Checkpoint normalization không khớp preprocessing P3.")
    if int(checkpoint["epoch"]) <= 0:
        raise RuntimeError(f"Checkpoint epoch không hợp lệ: {checkpoint['epoch']}")
    if "best_epoch" in checkpoint and int(checkpoint["best_epoch"]) != int(checkpoint["epoch"]):
        raise RuntimeError("best_model.pth epoch không khớp best_epoch metadata.")
    return checkpoint


def build_model_from_checkpoint(checkpoint: dict[str, object], device: torch.device) -> torch.nn.Module:
    model = create_model(
        model_name=str(checkpoint["model_name"]),
        num_classes=int(checkpoint["num_classes"]),
        pretrained=False,
        freeze_backbone=bool(checkpoint.get("freeze_backbone", True)),
        unfreeze_last_n=int(checkpoint.get("unfreeze_last_n", 0)),
        seed=int(checkpoint.get("seed", 42)),
    )
    try:
        model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    except RuntimeError as exc:
        raise RuntimeError(f"Checkpoint state_dict không tương thích strict=True: {exc}") from exc
    return model.to(device).eval()


def sanity_check_batch(model: torch.nn.Module, batch, device: torch.device) -> None:
    images, labels, _ = batch
    if images.ndim != 4 or tuple(images.shape[1:]) != (3, DEFAULT_IMAGE_SIZE, DEFAULT_IMAGE_SIZE):
        raise RuntimeError(f"Test input shape sai: {tuple(images.shape)}")
    if labels.ndim != 1 or len(labels) != len(images):
        raise RuntimeError(f"Test label shape sai: {tuple(labels.shape)}")
    with torch.inference_mode():
        logits = forward_logits(model, images.to(device))
    if tuple(logits.shape) != (len(images), len(CLASS_NAMES)):
        raise RuntimeError(f"Sanity output shape sai: {tuple(logits.shape)}")


def run_inference(model: torch.nn.Module, test_loader, device: torch.device) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    model.eval()
    with torch.inference_mode():
        for images, labels, metadata in test_loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            logits = forward_logits(model, images)
            probabilities = torch.softmax(logits, dim=1)
            confidence, predictions = probabilities.max(dim=1)
            probabilities_cpu = probabilities.cpu().numpy()
            labels_cpu = labels.cpu().numpy()
            predictions_cpu = predictions.cpu().numpy()
            confidence_cpu = confidence.cpu().numpy()
            for index in range(len(labels_cpu)):
                true_idx = int(labels_cpu[index])
                pred_idx = int(predictions_cpu[index])
                row: dict[str, object] = {
                    "filepath": str(metadata["filepath"][index]),
                    "true_idx": true_idx,
                    "true_class": CLASS_NAMES[true_idx],
                    "pred_idx": pred_idx,
                    "pred_class": CLASS_NAMES[pred_idx],
                    "correct": true_idx == pred_idx,
                    "confidence": float(confidence_cpu[index]),
                }
                for class_index, class_name in enumerate(CLASS_NAMES):
                    row[f"prob_{class_name}"] = float(probabilities_cpu[index, class_index])
                row["original_group"] = str(metadata["original_group"][index])
                rows.append(row)
    if not rows:
        raise RuntimeError("Inference không tạo prediction nào.")
    frame = pd.DataFrame(rows)
    expected = len(test_loader.dataset)
    if len(frame) != expected:
        raise RuntimeError(f"Số predictions={len(frame)}, kỳ vọng {expected}.")
    if frame[["filepath", "true_idx", "pred_idx", "confidence"]].isna().any().any():
        raise RuntimeError("Prediction result có missing value quan trọng.")
    return frame


def compute_final_metrics(predictions: pd.DataFrame) -> dict[str, float]:
    targets = predictions["true_idx"].astype(int).to_numpy()
    predicted = predictions["pred_idx"].astype(int).to_numpy()
    metrics = {
        "accuracy": float(accuracy_score(targets, predicted)),
        "macro_precision": float(precision_score(targets, predicted, labels=LABELS, average="macro", zero_division=0)),
        "macro_recall": float(recall_score(targets, predicted, labels=LABELS, average="macro", zero_division=0)),
        "macro_f1": float(f1_score(targets, predicted, labels=LABELS, average="macro", zero_division=0)),
        "weighted_precision": float(
            precision_score(targets, predicted, labels=LABELS, average="weighted", zero_division=0)
        ),
        "weighted_recall": float(
            recall_score(targets, predicted, labels=LABELS, average="weighted", zero_division=0)
        ),
        "weighted_f1": float(f1_score(targets, predicted, labels=LABELS, average="weighted", zero_division=0)),
    }
    if not all(math.isfinite(value) for value in metrics.values()):
        raise RuntimeError(f"Final metrics chứa NaN/Inf: {metrics}")
    return metrics


def create_per_class_metrics(predictions: pd.DataFrame) -> pd.DataFrame:
    precision, recall, f1, support = precision_recall_fscore_support(
        predictions["true_idx"],
        predictions["pred_idx"],
        labels=LABELS,
        zero_division=0,
    )
    return pd.DataFrame(
        {
            "class": list(CLASS_NAMES),
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": support.astype(int),
        }
    )


def create_classification_report(predictions: pd.DataFrame) -> str:
    return classification_report(
        predictions["true_idx"],
        predictions["pred_idx"],
        labels=LABELS,
        target_names=list(CLASS_NAMES),
        digits=4,
        zero_division=0,
    )


def create_confusion_data(predictions: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    matrix = confusion_matrix(predictions["true_idx"], predictions["pred_idx"], labels=LABELS)
    row_sums = matrix.sum(axis=1, keepdims=True)
    normalized = np.divide(matrix, row_sums, out=np.zeros_like(matrix, dtype=float), where=row_sums != 0)
    pairs: list[dict[str, object]] = []
    for true_idx, true_class in enumerate(CLASS_NAMES):
        for pred_idx, pred_class in enumerate(CLASS_NAMES):
            count = int(matrix[true_idx, pred_idx])
            if true_idx != pred_idx and count > 0:
                pairs.append({"true_class": true_class, "pred_class": pred_class, "count": count})
    pair_frame = pd.DataFrame(pairs, columns=["true_class", "pred_class", "count"])
    if not pair_frame.empty:
        pair_frame = pair_frame.sort_values(["count", "true_class", "pred_class"], ascending=[False, True, True])
    return matrix, normalized, pair_frame.reset_index(drop=True)


def create_confidence_analysis(predictions: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, float | int]]:
    correct = predictions[predictions["correct"]]
    incorrect = predictions[~predictions["correct"]]
    rows: list[dict[str, object]] = []
    for scope, subset in (("overall", predictions), ("correct", correct), ("incorrect", incorrect)):
        rows.append(
            {
                "scope": scope,
                "class": "ALL",
                "support": len(subset),
                "mean_confidence": float(subset["confidence"].mean()) if len(subset) else np.nan,
                "median_confidence": float(subset["confidence"].median()) if len(subset) else np.nan,
            }
        )
    for class_name in CLASS_NAMES:
        subset = predictions[predictions["true_class"] == class_name]
        rows.append(
            {
                "scope": "true_class",
                "class": class_name,
                "support": len(subset),
                "mean_confidence": float(subset["confidence"].mean()),
                "median_confidence": float(subset["confidence"].median()),
            }
        )
    summary: dict[str, float | int] = {
        "correct_mean": float(correct["confidence"].mean()),
        "incorrect_mean": float(incorrect["confidence"].mean()) if len(incorrect) else float("nan"),
        "incorrect_high_confidence_090": int((incorrect["confidence"] >= 0.90).sum()),
    }
    for threshold in (0.50, 0.70, 0.80, 0.90):
        summary[f"below_{threshold:.2f}"] = int((predictions["confidence"] < threshold).sum())
    return pd.DataFrame(rows), summary


def create_group_metrics(predictions: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for group_name, group in predictions.groupby("original_group", sort=True):
        true_labels = sorted(group["true_idx"].astype(int).unique().tolist())
        rows.append(
            {
                "original_group": group_name,
                "support": len(group),
                "classes_present": ",".join(CLASS_NAMES[index] for index in true_labels),
                "class_coverage": len(true_labels),
                "accuracy": float(accuracy_score(group["true_idx"], group["pred_idx"])),
                "macro_f1_present_classes": float(
                    f1_score(
                        group["true_idx"],
                        group["pred_idx"],
                        labels=true_labels,
                        average="macro",
                        zero_division=0,
                    )
                ),
            }
        )
    return pd.DataFrame(rows)
