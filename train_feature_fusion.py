"""P10: train-only geometry extraction and validation-only late-fusion training.

The frozen test split is never loaded by this program.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mediapipe as mp
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
)
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset, TensorDataset

from src.fusion_model import GestureFeatureFusionModel
from src.geometric_features import CSV_FEATURE_NAMES, FEATURE_NAMES, extract_geometric_features
from src.inference import _build_model, _load_checkpoint
from src.model import forward_logits, get_device
from src.preprocessing import IMAGENET_MEAN, IMAGENET_STD, get_eval_transform
from src.utils import CLASS_NAMES, CLASS_TO_IDX, DEFAULT_IMAGE_SIZE, set_random_seed


OUTPUT_DIR = Path("outputs/p10")
MODEL_DIR = Path("models/p10")
ROI_CHECKPOINT = Path("models/p8/best_roi_model.pth")
ROI_MANIFEST = Path("outputs/p8/roi_manifest.csv")
FEATURE_CSV = OUTPUT_DIR / "geometric_features.csv"
CHECKPOINT_PATH = MODEL_DIR / "best_feature_fusion_model.pth"
SEED = 42
SCALER_EPSILON = 1e-6


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_manifest() -> pd.DataFrame:
    frame = pd.read_csv(ROI_MANIFEST)
    required = {
        "filepath", "class_name", "split", "original_group", "detected",
        "x_min", "y_min", "x_max", "y_max",
    }
    if missing := sorted(required - set(frame.columns)):
        raise RuntimeError(f"ROI manifest thiếu cột: {missing}")
    split_values = set(frame["split"].astype(str))
    if split_values != {"train", "val"}:
        raise RuntimeError(f"P10 chỉ chấp nhận train/val ROI manifest, nhận {sorted(split_values)}")
    if len(frame) != 4621 or frame.filepath.duplicated().any():
        raise RuntimeError("ROI manifest không khớp frozen train+val count/uniqueness.")
    detected = frame[frame.detected.astype(bool)].copy().reset_index(drop=True)
    counts = detected.split.value_counts().to_dict()
    if counts != {"train": 3504, "val": 754}:
        raise RuntimeError(f"Detected subset không khớp P8: {counts}")
    return detected


def extract_feature_table(detected: pd.DataFrame) -> pd.DataFrame:
    if FEATURE_CSV.is_file():
        cached = pd.read_csv(FEATURE_CSV)
        expected = ["filepath", "class_name", "split", "original_group", "detected", *CSV_FEATURE_NAMES]
        if list(cached.columns) == expected and list(cached.filepath) == list(detected.filepath):
            values = cached[CSV_FEATURE_NAMES].to_numpy(dtype=np.float32)
            if values.shape == (len(detected), 15) and np.isfinite(values).all():
                print(f"Reuse validated feature cache: {FEATURE_CSV} ({len(cached)} rows)", flush=True)
                return cached
        raise RuntimeError("Existing geometric_features.csv không khớp frozen P8 subset; không overwrite.")

    rows: list[dict[str, object]] = []
    failures: list[dict[str, str]] = []
    start = time.perf_counter()
    print(f"Extracting MediaPipe landmarks for {len(detected)} historical detected train+val samples...", flush=True)
    with mp.solutions.hands.Hands(
        static_image_mode=True,
        max_num_hands=1,
        min_detection_confidence=0.50,
    ) as hands:
        for index, record in enumerate(detected.itertuples(index=False), start=1):
            try:
                with Image.open(Path(str(record.filepath))) as image:
                    rgb = np.asarray(image.convert("RGB"))
                result = hands.process(rgb)
                hand_lists = list(result.multi_hand_landmarks or [])
                if not hand_lists:
                    raise RuntimeError("no_hand_detected_on_landmark_replay")
                features = extract_geometric_features(hand_lists[0])
                row = {
                    "filepath": str(record.filepath),
                    "class_name": str(record.class_name),
                    "split": str(record.split),
                    "original_group": str(record.original_group),
                    "detected": True,
                }
                row.update(dict(zip(CSV_FEATURE_NAMES, map(float, features))))
                rows.append(row)
            except Exception as exc:
                failures.append({"filepath": str(record.filepath), "error": f"{type(exc).__name__}: {exc}"})
            if index % 250 == 0:
                print(f"Landmarks: {index}/{len(detected)}; failures={len(failures)}", flush=True)
    if failures:
        pd.DataFrame(failures).to_csv(OUTPUT_DIR / "geometric_feature_failures.csv", index=False)
        raise RuntimeError(
            f"Landmark replay failed for {len(failures)} historical detected samples; "
            "fair P8 subset cannot be preserved. See geometric_feature_failures.csv."
        )
    frame = pd.DataFrame(rows, columns=[
        "filepath", "class_name", "split", "original_group", "detected", *CSV_FEATURE_NAMES,
    ])
    if len(frame) != len(detected) or not np.isfinite(frame[CSV_FEATURE_NAMES].to_numpy()).all():
        raise RuntimeError("Geometric feature output count/finite invariant failed.")
    frame.to_csv(FEATURE_CSV, index=False, encoding="utf-8-sig")
    print(f"Feature extraction complete in {time.perf_counter()-start:.1f}s", flush=True)
    return frame


def save_scaler_and_summaries(features: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    train = features[features.split.eq("train")].copy()
    values = train[CSV_FEATURE_NAMES].to_numpy(dtype=np.float64)
    mean, std = values.mean(axis=0), values.std(axis=0, ddof=0)
    if not np.isfinite(mean).all() or not np.isfinite(std).all():
        raise RuntimeError("Train-only scaler contains NaN/Inf.")
    scaler = {
        "feature_names": FEATURE_NAMES,
        "mean": mean.tolist(),
        "std": std.tolist(),
        "epsilon": SCALER_EPSILON,
        "fit_split": "train",
        "fit_support": len(train),
        "test_used": False,
    }
    (OUTPUT_DIR / "feature_scaler.json").write_text(json.dumps(scaler, indent=2) + "\n", encoding="utf-8")
    statistics = pd.DataFrame({
        "feature_name": FEATURE_NAMES,
        "mean": mean,
        "std": std,
        "min": values.min(axis=0),
        "max": values.max(axis=0),
        "median": np.median(values, axis=0),
        "fit_split": "train",
    })
    statistics.to_csv(OUTPUT_DIR / "geometric_feature_statistics.csv", index=False, encoding="utf-8-sig")
    class_summary = train.groupby("class_name", sort=False)[CSV_FEATURE_NAMES].mean().reindex(CLASS_NAMES)
    class_summary.index.name = "class_name"
    class_summary.to_csv(OUTPUT_DIR / "feature_class_summary.csv", encoding="utf-8-sig")
    samples = features.groupby("class_name", sort=False, group_keys=False).head(3)
    samples.to_csv(OUTPUT_DIR / "geometric_feature_samples.csv", index=False, encoding="utf-8-sig")
    return mean.astype(np.float32), std.astype(np.float32)


class ROIInputDataset(Dataset):
    def __init__(self, records: pd.DataFrame, geometry: np.ndarray) -> None:
        self.records = records.reset_index(drop=True)
        self.geometry = np.asarray(geometry, dtype=np.float32)
        self.transform = get_eval_transform(DEFAULT_IMAGE_SIZE)
        if len(self.records) != len(self.geometry):
            raise ValueError("ROI records/geometry length mismatch.")

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int):
        row = self.records.iloc[index]
        with Image.open(Path(str(row.filepath))) as image:
            image = image.convert("RGB")
            box = tuple(int(row[name]) for name in ("x_min", "y_min", "x_max", "y_max"))
            roi = image.crop(box)
            tensor = self.transform(roi)
        return tensor, torch.from_numpy(self.geometry[index]), int(CLASS_TO_IDX[str(row.class_name)]), str(row.filepath)


def precompute_split(
    split: str,
    detected: pd.DataFrame,
    feature_table: pd.DataFrame,
    mean: np.ndarray,
    std: np.ndarray,
    roi_model: nn.Module,
    device: torch.device,
) -> dict[str, np.ndarray]:
    records = detected[detected.split.eq(split)].copy().reset_index(drop=True)
    feature_rows = feature_table[feature_table.split.eq(split)].copy().reset_index(drop=True)
    if list(records.filepath) != list(feature_rows.filepath):
        raise RuntimeError(f"{split} sample alignment mismatch.")
    raw = feature_rows[CSV_FEATURE_NAMES].to_numpy(dtype=np.float32)
    standardized = (raw - mean) / (std + SCALER_EPSILON)
    loader = DataLoader(ROIInputDataset(records, standardized), batch_size=64, shuffle=False, num_workers=0)
    logits_parts: list[np.ndarray] = []
    geometry_parts: list[np.ndarray] = []
    labels_parts: list[np.ndarray] = []
    filepaths: list[str] = []
    roi_model.eval()
    with torch.inference_mode():
        for images, geometry, labels, paths in loader:
            logits = forward_logits(roi_model, images.to(device)).cpu().numpy().astype(np.float32)
            logits_parts.append(logits)
            geometry_parts.append(geometry.numpy().astype(np.float32))
            labels_parts.append(labels.numpy().astype(np.int64))
            filepaths.extend(paths)
    data = {
        "cnn_logits": np.concatenate(logits_parts),
        "geometry": np.concatenate(geometry_parts),
        "labels": np.concatenate(labels_parts),
        "filepaths": np.asarray(filepaths),
    }
    if data["cnn_logits"].shape != (len(records), 6) or data["geometry"].shape != (len(records), 15):
        raise RuntimeError(f"{split} precompute shape invariant failed.")
    if not np.isfinite(data["cnn_logits"]).all() or not np.isfinite(data["geometry"]).all():
        raise RuntimeError(f"{split} precompute contains NaN/Inf.")
    np.savez_compressed(OUTPUT_DIR / f"fusion_{split}_inputs.npz", **data)
    print(f"Precomputed {split}: {len(records)} samples", flush=True)
    return data


def metric_bundle(labels: np.ndarray, predictions: np.ndarray) -> dict[str, object]:
    precision, recall, f1, support = precision_recall_fscore_support(
        labels, predictions, labels=np.arange(len(CLASS_NAMES)), zero_division=0,
    )
    macro = precision_recall_fscore_support(labels, predictions, average="macro", zero_division=0)
    weighted = precision_recall_fscore_support(labels, predictions, average="weighted", zero_division=0)
    matrix = confusion_matrix(labels, predictions, labels=np.arange(len(CLASS_NAMES)))
    per_class = {
        name: {"precision": float(precision[i]), "recall": float(recall[i]), "f1": float(f1[i]), "support": int(support[i])}
        for i, name in enumerate(CLASS_NAMES)
    }
    return {
        "support": int(len(labels)),
        "accuracy": float(accuracy_score(labels, predictions)),
        "macro_precision": float(macro[0]),
        "macro_recall": float(macro[1]),
        "macro_f1": float(macro[2]),
        "weighted_f1": float(weighted[2]),
        "per_class": per_class,
        "confusion_matrix": matrix,
        "V_to_Point": int(matrix[CLASS_TO_IDX["V"], CLASS_TO_IDX["Point"]]),
        "Point_to_V": int(matrix[CLASS_TO_IDX["Point"], CLASS_TO_IDX["V"]]),
    }


def evaluate_fusion(model: nn.Module, data: dict[str, np.ndarray], criterion: nn.Module, device: torch.device) -> tuple[float, dict[str, object], np.ndarray]:
    cnn = torch.from_numpy(data["cnn_logits"]).to(device)
    geometry = torch.from_numpy(data["geometry"]).to(device)
    labels = torch.from_numpy(data["labels"]).to(device)
    model.eval()
    with torch.inference_mode():
        logits = model(cnn, geometry)
        loss = float(criterion(logits, labels).item())
        predictions = logits.argmax(dim=1).cpu().numpy()
    return loss, metric_bundle(data["labels"], predictions), predictions


def train_fusion(train_data: dict[str, np.ndarray], val_data: dict[str, np.ndarray], device: torch.device, roi_hash: str, mean: np.ndarray, std: np.ndarray) -> tuple[nn.Module, pd.DataFrame, dict[str, object], float]:
    counts = np.bincount(train_data["labels"], minlength=6)
    weights_np = len(train_data["labels"]) / (len(CLASS_NAMES) * counts)
    weights = torch.tensor(weights_np, dtype=torch.float32, device=device)
    criterion = nn.CrossEntropyLoss(weight=weights)
    model = GestureFeatureFusionModel().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=2)
    dataset = TensorDataset(
        torch.from_numpy(train_data["cnn_logits"]),
        torch.from_numpy(train_data["geometry"]),
        torch.from_numpy(train_data["labels"]),
    )
    loader = DataLoader(dataset, batch_size=64, shuffle=True, generator=torch.Generator().manual_seed(SEED))
    history: list[dict[str, float | int]] = []
    best_f1, best_epoch, stale = -math.inf, 0, 0
    best_state: dict[str, torch.Tensor] | None = None
    best_metrics: dict[str, object] | None = None
    start = time.perf_counter()
    for epoch in range(1, 31):
        model.train(); total_loss = 0.0; train_labels: list[np.ndarray] = []; train_preds: list[np.ndarray] = []
        for cnn, geometry, labels in loader:
            cnn, geometry, labels = cnn.to(device), geometry.to(device), labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(cnn, geometry); loss = criterion(logits, labels)
            loss.backward(); optimizer.step()
            total_loss += float(loss.item()) * len(labels)
            train_labels.append(labels.cpu().numpy()); train_preds.append(logits.argmax(1).detach().cpu().numpy())
        train_metrics = metric_bundle(np.concatenate(train_labels), np.concatenate(train_preds))
        val_loss, val_metrics, _ = evaluate_fusion(model, val_data, criterion, device)
        scheduler.step(float(val_metrics["macro_f1"]))
        row = {
            "epoch": epoch, "train_loss": total_loss / len(dataset),
            "train_accuracy": train_metrics["accuracy"], "train_macro_f1": train_metrics["macro_f1"],
            "val_loss": val_loss, "val_accuracy": val_metrics["accuracy"],
            "val_macro_precision": val_metrics["macro_precision"], "val_macro_recall": val_metrics["macro_recall"],
            "val_macro_f1": val_metrics["macro_f1"], "val_weighted_f1": val_metrics["weighted_f1"],
            "learning_rate": optimizer.param_groups[0]["lr"],
        }
        history.append(row)
        print(f"Epoch {epoch:02d}: train_f1={row['train_macro_f1']:.6f} val_f1={row['val_macro_f1']:.6f} val_acc={row['val_accuracy']:.6f}", flush=True)
        if float(val_metrics["macro_f1"]) > best_f1:
            best_f1 = float(val_metrics["macro_f1"]); best_epoch = epoch; stale = 0
            best_state = copy.deepcopy(model.state_dict()); best_metrics = copy.deepcopy(val_metrics)
        else:
            stale += 1
            if stale >= 5:
                print(f"Early stopping at epoch {epoch}", flush=True); break
    seconds = time.perf_counter() - start
    if best_state is None or best_metrics is None:
        raise RuntimeError("Fusion training produced no best state.")
    model.load_state_dict(best_state, strict=True); model.eval()
    checkpoint = {
        "fusion_model_state_dict": best_state,
        "roi_checkpoint_path": str(ROI_CHECKPOINT).replace("\\", "/"),
        "roi_checkpoint_sha256": roi_hash,
        "class_names": list(CLASS_NAMES), "class_to_idx": CLASS_TO_IDX,
        "feature_names": FEATURE_NAMES, "feature_mean": mean.tolist(), "feature_std": std.tolist(),
        "feature_scaler_epsilon": SCALER_EPSILON, "num_geometric_features": 15,
        "fusion_input_dim": 21, "fusion_hidden_dim": 64, "fusion_output_dim": 6,
        "roi_padding_ratio": 0.20, "mediapipe_detection_confidence": 0.50,
        "best_epoch": best_epoch, "best_val_macro_f1": best_f1,
        "best_val_accuracy": float(best_metrics["accuracy"]), "best_validation_metrics": best_metrics,
        "class_weights": dict(zip(CLASS_NAMES, map(float, weights_np))),
        "optimizer": "AdamW", "lr": 1e-3, "weight_decay": 1e-4,
        "seed": SEED, "test_used": False,
    }
    torch.save(checkpoint, CHECKPOINT_PATH)
    return model, pd.DataFrame(history), checkpoint, seconds


def comparison_row(method: str, metrics: dict[str, object]) -> dict[str, object]:
    row = {key: metrics[key] for key in ("support", "accuracy", "macro_precision", "macro_recall", "macro_f1", "weighted_f1")}
    row["method"] = method
    for name in CLASS_NAMES:
        values = metrics["per_class"][name]
        for metric in ("precision", "recall", "f1"):
            row[f"{name}_{metric}"] = values[metric]
    row["V_to_Point"], row["Point_to_V"] = metrics["V_to_Point"], metrics["Point_to_V"]
    return row


def save_plots_and_reports(history: pd.DataFrame, roi_metrics: dict[str, object], fusion_metrics: dict[str, object], checkpoint: dict[str, object], training_seconds: float) -> None:
    history.to_csv(OUTPUT_DIR / "fusion_training_history.csv", index=False, encoding="utf-8-sig")
    for column, filename, ylabel in (("val_loss", "fusion_loss_curve.png", "Loss"), ("val_macro_f1", "fusion_f1_curve.png", "Macro F1")):
        fig, axis = plt.subplots(figsize=(8, 5))
        axis.plot(history.epoch, history[column], marker="o", label=f"Validation {ylabel}")
        train_column = "train_loss" if column == "val_loss" else "train_macro_f1"
        axis.plot(history.epoch, history[train_column], marker=".", label=f"Train {ylabel}")
        axis.set_xlabel("Epoch"); axis.set_ylabel(ylabel); axis.grid(alpha=0.3); axis.legend(); fig.tight_layout()
        fig.savefig(OUTPUT_DIR / filename, dpi=150); plt.close(fig)
    matrix = np.asarray(fusion_metrics["confusion_matrix"])
    fig, axis = plt.subplots(figsize=(7, 6)); image = axis.imshow(matrix, cmap="Blues"); fig.colorbar(image, ax=axis)
    axis.set_xticks(range(6), CLASS_NAMES); axis.set_yticks(range(6), CLASS_NAMES)
    axis.set_xlabel("Predicted"); axis.set_ylabel("True"); axis.set_title("P10 fusion validation confusion matrix")
    for i in range(6):
        for j in range(6): axis.text(j, i, str(matrix[i, j]), ha="center", va="center")
    fig.tight_layout(); fig.savefig(OUTPUT_DIR / "fusion_val_confusion_matrix.png", dpi=150); plt.close(fig)
    comparison = pd.DataFrame([
        comparison_row("roi_cnn_only", roi_metrics),
        comparison_row("roi_cnn_plus_15_features", fusion_metrics),
    ])
    ordered = ["method", "support", "accuracy", "macro_precision", "macro_recall", "macro_f1", "weighted_f1"]
    ordered += [f"{name}_{metric}" for name in CLASS_NAMES for metric in ("precision", "recall", "f1")]
    ordered += ["V_to_Point", "Point_to_V"]
    comparison[ordered].to_csv(OUTPUT_DIR / "roi_vs_fusion.csv", index=False, encoding="utf-8-sig")
    lines = [
        "=" * 40, "P10 FUSION TRAINING REPORT", "=" * 40,
        f"Best epoch: {checkpoint['best_epoch']}",
        f"Validation Accuracy: {fusion_metrics['accuracy']:.6f}",
        f"Validation Macro Precision: {fusion_metrics['macro_precision']:.6f}",
        f"Validation Macro Recall: {fusion_metrics['macro_recall']:.6f}",
        f"Validation Macro F1: {fusion_metrics['macro_f1']:.6f}",
        f"Validation Weighted F1: {fusion_metrics['weighted_f1']:.6f}", "", "Per-class:",
    ]
    for name in CLASS_NAMES:
        values = fusion_metrics["per_class"][name]
        lines.append(f"{name}: precision={values['precision']:.6f}, recall={values['recall']:.6f}, f1={values['f1']:.6f}, support={values['support']}")
    lines += [
        "", f"V -> Point: {fusion_metrics['V_to_Point']}", f"Point -> V: {fusion_metrics['Point_to_V']}",
        f"Training time: {training_seconds:.2f} seconds", f"Class weights: {checkpoint['class_weights']}",
        "P8 ROI CNN frozen: YES", "Test used: NO",
    ]
    (OUTPUT_DIR / "fusion_training_report.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True); MODEL_DIR.mkdir(parents=True, exist_ok=True)
    set_random_seed(SEED); device = get_device(); print(f"Device: {device}", flush=True)
    detected = read_manifest()
    feature_table = extract_feature_table(detected)
    mean, std = save_scaler_and_summaries(feature_table)
    metadata = _load_checkpoint(ROI_CHECKPOINT, device)
    if not metadata.get("roi_enabled") or metadata.get("roi_padding_ratio") != 0.20 or metadata.get("min_detection_confidence") != 0.5:
        raise RuntimeError("P8 ROI checkpoint metadata mismatch.")
    roi_model = _build_model(metadata, device)
    for parameter in roi_model.parameters(): parameter.requires_grad = False
    if any(parameter.requires_grad for parameter in roi_model.parameters()):
        raise RuntimeError("P8 ROI CNN freeze failed.")
    train_data = precompute_split("train", detected, feature_table, mean, std, roi_model, device)
    val_data = precompute_split("val", detected, feature_table, mean, std, roi_model, device)
    roi_metrics = metric_bundle(val_data["labels"], val_data["cnn_logits"].argmax(axis=1))
    roi_hash = sha256(ROI_CHECKPOINT)
    model, history, checkpoint, seconds = train_fusion(train_data, val_data, device, roi_hash, mean, std)
    weights = torch.tensor([checkpoint["class_weights"][name] for name in CLASS_NAMES], device=device)
    _, fusion_metrics, _ = evaluate_fusion(model, val_data, nn.CrossEntropyLoss(weight=weights), device)
    save_plots_and_reports(history, roi_metrics, fusion_metrics, checkpoint, seconds)
    print("P10 fusion training complete", flush=True)
    print(f"Best epoch={checkpoint['best_epoch']} val_accuracy={fusion_metrics['accuracy']:.6f} val_macro_f1={fusion_metrics['macro_f1']:.6f}")
    print("Test used: NO")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
