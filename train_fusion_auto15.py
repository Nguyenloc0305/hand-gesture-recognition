"""Train only the P14 AUTO15 fusion head; P8 logits are frozen and precomputed."""

from __future__ import annotations

import copy
import hashlib
import json
import math
from pathlib import Path
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.fusion_model_auto15 import GestureFeatureFusionAuto15
from src.geometric_features_pool import FEATURE_POOL_NAMES
from src.model import get_device
from src.utils import CLASS_NAMES, CLASS_TO_IDX, set_random_seed


OUT, MODEL_OUT = Path("outputs/p14"), Path("models/p14")
ROI_CHECKPOINT = Path("models/p8/best_roi_model.pth")
CHECKPOINT = MODEL_OUT / "best_feature_fusion_auto15_model.pth"
SEED = 42


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def make_inputs(split: str, selected: dict, scaler: dict) -> dict[str, np.ndarray]:
    shared = np.load(Path("outputs/p10") / f"fusion_{split}_inputs.npz")
    pool = pd.read_csv(OUT / "feature_pool_30.csv")
    rows = pool[pool.split.eq(split)].reset_index(drop=True)
    if list(shared["filepaths"].astype(str)) != list(rows.filepath.astype(str)):
        raise RuntimeError(f"Shared CNN logits / pool mismatch for {split}.")
    raw = rows[FEATURE_POOL_NAMES].to_numpy(np.float32)
    z = (raw - np.asarray(scaler["mean"], np.float32)) / (np.asarray(scaler["std"], np.float32) + float(scaler["epsilon"]))
    geometry = z[:, selected["selected_indices_in_pool30"]].astype(np.float32)
    data = {"cnn_logits": shared["cnn_logits"].astype(np.float32), "geometry": geometry,
            "labels": shared["labels"].astype(np.int64), "filepaths": shared["filepaths"].astype(str)}
    if geometry.shape != (len(rows), 15) or not all(np.isfinite(v).all() for k, v in data.items() if k != "filepaths"):
        raise RuntimeError(f"Invalid AUTO15 input for {split}.")
    np.savez_compressed(OUT / f"cnn_logits_{split}.npz", **data)
    return data


def metrics(labels: np.ndarray, predictions: np.ndarray) -> dict[str, float]:
    macro = precision_recall_fscore_support(labels, predictions, labels=np.arange(6), average="macro", zero_division=0)
    weighted = precision_recall_fscore_support(labels, predictions, labels=np.arange(6), average="weighted", zero_division=0)
    return {"accuracy": float(accuracy_score(labels, predictions)), "macro_precision": float(macro[0]),
            "macro_recall": float(macro[1]), "macro_f1": float(macro[2]), "weighted_f1": float(weighted[2])}


def evaluate(model: nn.Module, data: dict, criterion: nn.Module, device: torch.device):
    model.eval()
    with torch.inference_mode():
        logits = model(torch.from_numpy(data["cnn_logits"]).to(device), torch.from_numpy(data["geometry"]).to(device))
        labels = torch.from_numpy(data["labels"]).to(device)
        return float(criterion(logits, labels)), metrics(data["labels"], logits.argmax(1).cpu().numpy())


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True); MODEL_OUT.mkdir(parents=True, exist_ok=True)
    set_random_seed(SEED); device = get_device()
    selected = json.loads((OUT / "selected_features_15.json").read_text(encoding="utf-8"))
    scaler = json.loads((OUT / "feature_pool_scaler_30.json").read_text(encoding="utf-8"))
    if selected["validation_used_for_selection"] or selected["test_used"] or selected["p13_used_for_selection"]:
        raise RuntimeError("Selection leakage policy failed.")
    train, val = make_inputs("train", selected, scaler), make_inputs("val", selected, scaler)
    counts = np.bincount(train["labels"], minlength=6)
    weight_values = len(train["labels"]) / (6 * counts)
    criterion = nn.CrossEntropyLoss(weight=torch.tensor(weight_values, dtype=torch.float32, device=device))
    model = GestureFeatureFusionAuto15().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=.5, patience=2)
    dataset = TensorDataset(torch.from_numpy(train["cnn_logits"]), torch.from_numpy(train["geometry"]), torch.from_numpy(train["labels"]))
    loader = DataLoader(dataset, batch_size=64, shuffle=True, generator=torch.Generator().manual_seed(SEED))
    best_f1, best_state, best_metrics, best_epoch, stale = -math.inf, None, None, 0, 0
    history, started = [], time.perf_counter()
    for epoch in range(1, 31):
        model.train(); total = 0.; truths, predictions = [], []
        for cnn, geometry, labels in loader:
            cnn, geometry, labels = cnn.to(device), geometry.to(device), labels.to(device)
            optimizer.zero_grad(set_to_none=True); logits = model(cnn, geometry); loss = criterion(logits, labels)
            loss.backward(); optimizer.step(); total += float(loss) * len(labels)
            truths.append(labels.cpu().numpy()); predictions.append(logits.argmax(1).detach().cpu().numpy())
        train_metrics = metrics(np.concatenate(truths), np.concatenate(predictions))
        val_loss, val_metrics = evaluate(model, val, criterion, device); scheduler.step(val_metrics["macro_f1"])
        history.append({"epoch": epoch, "train_loss": total / len(dataset), "train_macro_f1": train_metrics["macro_f1"],
                        "val_loss": val_loss, **{f"val_{k}": v for k, v in val_metrics.items()},
                        "learning_rate": optimizer.param_groups[0]["lr"]})
        print(f"Epoch {epoch:02d}: train_f1={train_metrics['macro_f1']:.6f} val_f1={val_metrics['macro_f1']:.6f}", flush=True)
        if val_metrics["macro_f1"] > best_f1:
            best_f1, best_epoch, stale = val_metrics["macro_f1"], epoch, 0
            best_state, best_metrics = copy.deepcopy(model.state_dict()), copy.deepcopy(val_metrics)
        else:
            stale += 1
            if stale >= 5: break
    payload = {"fusion_version": "auto15", "pool_size": 30, "selected_count": 15,
               "selected_feature_names": selected["selected_feature_names"],
               "selected_pool_indices": selected["selected_indices_in_pool30"],
               "pool_feature_names": FEATURE_POOL_NAMES, "pool_mean": scaler["mean"], "pool_std": scaler["std"],
               "feature_scaler_epsilon": scaler["epsilon"], "fusion_model_state_dict": best_state,
               "roi_checkpoint": str(ROI_CHECKPOINT).replace("\\", "/"), "roi_checkpoint_sha256": sha256(ROI_CHECKPOINT),
               "class_names": list(CLASS_NAMES), "class_to_idx": CLASS_TO_IDX, "fusion_input_dim": 21,
               "hidden_dim": 64, "best_epoch": best_epoch, "best_val_accuracy": best_metrics["accuracy"],
               "best_val_macro_f1": best_metrics["macro_f1"], "best_validation_metrics": best_metrics,
               "class_weights": dict(zip(CLASS_NAMES, map(float, weight_values))), "seed": SEED,
               "test_used": False, "p13_used_for_training": False, "roi_cnn_frozen": True,
               "training_time_seconds": time.perf_counter() - started}
    torch.save(payload, CHECKPOINT)
    frame = pd.DataFrame(history); frame.to_csv(OUT / "auto15_training_history.csv", index=False, encoding="utf-8-sig")
    for y1, y2, filename, label in (("train_loss", "val_loss", "auto15_loss_curve.png", "Loss"),
                                    ("train_macro_f1", "val_macro_f1", "auto15_f1_curve.png", "Macro F1")):
        fig, ax = plt.subplots(figsize=(8, 5)); ax.plot(frame.epoch, frame[y1], marker=".", label="Train")
        ax.plot(frame.epoch, frame[y2], marker="o", label="Validation"); ax.set_xlabel("Epoch"); ax.set_ylabel(label)
        ax.grid(alpha=.3); ax.legend(); fig.tight_layout(); fig.savefig(OUT / filename, dpi=150); plt.close(fig)
    print(f"P14 training complete: best_epoch={best_epoch} val_macro_f1={best_f1:.6f}")
    print("P8 CNN frozen: YES; test used: NO; P13 used: NO")
    return 0


if __name__ == "__main__": raise SystemExit(main())
