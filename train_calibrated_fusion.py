"""Train P15 scratch and P14-warm-start heads with domain-aware sampling."""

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
from torch.utils.data import DataLoader, TensorDataset, WeightedRandomSampler

from src.calibrated_fusion_model import CalibratedFusionModel
from src.utils import CLASS_NAMES, CLASS_TO_IDX, set_random_seed


OUT, MODEL_OUT = Path("outputs/p15"), Path("models/p15")
P14_PATH, P8_PATH = Path("models/p14/best_feature_fusion_auto15_model.pth"), Path("models/p8/best_roi_model.pth")
SEED = 42


def sha256(path: Path) -> str: return hashlib.sha256(path.read_bytes()).hexdigest()


def load_npz(path: Path) -> dict[str, np.ndarray]:
    data = np.load(path); return {key: data[key] for key in data.files}


def metrics(labels, predictions) -> dict:
    p, r, f, _ = precision_recall_fscore_support(labels, predictions, labels=np.arange(6), zero_division=0)
    return {"accuracy": float(accuracy_score(labels, predictions)), "macro_f1": float(f.mean()),
            "priority_recall": float(r[[2, 3, 4, 5]].mean()), "min_recall": float(r.min()),
            "recalls": {name: float(r[i]) for i, name in enumerate(CLASS_NAMES)}}


def evaluate(model, data, criterion, device):
    model.eval(); labels = data["labels"].astype(np.int64)
    with torch.inference_mode():
        logits = model(torch.from_numpy(data["cnn_logits"].astype(np.float32)).to(device),
                       torch.from_numpy(data["geometry"].astype(np.float32)).to(device))
        loss = float(criterion(logits, torch.from_numpy(labels).to(device)))
    return loss, metrics(labels, logits.argmax(1).cpu().numpy())


def train_one(initialization, train, original_val, calibration_val, p14, device):
    set_random_seed(SEED); model = CalibratedFusionModel().to(device)
    lr = 1e-3 if initialization == "scratch" else 1e-4
    if initialization == "warmstart": model.load_state_dict(p14["fusion_model_state_dict"], strict=True)
    counts = np.bincount(train["labels"], minlength=6); class_weights = len(train["labels"])/(6*counts)
    criterion = nn.CrossEntropyLoss(weight=torch.tensor(class_weights, dtype=torch.float32, device=device))
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=.5, patience=2)
    domains = train["domains"]; n_original, n_cal = int((domains == 0).sum()), int((domains == 1).sum())
    sample_weights = np.where(domains == 0, .60/n_original, .40/n_cal)
    sampler = WeightedRandomSampler(torch.as_tensor(sample_weights, dtype=torch.double), num_samples=len(train["labels"]),
                                    replacement=True, generator=torch.Generator().manual_seed(SEED))
    dataset = TensorDataset(torch.from_numpy(train["cnn_logits"]), torch.from_numpy(train["geometry"]), torch.from_numpy(train["labels"]))
    loader = DataLoader(dataset, batch_size=64, sampler=sampler)
    best_score, best_state, best_epoch, best_original, best_cal, stale = -math.inf, None, 0, None, None, 0
    history, started = [], time.perf_counter()
    for epoch in range(1, 31):
        model.train(); total = 0.
        for cnn, geometry, labels in loader:
            cnn, geometry, labels = cnn.to(device), geometry.to(device), labels.to(device)
            optimizer.zero_grad(set_to_none=True); output = model(cnn, geometry); loss = criterion(output, labels)
            loss.backward(); optimizer.step(); total += float(loss.detach())*len(labels)
        original_loss, original = evaluate(model, original_val, criterion, device)
        calibration_loss, calibration = evaluate(model, calibration_val, criterion, device)
        score = .45*calibration["macro_f1"] + .25*calibration["priority_recall"] + .20*original["macro_f1"] + .10*calibration["min_recall"]
        scheduler.step(score)
        history.append({"initialization": initialization, "epoch": epoch, "train_loss": total/len(dataset),
                        "original_val_loss": original_loss, "calibration_val_loss": calibration_loss,
                        "original_val_macro_f1": original["macro_f1"], "calibration_val_macro_f1": calibration["macro_f1"],
                        "calibration_priority_recall": calibration["priority_recall"], "calibration_min_recall": calibration["min_recall"],
                        "selection_score": score, "learning_rate": optimizer.param_groups[0]["lr"]})
        print(f"{initialization} epoch {epoch:02d}: orig={original['macro_f1']:.6f} cal={calibration['macro_f1']:.6f} score={score:.6f}", flush=True)
        if score > best_score:
            best_score, best_epoch, stale = score, epoch, 0; best_state = copy.deepcopy(model.state_dict())
            best_original, best_cal = copy.deepcopy(original), copy.deepcopy(calibration)
        else:
            stale += 1
            if stale >= 5: break
    payload = {"model_version": "p15_calibrated", "initialization": initialization,
               "fusion_model_state_dict": best_state, "p14_checkpoint": P14_PATH.as_posix(), "p14_checkpoint_sha256": sha256(P14_PATH),
               "p8_checkpoint": P8_PATH.as_posix(), "p8_checkpoint_sha256": sha256(P8_PATH),
               "selected_auto15_names": p14["selected_feature_names"], "selected_indices": p14["selected_pool_indices"],
               "pool_feature_names": p14["pool_feature_names"], "pool_mean": p14["pool_mean"], "pool_std": p14["pool_std"],
               "feature_scaler_epsilon": p14["feature_scaler_epsilon"], "class_names": list(CLASS_NAMES), "class_to_idx": CLASS_TO_IDX,
               "fusion_input_dim": 21, "hidden_dim": 64, "original_train_support": n_original,
               "calibration_train_support": n_cal, "calibration_val_support": len(calibration_val["labels"]),
               "domain_sampling_ratio": {"original": .60, "calibration": .40}, "domain_loss_multiplier": 1.0,
               "loss_weights": dict(zip(CLASS_NAMES, map(float, class_weights))), "optimizer": "AdamW", "learning_rate": lr,
               "weight_decay": 1e-4, "best_epoch": best_epoch, "original_val_metrics": best_original,
               "calibration_val_metrics": best_cal, "selection_score": best_score,
               "selection_score_formula": ".45*cal_macro_f1 + .25*cal_priority_recall + .20*original_macro_f1 + .10*cal_min_recall",
               "original_domain_degradation": best_original["macro_f1"] < .98, "test_used": False,
               "P11_used": False, "P13_used": False, "roi_cnn_frozen": True, "auto15_feature_set_fixed": True,
               "seed": SEED, "training_time_seconds": time.perf_counter()-started}
    torch.save(payload, MODEL_OUT/f"calibrated_{initialization}_best.pth")
    return payload, pd.DataFrame(history)


def main() -> int:
    required = [OUT/"calibration_train_inputs.npz", OUT/"calibration_val_inputs.npz"]
    if not all(path.is_file() for path in required): raise RuntimeError("Run audit and prepare_live_calibration.py after collection first.")
    original_train, original_val = load_npz(Path("outputs/p14/cnn_logits_train.npz")), load_npz(Path("outputs/p14/cnn_logits_val.npz"))
    calibration_train, calibration_val = load_npz(required[0]), load_npz(required[1])
    train = {"cnn_logits": np.concatenate((original_train["cnn_logits"], calibration_train["cnn_logits"])).astype(np.float32),
             "geometry": np.concatenate((original_train["geometry"], calibration_train["geometry"])).astype(np.float32),
             "labels": np.concatenate((original_train["labels"], calibration_train["labels"])).astype(np.int64),
             "domains": np.concatenate((np.zeros(len(original_train["labels"]), np.int64), np.ones(len(calibration_train["labels"]), np.int64)))}
    p14 = torch.load(P14_PATH, map_location="cpu", weights_only=False); device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    payloads, histories = [], []
    for initialization in ("scratch", "warmstart"):
        payload, history = train_one(initialization, train, original_val, calibration_val, p14, device)
        payloads.append(payload); histories.append(history)
    winner = max(payloads, key=lambda item: item["selection_score"])
    torch.save(winner, MODEL_OUT/"best_calibrated_fusion_model.pth")
    history = pd.concat(histories, ignore_index=True); history.to_csv(OUT/"calibrated_training_history.csv", index=False, encoding="utf-8-sig")
    for filename, columns, label in (("calibrated_loss_curve.png", ["original_val_loss", "calibration_val_loss"], "Loss"),
                                     ("calibrated_macro_f1_curve.png", ["original_val_macro_f1", "calibration_val_macro_f1"], "Macro F1")):
        fig, axes = plt.subplots(1, 2, figsize=(12, 4), sharey=True)
        for axis, init in zip(axes, ("scratch", "warmstart")):
            subset = history[history.initialization.eq(init)]
            for column in columns: axis.plot(subset.epoch, subset[column], marker=".", label=column)
            axis.set_title(init); axis.set_xlabel("Epoch"); axis.set_ylabel(label); axis.grid(alpha=.3); axis.legend()
        fig.tight_layout(); fig.savefig(OUT/filename, dpi=150); plt.close(fig)
    lines = ["P15 CALIBRATED TRAINING REPORT", "", "P8 CNN frozen: YES", "P14 AUTO15 features/scaler fixed: YES",
             "Training domains: original TRAIN + calibration TRAIN", "Sampling target: 60% original / 40% calibration", "Test/P11/P13 used: NO", ""]
    for item in payloads:
        lines += [item["initialization"].upper(), f"Best epoch: {item['best_epoch']}", f"Selection score: {item['selection_score']:.6f}",
                  f"Original val Macro F1: {item['original_val_metrics']['macro_f1']:.6f}",
                  f"Calibration val Macro F1: {item['calibration_val_metrics']['macro_f1']:.6f}",
                  f"Calibration priority recall: {item['calibration_val_metrics']['priority_recall']:.6f}",
                  f"Calibration min recall: {item['calibration_val_metrics']['min_recall']:.6f}",
                  f"Training seconds: {item['training_time_seconds']:.2f}", ""]
    lines += [f"Selected: {winner['initialization'].upper()}", "Checkpoint: models/p15/best_calibrated_fusion_model.pth"]
    (OUT/"calibrated_training_report.txt").write_text("\n".join(lines)+"\n", encoding="utf-8")
    print(f"Selected {winner['initialization']} score={winner['selection_score']:.6f}")
    return 0


if __name__ == "__main__": raise SystemExit(main())
