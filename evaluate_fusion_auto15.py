"""Fair P14 E0/E1/E2/E3 evaluation on one frozen detected validation subset."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support

from src.fusion_model import GestureFeatureFusionModel
from src.fusion_model_v2 import GestureFeatureFusionModelV2
from src.fusion_model_auto15 import GestureFeatureFusionAuto15
from src.utils import CLASS_NAMES


OUT = Path("outputs/p14")
EXPERIMENTS = ["E0_ROI_CNN", "E1_OLD15", "E2_NEW15", "E3_AUTO15"]


def load_head(path: str, model: torch.nn.Module) -> torch.nn.Module:
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    model.load_state_dict(checkpoint["fusion_model_state_dict"], strict=True); model.eval()
    return model


def predict(model: torch.nn.Module, cnn: np.ndarray, geometry: np.ndarray) -> np.ndarray:
    with torch.inference_mode():
        return model(torch.from_numpy(cnn), torch.from_numpy(geometry)).argmax(1).numpy()


def summarize(labels: np.ndarray, predictions: np.ndarray) -> tuple[dict, np.ndarray]:
    p, r, f, support = precision_recall_fscore_support(labels, predictions, labels=np.arange(6), zero_division=0)
    macro = precision_recall_fscore_support(labels, predictions, labels=np.arange(6), average="macro", zero_division=0)
    weighted = precision_recall_fscore_support(labels, predictions, labels=np.arange(6), average="weighted", zero_division=0)
    cm = confusion_matrix(labels, predictions, labels=np.arange(6))
    row = {"support": int(len(labels)), "accuracy": float(accuracy_score(labels, predictions)),
           "macro_precision": float(macro[0]), "macro_recall": float(macro[1]), "macro_f1": float(macro[2]),
           "weighted_f1": float(weighted[2]), "priority_recall_mean": float(r[[2, 3, 4, 5]].mean()),
           "hard3_recall_mean": float(r[[2, 3, 4]].mean()), "min_class_recall": float(r.min())}
    for i, name in enumerate(CLASS_NAMES):
        row[f"{name}_precision"], row[f"{name}_recall"], row[f"{name}_f1"] = float(p[i]), float(r[i]), float(f[i])
    for first, second in (("C", "Five"), ("Five", "C"), ("Point", "V"), ("V", "Point"),
                          ("B", "Five"), ("Five", "B"), ("A", "C"), ("C", "A")):
        row[f"{first}_to_{second}"] = int(cm[CLASS_NAMES.index(first), CLASS_NAMES.index(second)])
    return row, cm


def plot_confusion(matrix: np.ndarray) -> None:
    fig, ax = plt.subplots(figsize=(7, 6)); image = ax.imshow(matrix, cmap="Blues")
    for i in range(6):
        for j in range(6): ax.text(j, i, str(matrix[i, j]), ha="center", va="center")
    ax.set_xticks(range(6), CLASS_NAMES); ax.set_yticks(range(6), CLASS_NAMES)
    ax.set_xlabel("Predicted"); ax.set_ylabel("True"); ax.set_title("P14 AUTO15 validation confusion matrix")
    fig.colorbar(image, ax=ax); fig.tight_layout(); fig.savefig(OUT / "auto15_val_confusion_matrix.png", dpi=150); plt.close(fig)


def main() -> int:
    old = np.load("outputs/p10/fusion_val_inputs.npz")
    new = np.load("outputs/p12/fusion_v2_val_inputs.npz")
    auto = np.load(OUT / "cnn_logits_val.npz")
    for other in (new, auto):
        if not np.array_equal(old["labels"], other["labels"]) or not np.array_equal(old["filepaths"].astype(str), other["filepaths"].astype(str)):
            raise RuntimeError("E0/E1/E2/E3 validation subsets are not identical.")
    cnn, labels = old["cnn_logits"].astype(np.float32), old["labels"].astype(np.int64)
    models = {"E1_OLD15": (load_head("models/p10/best_feature_fusion_model.pth", GestureFeatureFusionModel()), old["geometry"].astype(np.float32)),
              "E2_NEW15": (load_head("models/p12/best_feature_fusion_v2_model.pth", GestureFeatureFusionModelV2()), new["geometry"].astype(np.float32)),
              "E3_AUTO15": (load_head("models/p14/best_feature_fusion_auto15_model.pth", GestureFeatureFusionAuto15()), auto["geometry"].astype(np.float32))}
    predictions = {"E0_ROI_CNN": cnn.argmax(1)}
    predictions.update({name: predict(model, cnn, geometry) for name, (model, geometry) in models.items()})
    rows, matrices = [], {}
    for name in EXPERIMENTS:
        row, matrices[name] = summarize(labels, predictions[name]); row = {"experiment": name, **row}; rows.append(row)
        pd.DataFrame({"filepath": old["filepaths"].astype(str), "true_index": labels,
                      "predicted_index": predictions[name]}).to_csv(OUT / f"{name.lower()}_val_predictions.csv", index=False)
    comparison = pd.DataFrame(rows); comparison.to_csv(OUT / "e0_e1_e2_e3_comparison.csv", index=False, encoding="utf-8-sig")
    plot_confusion(matrices["E3_AUTO15"])
    fig, ax = plt.subplots(figsize=(8, 5)); ax.bar(["E0", "E1", "E2", "E3"], comparison.macro_f1)
    ax.set_ylim(.95, 1.0); ax.set_ylabel("Macro F1"); ax.set_title("Same detected validation subset")
    for i, value in enumerate(comparison.macro_f1): ax.text(i, value, f"{value:.6f}", ha="center", va="bottom")
    fig.tight_layout(); fig.savefig(OUT / "e0_e1_e2_e3_macro_f1.png", dpi=150); plt.close(fig)
    recalls = comparison.set_index("experiment")[[f"{c}_recall" for c in CLASS_NAMES]].loc[["E1_OLD15", "E2_NEW15", "E3_AUTO15"]]
    fig, ax = plt.subplots(figsize=(10, 5)); x = np.arange(6); width = .25
    for offset, (name, row) in zip((-.25, 0, .25), recalls.iterrows()): ax.bar(x + offset, row, width, label=name)
    ax.set_xticks(x, CLASS_NAMES); ax.set_ylim(.9, 1.01); ax.set_ylabel("Recall"); ax.legend(); fig.tight_layout()
    fig.savefig(OUT / "e1_e2_e3_per_class_recall.png", dpi=150); plt.close(fig)

    selection = json.loads((OUT / "selected_features_15.json").read_text(encoding="utf-8"))
    e0, e1, e2, e3 = [comparison.iloc[i] for i in range(4)]
    best_macro, best_priority, best_min = max(e1.macro_f1, e2.macro_f1), max(e1.priority_recall_mean, e2.priority_recall_mean), max(e1.min_class_recall, e2.min_class_recall)
    macro_ok = e3.macro_f1 >= best_macro - .002; priority_ok = e3.priority_recall_mean >= best_priority - .005
    min_ok = e3.min_class_recall >= best_min - .02
    verdict = "SELECTED" if macro_ok and priority_ok and min_ok else "NOT SELECTED"
    reason = (f"Macro tolerance={'PASS' if macro_ok else 'FAIL'}; priority tolerance={'PASS' if priority_ok else 'FAIL'}; "
              f"min-recall major-degradation guard (0.020)={'PASS' if min_ok else 'FAIL'}. Engineering heuristics, not significance tests.")
    lines = ["========================================", "P14 AUTOMATIC BEST-15 FEATURE SELECTION", "========================================", "",
             "Purpose:", "Automatically select 15 features from OLD15 + NEW15 pool.", "Training: YES, TRAIN/VALIDATION only",
             "Test used: NO", "P13 used for training: NO", "", "POOL", "OLD features: 15", "NEW features: 15", "Total: 30", "",
             "SELECTION METHOD", "Stage A: TRAIN quality/redundancy diagnostic", "Stage B: TRAIN ANOVA + mutual information",
             "Stage C: TRAIN ExtraTrees importance", "Stage D: 5-fold TRAIN-only greedy forward selection",
             "Selection score: 0.70 Macro F1 + 0.20 priority recall + 0.10 minimum recall", "", "SELECTED 15"]
    lines += [f"{i}. {name}" for i, name in enumerate(selection["selected_feature_names"], 1)]
    lines += [f"OLD selected: {selection['old_feature_count']}", f"NEW selected: {selection['new_feature_count']}", "", "TRAIN CV",
              f"Macro F1: {selection['cv_macro_f1']:.6f}", f"Priority recall mean: {selection['cv_priority_mean']:.6f}",
              f"Minimum class recall: {selection['cv_min_recall']:.6f}", "", "VALIDATION COMPARISON"]
    for row in (e0, e1, e2, e3): lines += [str(row.experiment), f"Accuracy: {row.accuracy:.6f}", f"Macro F1: {row.macro_f1:.6f}", f"Priority Recall: {row.priority_recall_mean:.6f}"]
    lines += [f"E3 Hard3 Recall: {e3.hard3_recall_mean:.6f}", f"E3 Min Class Recall: {e3.min_class_recall:.6f}", "", "AUTO15 PER CLASS"]
    lines += [f"{name} Recall: {e3[f'{name}_recall']:.6f}" for name in CLASS_NAMES]
    lines += ["", "PAIR CONFUSIONS", f"C -> Five: {int(e3.C_to_Five)}", f"Five -> C: {int(e3.Five_to_C)}",
              f"Point -> V: {int(e3.Point_to_V)}", f"V -> Point: {int(e3.V_to_Point)}", "", "SELECTION VERDICT",
              f"AUTO15: {verdict}", f"Reason: {reason}", "", "DEPLOYMENT", "demo_before.py", "demo_after.py", "demo_optimized.py", "demo_auto15.py", "",
              "LIMITATIONS", "- Feature selection uses original dataset train distribution.", "- Offline validation may not predict live behavior.",
              "- P13 revealed live trade-offs but was not used for selection.", "- MediaPipe remains required for geometric features.",
              "- Live verification of AUTO15 requires a new controlled session.", "- Consecutive webcam frames are not part of training.", "", "========================================"]
    (OUT / "p14_report.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (OUT / "p14_selection.json").write_text(json.dumps({"verdict": verdict, "reason": reason, "macro_tolerance": .002,
        "priority_tolerance": .005, "min_recall_major_degradation_threshold": .02}, indent=2) + "\n", encoding="utf-8")
    print(comparison[["experiment", "accuracy", "macro_f1", "priority_recall_mean", "min_class_recall"]].to_string(index=False))
    print(f"AUTO15 verdict: {verdict} - {reason}")
    return 0


if __name__ == "__main__": raise SystemExit(main())
