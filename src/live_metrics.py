"""Metrics and reporting for P11 controlled live same-frame evaluation."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

from .utils import CLASS_NAMES


PREDICTION_STATES = (*CLASS_NAMES, "Unknown", "No hand")


def system_metrics(frame: pd.DataFrame, system: str) -> dict[str, float | int]:
    total = len(frame)
    if total == 0:
        return {key: 0.0 for key in (
            "total_frames", "accuracy", "macro_precision", "macro_recall", "macro_f1", "weighted_f1",
            "unknown_rate", "no_hand_rate", "valid_prediction_rate", "avg_confidence",
            "avg_inference_ms", "median_inference_ms", "p95_inference_ms",
            "combined_loop_fps",
        )}
    truth = frame.ground_truth.astype(str).to_numpy()
    predicted = frame[f"{system}_final_pred"].astype(str).to_numpy()
    macro = precision_recall_fscore_support(truth, predicted, labels=list(CLASS_NAMES), average="macro", zero_division=0)
    weighted = precision_recall_fscore_support(truth, predicted, labels=list(CLASS_NAMES), average="weighted", zero_division=0)
    timing = frame[f"{system}_inference_ms"].to_numpy(dtype=float)
    return {
        "total_frames": total,
        "accuracy": float(accuracy_score(truth, predicted)),
        "macro_precision": float(macro[0]), "macro_recall": float(macro[1]),
        "macro_f1": float(macro[2]), "weighted_f1": float(weighted[2]),
        "unknown_rate": float(np.mean(predicted == "Unknown")),
        "no_hand_rate": float(np.mean(predicted == "No hand")),
        "valid_prediction_rate": float(np.mean(np.isin(predicted, CLASS_NAMES))),
        "avg_confidence": float(frame[f"{system}_final_confidence"].mean()),
        "avg_inference_ms": float(np.mean(timing)), "median_inference_ms": float(np.median(timing)),
        "p95_inference_ms": float(np.percentile(timing, 95)),
        "combined_loop_fps": float(frame["combined_loop_fps"].mean()) if "combined_loop_fps" in frame else 0.0,
    }


def per_class_metrics(frame: pd.DataFrame, system: str) -> list[dict[str, object]]:
    truth = frame.ground_truth.astype(str).to_numpy()
    predicted = frame[f"{system}_final_pred"].astype(str).to_numpy()
    precision, recall, f1, support = precision_recall_fscore_support(
        truth, predicted, labels=list(CLASS_NAMES), zero_division=0,
    )
    rows = []
    for index, class_name in enumerate(CLASS_NAMES):
        mask = truth == class_name
        rows.append({
            "system": system, "class": class_name, "support": int(support[index]),
            "correct": int(np.sum(predicted[mask] == class_name)), "recall": float(recall[index]),
            "precision": float(precision[index]), "f1": float(f1[index]),
            "wrong_class_frames": int(np.sum(mask & np.isin(predicted, CLASS_NAMES) & (predicted != class_name))),
            "unknown_count": int(np.sum(mask & (predicted == "Unknown"))),
            "no_hand_count": int(np.sum(mask & (predicted == "No hand"))),
        })
    return rows


def enhanced_confusion(frame: pd.DataFrame, system: str) -> np.ndarray:
    matrix = np.zeros((len(CLASS_NAMES), len(PREDICTION_STATES)), dtype=int)
    true_index = {name: index for index, name in enumerate(CLASS_NAMES)}
    pred_index = {name: index for index, name in enumerate(PREDICTION_STATES)}
    for truth, prediction in frame[["ground_truth", f"{system}_final_pred"]].itertuples(index=False):
        if truth in true_index and prediction in pred_index:
            matrix[true_index[truth], pred_index[prediction]] += 1
    return matrix


def save_confusion(matrix: np.ndarray, title: str, path: Path) -> None:
    fig, axis = plt.subplots(figsize=(10, 6))
    image = axis.imshow(matrix, cmap="Blues", aspect="auto"); fig.colorbar(image, ax=axis)
    axis.set_xticks(range(len(PREDICTION_STATES)), PREDICTION_STATES, rotation=35, ha="right")
    axis.set_yticks(range(len(CLASS_NAMES)), CLASS_NAMES)
    axis.set_xlabel("Final prediction"); axis.set_ylabel("Ground truth"); axis.set_title(title)
    threshold = matrix.max()/2 if matrix.size and matrix.max() else 0
    for row in range(matrix.shape[0]):
        for column in range(matrix.shape[1]):
            axis.text(column, row, str(matrix[row, column]), ha="center", va="center",
                      color="white" if matrix[row, column] > threshold else "black")
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def _detected_metrics(frame: pd.DataFrame, system: str) -> dict[str, float | int]:
    detected = frame[frame.hand_detected.astype(bool)]
    if detected.empty: return {"frames": 0, "accuracy": 0.0, "macro_f1": 0.0}
    truth = detected.ground_truth.astype(str).to_numpy()
    predicted = detected[f"{system}_final_pred"].astype(str).to_numpy()
    macro = precision_recall_fscore_support(truth, predicted, labels=list(CLASS_NAMES), average="macro", zero_division=0)
    return {"frames": len(detected), "accuracy": float(accuracy_score(truth, predicted)), "macro_f1": float(macro[2])}


def _write_report(
    output: Path, config: dict[str, object], completed: bool,
    before: dict[str, object], after: dict[str, object], delta: dict[str, object],
    per_class: pd.DataFrame, paired: dict[str, int], detected_before: dict[str, object], detected_after: dict[str, object],
    source_counts: dict[str, dict[str, int]],
) -> None:
    def result_block(name: str, values: dict[str, object]) -> list[str]:
        return [
            f"{name}:", "", f"Frames: {int(values['total_frames'])}",
            f"Live Accuracy: {values['accuracy']:.6f}", f"Macro Precision: {values['macro_precision']:.6f}",
            f"Macro Recall: {values['macro_recall']:.6f}", f"Macro F1: {values['macro_f1']:.6f}",
            f"Weighted F1: {values['weighted_f1']:.6f}", f"Unknown Rate: {values['unknown_rate']:.6f}",
            f"No-hand Rate: {values['no_hand_rate']:.6f}", f"Valid Prediction Rate: {values['valid_prediction_rate']:.6f}",
            f"Average Confidence: {values['avg_confidence']:.6f}",
            f"Inference time: mean {values['avg_inference_ms']:.3f} ms; median {values['median_inference_ms']:.3f} ms; p95 {values['p95_inference_ms']:.3f} ms",
            f"Combined loop FPS: {values['combined_loop_fps']:.3f} (shared sequential comparison loop)",
            f"Source counts: {source_counts[name.lower()]}", "",
        ]
    recall_changes = {}
    recall_lines = []
    for class_name in CLASS_NAMES:
        b = float(per_class[(per_class.system == "before") & (per_class["class"] == class_name)].recall.iloc[0])
        a = float(per_class[(per_class.system == "after") & (per_class["class"] == class_name)].recall.iloc[0])
        recall_changes[class_name] = a-b
        recall_lines += [f"{class_name}: Before {b:.6f}; After {a:.6f}; Delta {a-b:+.6f}", ""]
    biggest = max(recall_changes, key=recall_changes.get)
    weakest_row = per_class[per_class.system == "after"].sort_values("recall").iloc[0]
    behavior = "improved" if float(delta["accuracy"]) > 0 and float(delta["macro_f1"]) > 0 else "did not consistently improve"
    lines = [
        "="*40, "P11 CONTROLLED LIVE BEFORE/AFTER TEST", "="*40, "",
        "Purpose:", "Evaluate BEFORE and AFTER on exactly the same live webcam frames.", "",
        "Training:", "NO", "", "Test split used:", "NO", "", "Ground truth:", "YES", "",
        f"Session completed: {'YES' if completed else 'NO'}",
        f"Gesture order: {', '.join(config['gesture_order'])}",
        f"Prepare seconds: {config['prepare_seconds']}", f"Test seconds: {config['test_seconds']}", "",
        "-"*40, "BEFORE SYSTEM", "-"*40, "",
        "ROI model: models/p8/best_roi_model.pth", "Fallback: models/p7/best_weighted_model.pth", "Geometry: NO", "",
        "-"*40, "AFTER SYSTEM", "-"*40, "",
        "ROI CNN: models/p8/best_roi_model.pth", "Fusion: models/p10/best_feature_fusion_model.pth",
        "Geometry: 15 features", "Fallback: models/p7/best_weighted_model.pth", "",
        "-"*40, "OVERALL RESULTS", "-"*40, "",
    ]
    lines += result_block("BEFORE", before) + result_block("AFTER", after)
    lines += [
        "-"*40, "DELTA AFTER - BEFORE", "-"*40, "",
        f"Accuracy: {delta['accuracy']:+.6f}", f"Macro Recall: {delta['macro_recall']:+.6f}",
        f"Macro F1: {delta['macro_f1']:+.6f}", f"Unknown Rate: {delta['unknown_rate']:+.6f}",
        f"No-hand Rate: {delta['no_hand_rate']:+.6f}", f"Valid Prediction Rate: {delta['valid_prediction_rate']:+.6f}", "",
        "-"*40, "PER CLASS RECALL", "-"*40, "", *recall_lines,
        "-"*40, "PAIRED FRAME ANALYSIS", "-"*40, "",
        f"Both correct: {paired['both_correct']}", f"Before only correct: {paired['before_only_correct']}",
        f"After only correct: {paired['after_only_correct']}", f"Both wrong: {paired['both_wrong']}",
        f"Net paired improvement: {paired['net_paired_improvement']}", "",
        "-"*40, "HAND-DETECTED SUBSET", "-"*40, "",
        f"Frames: {detected_before['frames']}", f"BEFORE Accuracy: {detected_before['accuracy']:.6f}",
        f"AFTER Accuracy: {detected_after['accuracy']:.6f}", f"BEFORE Macro F1: {detected_before['macro_f1']:.6f}",
        f"AFTER Macro F1: {detected_after['macro_f1']:.6f}",
        f"Accuracy Delta: {float(detected_after['accuracy'])-float(detected_before['accuracy']):+.6f}",
        f"Macro F1 Delta: {float(detected_after['macro_f1'])-float(detected_before['macro_f1']):+.6f}", "",
        "-"*40, "INTERPRETATION", "-"*40, "",
        f"AFTER {behavior} deployment behavior in this same-frame session.",
        f"Largest per-class recall change: {biggest} ({recall_changes[biggest]:+.6f}).",
        f"Weakest AFTER live recall: {weakest_row['class']} ({float(weakest_row.recall):.6f}).",
        f"Unknown-rate change: {delta['unknown_rate']:+.6f}; no-hand-rate change: {delta['no_hand_rate']:+.6f}.",
        f"Mean logical inference-time change: {float(after['avg_inference_ms'])-float(before['avg_inference_ms']):+.3f} ms.",
        "Both systems used one shared MediaPipe result and the exact same captured frame.",
        "No statistical-significance claim is made.", "",
        "-"*40, "LIMITATIONS", "-"*40, "",
        "- Test uses one live session.", "- Consecutive video frames are temporally correlated and are not independent samples.",
        "- Results are user/camera/environment specific.", "- One session is not subject-independent evaluation.",
        "- No test split is used.", "- Webcam domain may differ from the original dataset.",
        "- Combined loop FPS includes sequential comparison overhead and is not directly comparable to P9 demo FPS.", "",
        "="*40, "P11 PASS" if completed else "P11 INCOMPLETE", "="*40,
    ]
    (output / "p11_report.txt").write_text("\n".join(lines)+"\n", encoding="utf-8")


def finalize_outputs(frame: pd.DataFrame, config: dict[str, object], completed: bool, output: Path) -> dict[str, object]:
    output.mkdir(parents=True, exist_ok=True)
    if frame.empty:
        raise RuntimeError("No recorded TEST frames; metrics cannot be computed.")
    before, after = system_metrics(frame, "before"), system_metrics(frame, "after")
    metric_columns = [
        "total_frames", "accuracy", "macro_precision", "macro_recall", "macro_f1", "weighted_f1",
        "unknown_rate", "no_hand_rate", "valid_prediction_rate", "avg_confidence",
        "avg_inference_ms", "median_inference_ms", "p95_inference_ms",
        "combined_loop_fps",
    ]
    delta = {key: float(after[key])-float(before[key]) for key in metric_columns}
    summary = pd.DataFrame([
        {"system": "before", **before}, {"system": "after", **after},
        {"system": "delta_after_minus_before", **delta},
    ])
    summary[["system", *metric_columns]].to_csv(output/"p11_summary.csv", index=False, encoding="utf-8-sig")
    per_class = pd.DataFrame(per_class_metrics(frame, "before") + per_class_metrics(frame, "after"))
    per_class.to_csv(output/"p11_per_class_metrics.csv", index=False, encoding="utf-8-sig")
    both_correct = int((frame.before_correct.astype(bool) & frame.after_correct.astype(bool)).sum())
    before_only = int((frame.before_correct.astype(bool) & ~frame.after_correct.astype(bool)).sum())
    after_only = int((~frame.before_correct.astype(bool) & frame.after_correct.astype(bool)).sum())
    paired = {
        "total_frames": len(frame), "both_correct": both_correct,
        "before_only_correct": before_only, "after_only_correct": after_only,
        "both_wrong": len(frame)-both_correct-before_only-after_only,
        "net_paired_improvement": after_only-before_only,
    }
    pd.DataFrame([paired]).to_csv(output/"p11_paired_comparison.csv", index=False, encoding="utf-8-sig")
    save_confusion(enhanced_confusion(frame, "before"), "P11 BEFORE: 6x8 live confusion", output/"p11_before_confusion_matrix.png")
    save_confusion(enhanced_confusion(frame, "after"), "P11 AFTER: 6x8 live confusion", output/"p11_after_confusion_matrix.png")

    fig, axis = plt.subplots(figsize=(8, 5)); x = np.arange(3); width = 0.36
    keys = ["accuracy", "macro_f1", "valid_prediction_rate"]
    axis.bar(x-width/2, [before[key] for key in keys], width, label="BEFORE")
    axis.bar(x+width/2, [after[key] for key in keys], width, label="AFTER")
    axis.set_xticks(x, ["Accuracy", "Macro F1", "Valid prediction"]); axis.set_ylim(0, 1.05); axis.legend(); axis.grid(axis="y", alpha=0.3)
    fig.tight_layout(); fig.savefig(output/"p11_before_vs_after.png", dpi=150); plt.close(fig)
    before_recall = per_class[per_class.system == "before"].set_index("class").reindex(CLASS_NAMES).recall
    after_recall = per_class[per_class.system == "after"].set_index("class").reindex(CLASS_NAMES).recall
    fig, axis = plt.subplots(figsize=(9, 5)); x = np.arange(6)
    axis.bar(x-width/2, before_recall, width, label="BEFORE"); axis.bar(x+width/2, after_recall, width, label="AFTER")
    axis.set_xticks(x, CLASS_NAMES); axis.set_ylabel("Live recall"); axis.set_ylim(0, 1.05); axis.legend(); axis.grid(axis="y", alpha=0.3)
    fig.tight_layout(); fig.savefig(output/"p11_per_class_recall.png", dpi=150); plt.close(fig)
    detected_before, detected_after = _detected_metrics(frame, "before"), _detected_metrics(frame, "after")
    source_counts = {
        "before": {str(key): int(value) for key, value in frame.before_source.value_counts().items()},
        "after": {str(key): int(value) for key, value in frame.after_source.value_counts().items()},
    }
    _write_report(output, config, completed, before, after, delta, per_class, paired, detected_before, detected_after, source_counts)
    return {
        "before": before, "after": after, "delta": delta, "per_class": per_class,
        "paired": paired, "detected_before": detected_before, "detected_after": detected_after,
    }


def print_final_console(results: dict[str, object], completed: bool) -> None:
    before, after, delta = results["before"], results["after"], results["delta"]
    paired = results["paired"]; detected_before, detected_after = results["detected_before"], results["detected_after"]
    per_class: pd.DataFrame = results["per_class"]
    print("="*40); print("P11 PASS" if completed else "P11 INCOMPLETE"); print("="*40)
    print("\nExperiment:\nControlled Live Same-Frame Before/After\n\nGround truth:\nYES\n\nTraining:\nNO\n\nTest split used:\nNO")
    print("\nClasses:\n"+", ".join(CLASS_NAMES))
    for title, values in (("BEFORE", before), ("AFTER", after)):
        print("\n"+"-"*40+f"\n{title}\n"+"-"*40)
        print(f"\nLive Accuracy:\n{values['accuracy']:.6f}\n\nMacro F1:\n{values['macro_f1']:.6f}\n\nUnknown Rate:\n{values['unknown_rate']:.6f}\n\nNo-hand Rate:\n{values['no_hand_rate']:.6f}\n\nValid Prediction Rate:\n{values['valid_prediction_rate']:.6f}")
    print("\n"+"-"*40+"\nDELTA AFTER - BEFORE\n"+"-"*40)
    print(f"\nAccuracy:\n{delta['accuracy']:+.6f}\n\nMacro F1:\n{delta['macro_f1']:+.6f}\n\nUnknown Rate:\n{delta['unknown_rate']:+.6f}\n\nValid Prediction Rate:\n{delta['valid_prediction_rate']:+.6f}")
    print("\n"+"-"*40+"\nHAND-DETECTED SUBSET\n"+"-"*40)
    print(f"\nFrames:\n{detected_before['frames']}\n\nBefore Accuracy:\n{detected_before['accuracy']:.6f}\n\nAfter Accuracy:\n{detected_after['accuracy']:.6f}\n\nBefore Macro F1:\n{detected_before['macro_f1']:.6f}\n\nAfter Macro F1:\n{detected_after['macro_f1']:.6f}")
    print("\n"+"-"*40+"\nPAIRED\n"+"-"*40)
    print(f"\nBoth correct:\n{paired['both_correct']}\n\nBefore only correct:\n{paired['before_only_correct']}\n\nAfter only correct:\n{paired['after_only_correct']}\n\nBoth wrong:\n{paired['both_wrong']}\n\nNet improvement:\n{paired['net_paired_improvement']}")
    print("\n"+"-"*40+"\nPER CLASS RECALL\n"+"-"*40)
    for name in CLASS_NAMES:
        b = per_class[(per_class.system == "before") & (per_class["class"] == name)].recall.iloc[0]
        a = per_class[(per_class.system == "after") & (per_class["class"] == name)].recall.iloc[0]
        print(f"\n{name}:\nBefore {b:.6f}\nAfter {a:.6f}")
    print("\n"+"-"*40+"\nOUTPUTS\n"+"-"*40)
    for filename in (
        "p11_frame_predictions.csv", "p11_summary.csv", "p11_per_class_metrics.csv",
        "p11_paired_comparison.csv", "p11_before_confusion_matrix.png", "p11_after_confusion_matrix.png",
        "p11_before_vs_after.png", "p11_per_class_recall.png", "p11_report.txt",
    ): print(f"outputs/p11/{filename}")
    print("\n"+"="*40)
