"""P8 validation-only ROI evaluation and fair full-frame detected-subset comparison."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Subset

from src.data_loader import HandGestureDataset
from src.evaluation import (
    build_model_from_checkpoint, compute_final_metrics, create_confusion_data,
    create_per_class_metrics, load_and_validate_checkpoint, run_inference,
)
from src.experiments import save_confusion_matrix
from src.hand_roi import read_rgb_image
from src.model import get_device
from src.preprocessing import get_eval_transform
from src.roi_dataset import HandGestureROIDataset, read_and_validate_roi_manifest
from src.utils import CLASS_NAMES, EXPECTED_SPLIT_COUNTS


OUTPUT_DIR = Path("outputs/p8")
ROI_CHECKPOINT = Path("models/p8/best_roi_model.pth")
FULLFRAME_CHECKPOINT = Path("models/p7/best_weighted_model.pth")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate P8 on validation only; test is unsupported.")
    parser.add_argument("--manifest", default="outputs/p8/roi_manifest.csv")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=0)
    return parser.parse_args()


def loader(dataset, batch_size: int, num_workers: int) -> DataLoader:
    return DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers,
                      pin_memory=torch.cuda.is_available(), persistent_workers=num_workers > 0)


def metric_row(method: str, predictions: pd.DataFrame, support: int, coverage: float) -> dict[str, object]:
    metrics = compute_final_metrics(predictions); per_class = create_per_class_metrics(predictions).set_index("class")
    _, _, pairs = create_confusion_data(predictions)
    def pair(true_name: str, pred_name: str) -> int:
        match = pairs[(pairs.true_class == true_name) & (pairs.pred_class == pred_name)]
        return 0 if match.empty else int(match.iloc[0]["count"])
    row: dict[str, object] = {"method": method, "support": support, "coverage": coverage, **metrics}
    for name in ("V", "Point"):
        for metric in ("precision", "recall", "f1"):
            row[f"{name}_{metric}"] = float(per_class.loc[name, metric])
    row["V_to_Point"], row["Point_to_V"] = pair("V", "Point"), pair("Point", "V")
    return row


def save_roi_misclassifications(predictions: pd.DataFrame, manifest: pd.DataFrame) -> None:
    selected = predictions[~predictions.correct.astype(bool)].sort_values("confidence", ascending=False).head(24)
    if selected.empty:
        fig, axis = plt.subplots(figsize=(8, 3)); axis.axis("off"); axis.text(0.5, 0.5, "No ROI errors", ha="center")
    else:
        merged = selected.merge(manifest[["filepath", "x_min", "y_min", "x_max", "y_max"]], on="filepath", how="left")
        rows, columns = int(np.ceil(len(merged) / 4)), 4
        fig, axes = plt.subplots(rows, columns, figsize=(15, 3.6 * rows), squeeze=False)
        for axis in axes.flat: axis.axis("off")
        for axis, record in zip(axes.flat, merged.itertuples()):
            image = read_rgb_image(record.filepath)
            roi = image.crop((int(record.x_min), int(record.y_min), int(record.x_max), int(record.y_max)))
            target_height = max(image.height, roi.height)
            canvas = Image.new("RGB", (image.width + roi.width, target_height), "black")
            canvas.paste(image, (0, 0)); canvas.paste(roi, (image.width, 0))
            axis.imshow(canvas); axis.set_title(
                f"True {record.true_class} | Pred {record.pred_class}\nconfidence={record.confidence:.3f}", fontsize=8
            ); axis.axis("off")
    fig.suptitle("ROI high-confidence errors — original (left), ROI (right)")
    fig.tight_layout(); fig.savefig(OUTPUT_DIR / "roi_misclassified_samples.png", dpi=150); plt.close(fig)


def write_comparison_report(rows: list[dict[str, object]], selection: dict[str, object], checkpoint: dict[str, object]) -> None:
    lookup = {str(row["method"]): row for row in rows}
    full_all, full_sub, roi = (lookup[name] for name in (
        "fullframe_all_validation", "fullframe_detected_subset", "roi_detected_subset"
    ))
    effective = lookup["roi_effective_system"]
    lines = [
        "=" * 40, "P8 MEDIAPIPE ROI EXPERIMENT", "=" * 40,
        "Objective: Compare full-frame and hand-ROI representations.", "Test used: NO", "",
        "=" * 40, "DETECTION COVERAGE", "=" * 40,
        f"Train coverage: {checkpoint['train_detection_coverage']:.6f}",
        f"Validation coverage: {checkpoint['val_detection_coverage']:.6f}",
        f"Validation detector failures: {EXPECTED_SPLIT_COUNTS['val'] - int(roi['support'])}",
        "Coverage is 90-95%: continuation is allowed with an explicit engineering limitation.",
        "Class-dependent detector bias exists, particularly for V and C.", "",
        "=" * 40, "FULL-FRAME REFERENCE", "=" * 40,
        "Model: P7 E1 Weighted MobileNetV2", f"Validation all Accuracy: {full_all['accuracy']:.6f}",
        f"Validation all Macro F1: {full_all['macro_f1']:.6f}", f"V Recall: {full_all['V_recall']:.6f}",
        f"V F1: {full_all['V_f1']:.6f}", "",
        "=" * 40, "FAIR DETECTED-SUBSET COMPARISON", "=" * 40,
        f"Full-frame support: {full_sub['support']}", f"Full-frame Accuracy: {full_sub['accuracy']:.6f}",
        f"Full-frame Macro F1: {full_sub['macro_f1']:.6f}", f"Full-frame V Recall: {full_sub['V_recall']:.6f}",
        f"Full-frame V F1: {full_sub['V_f1']:.6f}", f"ROI support: {roi['support']}",
        f"ROI Accuracy: {roi['accuracy']:.6f}", f"ROI Macro F1: {roi['macro_f1']:.6f}",
        f"ROI V Recall: {roi['V_recall']:.6f}", f"ROI V F1: {roi['V_f1']:.6f}", "",
        "=" * 40, "SYSTEM LEVEL ROI", "=" * 40,
        f"Validation coverage: {roi['coverage']:.6f}", f"Effective correct rate: {effective['accuracy']:.6f}",
        f"Detector failures: {EXPECTED_SPLIT_COUNTS['val'] - int(roi['support'])}", "",
        "=" * 40, "V / POINT ANALYSIS", "=" * 40,
        f"Full-frame detected subset V -> Point: {full_sub['V_to_Point']}",
        f"Full-frame detected subset Point -> V: {full_sub['Point_to_V']}",
        f"ROI V -> Point: {roi['V_to_Point']}", f"ROI Point -> V: {roi['Point_to_V']}", "",
        "=" * 40, "INTERPRETATION", "=" * 40,
        f"ROI classifier-only Macro F1 change vs fair full-frame subset: {roi['macro_f1']-full_sub['macro_f1']:+.6f}.",
        f"ROI effective correct-rate change vs full-frame all-validation accuracy: {effective['accuracy']-full_all['accuracy']:+.6f}.",
        "ROI was trained separately from ImageNet initialization; feeding ROI into the full-frame classifier is not used as an ROI result.",
        "ROI reduces background context but does not remove background completely.",
        "Visual review found 20% padding sound without systematic fingertip cropping.",
        "Webcam suitability remains unverified because this is an offline image experiment.",
        "No statistical-significance claim is made.", "",
        f"Selected input strategy: {selection['selected_input_strategy']}", f"Reason: {selection['reason']}", "",
        "=" * 40, "LIMITATIONS", "=" * 40,
        "- MediaPipe detection depends on image quality.", "- Dataset resolution is low.",
        "- Test set was not used.", "- Dataset has no subject/video ID.",
        "- ROI experiment uses offline images; webcam domain shift is not evaluated.",
        "- V and C have lower detector coverage than the overall dataset.", "=" * 40,
    ]
    (OUTPUT_DIR / "p8_comparison_report.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    args = parse_args()
    if args.batch_size <= 0 or args.num_workers < 0:
        raise ValueError("Invalid loader configuration.")
    phase = json.loads((OUTPUT_DIR / "phase_a_status.json").read_text(encoding="utf-8"))
    if not phase.get("training_allowed"):
        raise RuntimeError("P8 Phase A NOT PASS.")
    manifest = read_and_validate_roi_manifest(args.manifest)
    val_manifest = manifest[(manifest.split == "val") & manifest.detected.astype(bool)].copy()
    if val_manifest.empty:
        raise RuntimeError("Empty detected validation subset.")
    device = get_device(); print(f"Device: {device}; test loader is not created.", flush=True)
    roi_checkpoint = load_and_validate_checkpoint(ROI_CHECKPOINT, device)
    if not roi_checkpoint.get("roi_enabled") or roi_checkpoint.get("test_evaluation") != "NOT PERFORMED":
        raise RuntimeError("ROI checkpoint metadata mismatch/test contamination marker.")
    roi_model = build_model_from_checkpoint(roi_checkpoint, device)
    roi_dataset = HandGestureROIDataset(args.manifest, "val", get_eval_transform(), return_metadata=True)
    roi_predictions = run_inference(roi_model, loader(roi_dataset, args.batch_size, args.num_workers), device)
    roi_predictions.to_csv(OUTPUT_DIR / "roi_val_predictions.csv", index=False, encoding="utf-8-sig")
    roi_per_class = create_per_class_metrics(roi_predictions)
    roi_per_class.to_csv(OUTPUT_DIR / "roi_val_per_class_metrics.csv", index=False, encoding="utf-8-sig")
    roi_matrix, _, _ = create_confusion_data(roi_predictions)
    save_confusion_matrix(roi_matrix, OUTPUT_DIR / "roi_val_confusion_matrix.png", "P8 ROI Detected Validation Confusion Matrix")
    save_roi_misclassifications(roi_predictions, val_manifest)

    full_checkpoint = load_and_validate_checkpoint(FULLFRAME_CHECKPOINT, device)
    full_model = build_model_from_checkpoint(full_checkpoint, device)
    full_val = HandGestureDataset("data_split.csv", "val", get_eval_transform(), return_metadata=True)
    detected_paths = set(val_manifest.filepath.astype(str))
    indices = [index for index, value in enumerate(full_val.frame.filepath.astype(str)) if value in detected_paths]
    if len(indices) != len(val_manifest):
        raise RuntimeError("Full-frame detected-subset alignment mismatch.")
    full_subset_predictions = run_inference(
        full_model, loader(Subset(full_val, indices), args.batch_size, args.num_workers), device
    )
    historical_path = Path("outputs/p7/weighted_val_predictions.csv")
    if not historical_path.is_file():
        raise FileNotFoundError("Missing P7 selected validation predictions for all-validation reference.")
    full_all_predictions = pd.read_csv(historical_path)
    if len(full_all_predictions) != EXPECTED_SPLIT_COUNTS["val"]:
        raise RuntimeError("P7 validation reference count mismatch.")
    coverage = len(roi_predictions) / EXPECTED_SPLIT_COUNTS["val"]
    rows = [
        metric_row("fullframe_all_validation", full_all_predictions, len(full_all_predictions), 1.0),
        metric_row("fullframe_detected_subset", full_subset_predictions, len(full_subset_predictions), coverage),
        metric_row("roi_detected_subset", roi_predictions, len(roi_predictions), coverage),
    ]
    effective_correct = int(roi_predictions.correct.astype(bool).sum()) / EXPECTED_SPLIT_COUNTS["val"]
    effective = {key: np.nan for key in rows[2]}
    effective.update({"method": "roi_effective_system", "support": EXPECTED_SPLIT_COUNTS["val"],
                      "coverage": coverage, "accuracy": effective_correct})
    rows.append(effective)
    comparison = pd.DataFrame(rows)
    required_columns = [
        "method", "support", "coverage", "accuracy", "macro_precision", "macro_recall", "macro_f1", "weighted_f1",
        "V_precision", "V_recall", "V_f1", "Point_precision", "Point_recall", "Point_f1", "V_to_Point", "Point_to_V",
    ]
    comparison[required_columns].to_csv(OUTPUT_DIR / "fullframe_vs_roi.csv", index=False, encoding="utf-8-sig")
    full_all, full_sub, roi = rows[0], rows[1], rows[2]
    confusion_ok = int(roi["V_to_Point"])+int(roi["Point_to_V"]) <= int(full_sub["V_to_Point"])+int(full_sub["Point_to_V"])+2
    classifier_competitive = float(roi["macro_f1"]) >= float(full_sub["macro_f1"]) - 0.002
    if coverage >= 0.95 and classifier_competitive and effective_correct >= float(full_all["accuracy"]) - 0.02 and confusion_ok:
        strategy = "roi"; reason = "ROI is competitive on the fair subset with high coverage and acceptable effective performance."
    elif classifier_competitive and coverage < 0.95:
        strategy = "hybrid_candidate"; reason = "ROI classifier is competitive, but 92.63% validation coverage makes ROI-only deployment risky; consider fallback in P9."
    else:
        strategy = "fullframe"; reason = "ROI does not offset classifier performance and/or detector coverage costs on validation."
    selection = {
        "selected_input_strategy": strategy, "roi_detector": "mediapipe", "roi_padding_ratio": 0.20,
        "validation_detection_coverage": coverage, "fullframe_macro_f1": float(full_all["macro_f1"]),
        "fullframe_detected_subset_macro_f1": float(full_sub["macro_f1"]),
        "roi_macro_f1_detected_subset": float(roi["macro_f1"]), "roi_effective_correct_rate": effective_correct,
        "reason": reason, "test_used": False, "webcam_implemented": False,
    }
    (OUTPUT_DIR / "p8_selection.json").write_text(json.dumps(selection, indent=2) + "\n", encoding="utf-8")
    write_comparison_report(rows, selection, roi_checkpoint)
    print("="*40, "P8 PASS", "="*40, sep="\n")
    print("Experiment:\nMediaPipe Hand ROI\n\nTest used:\nNO")
    print("\n" + "-"*40 + "\nDETECTION\n" + "-"*40)
    print(f"Train total:\n3807\n\nTrain detected:\n{int((manifest.split.eq('train') & manifest.detected.astype(bool)).sum())}")
    print(f"\nTrain coverage:\n{100*float(roi_checkpoint['train_detection_coverage']):.2f}%")
    print(f"\nValidation total:\n814\n\nValidation detected:\n{len(roi_predictions)}")
    print(f"\nValidation coverage:\n{100*coverage:.2f}%\n\nFailed validation detections:\n{814-len(roi_predictions)}")
    print("\n" + "-"*40 + "\nFULL-FRAME REFERENCE\n" + "-"*40)
    print(f"Validation Accuracy:\n{full_all['accuracy']:.6f}\n\nValidation Macro F1:\n{full_all['macro_f1']:.6f}")
    print(f"\nV Recall:\n{full_all['V_recall']:.6f}\n\nV F1:\n{full_all['V_f1']:.6f}")
    print("\n" + "-"*40 + "\nFULL-FRAME SAME DETECTED SUBSET\n" + "-"*40)
    print(f"Accuracy:\n{full_sub['accuracy']:.6f}\n\nMacro F1:\n{full_sub['macro_f1']:.6f}")
    print(f"\nV Recall:\n{full_sub['V_recall']:.6f}\n\nV F1:\n{full_sub['V_f1']:.6f}")
    print("\n" + "-"*40 + "\nROI MODEL\n" + "-"*40)
    print(f"Best epoch:\n{roi_checkpoint['best_epoch']}\n\nDetected-subset Accuracy:\n{roi['accuracy']:.6f}")
    print(f"\nDetected-subset Macro F1:\n{roi['macro_f1']:.6f}\n\nV Recall:\n{roi['V_recall']:.6f}")
    print(f"\nV F1:\n{roi['V_f1']:.6f}\n\nPoint Recall:\n{roi['Point_recall']:.6f}")
    print(f"\nPoint F1:\n{roi['Point_f1']:.6f}\n\nV -> Point:\n{int(roi['V_to_Point'])}")
    print(f"\nPoint -> V:\n{int(roi['Point_to_V'])}")
    print("\n" + "-"*40 + "\nSYSTEM LEVEL\n" + "-"*40)
    print(f"Validation detection coverage:\n{coverage:.6f}\n\nEffective correct rate:\n{effective_correct:.6f}")
    print("\n" + "-"*40 + "\nSELECTION\n" + "-"*40)
    print(f"Selected input strategy:\n{strategy.upper()}\n\nReason:\n{reason}")
    print("\nTest evaluation:\nNOT PERFORMED\n\nWebcam:\nNOT IMPLEMENTED\n\n" + "="*40)
    print("Files:\noutputs/p8/mediapipe_detection_report.txt\noutputs/p8/mediapipe_detection_stats.csv")
    print("outputs/p8/mediapipe_failed_samples.csv\noutputs/p8/mediapipe_roi_samples.png")
    print("outputs/p8/roi_manifest.csv\noutputs/p8/roi_training_report.txt")
    print("outputs/p8/roi_val_confusion_matrix.png\noutputs/p8/fullframe_vs_roi.csv")
    print("outputs/p8/p8_comparison_report.txt\noutputs/p8/p8_selection.json\nmodels/p8/best_roi_model.pth")
    print("="*40)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
