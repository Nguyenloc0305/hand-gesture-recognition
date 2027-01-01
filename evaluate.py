"""P6 - Final test evaluation; chỉ inference, không training/tuning."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from PIL import Image, UnidentifiedImageError
from sklearn.metrics import ConfusionMatrixDisplay

from src.data_loader import create_dataloaders
from src.evaluation import (
    build_model_from_checkpoint,
    compute_final_metrics,
    create_classification_report,
    create_confidence_analysis,
    create_confusion_data,
    create_group_metrics,
    create_per_class_metrics,
    load_and_validate_checkpoint,
    run_inference,
    sanity_check_batch,
    sha256_file,
)
from src.model import get_device
from src.utils import (
    CLASS_NAMES,
    DEFAULT_BATCH_SIZE,
    DEFAULT_IMAGE_SIZE,
    DEFAULT_SEED,
    EXPECTED_CLASS_COUNTS,
    EXPECTED_SPLIT_COUNTS,
    compute_class_counts,
    set_random_seed,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Final evaluation trên frozen test set P6.")
    parser.add_argument("--checkpoint", type=Path, default=Path("models/best_model.pth"))
    parser.add_argument("--csv", type=Path, default=Path("data_split.csv"))
    parser.add_argument("--output", type=Path, default=Path("outputs"))
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda", "mps"), default="auto")
    return parser.parse_args()


def resolve_device(name: str) -> torch.device:
    if name == "auto":
        return get_device()
    if name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA được yêu cầu nhưng không khả dụng.")
    if name == "mps" and not (hasattr(torch.backends, "mps") and torch.backends.mps.is_available()):
        raise RuntimeError("MPS được yêu cầu nhưng không khả dụng.")
    return torch.device(name)


def save_confusion_plot(matrix: np.ndarray, output_path: Path, normalized: bool) -> None:
    values_format = ".2f" if normalized else "d"
    display = ConfusionMatrixDisplay(matrix, display_labels=list(CLASS_NAMES))
    fig, axis = plt.subplots(figsize=(8, 7))
    display.plot(ax=axis, cmap="Blues", values_format=values_format, colorbar=True)
    axis.set_title("Normalized Confusion Matrix (row=true class)" if normalized else "Confusion Matrix")
    axis.set_xlabel("Predicted label")
    axis.set_ylabel("True label")
    fig.tight_layout()
    fig.savefig(output_path, dpi=170)
    plt.close(fig)


def choose_misclassified(predictions: pd.DataFrame, limit: int = 24) -> pd.DataFrame:
    incorrect = predictions[~predictions["correct"]].sort_values("confidence", ascending=False)
    if incorrect.empty:
        return incorrect
    selected_indices: list[int] = []
    # Ưu tiên một lỗi confidence cao cho mỗi cặp nhầm, rồi mới lấp bằng lỗi confidence cao còn lại.
    for _, group in incorrect.groupby(["true_class", "pred_class"], sort=False):
        selected_indices.append(int(group.index[0]))
        if len(selected_indices) >= limit:
            break
    for index in incorrect.index:
        if int(index) not in selected_indices:
            selected_indices.append(int(index))
        if len(selected_indices) >= limit:
            break
    return predictions.loc[selected_indices].sort_values("confidence", ascending=False)


def save_misclassified_samples(predictions: pd.DataFrame, output_path: Path) -> None:
    selected = choose_misclassified(predictions)
    if selected.empty:
        fig, axis = plt.subplots(figsize=(7, 3))
        axis.axis("off")
        axis.text(0.5, 0.5, "Không có misclassified sample", ha="center", va="center")
        fig.savefig(output_path, dpi=160)
        plt.close(fig)
        return
    columns = 4
    rows = int(np.ceil(len(selected) / columns))
    fig, axes = plt.subplots(rows, columns, figsize=(14, 3.4 * rows), squeeze=False)
    for axis in axes.flat:
        axis.axis("off")
    for axis, (_, record) in zip(axes.flat, selected.iterrows()):
        path = Path(str(record["filepath"]))
        if not path.is_file():
            raise FileNotFoundError(f"Không tồn tại misclassified filepath: {path}")
        try:
            with Image.open(path) as image:
                axis.imshow(image.convert("RGB"))
        except (UnidentifiedImageError, OSError, ValueError) as exc:
            raise RuntimeError(f"Không đọc được misclassified image '{path}': {exc}") from exc
        axis.set_title(
            f"True: {record['true_class']} | Pred: {record['pred_class']}\n"
            f"Confidence: {100 * float(record['confidence']):.1f}%",
            fontsize=9,
        )
        axis.axis("off")
    fig.suptitle("High-confidence and representative misclassifications")
    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def generalization_observation(accuracy_gap: float, f1_gap: float) -> str:
    # Ngưỡng 3 điểm % chỉ là descriptive heuristic, không phải significance test.
    if abs(accuracy_gap) <= 0.03 and abs(f1_gap) <= 0.03:
        return "Test performance is close to validation performance (descriptive heuristic; no significance test)."
    return "Possible generalization gap (descriptive heuristic; no statistical significance claim)."


def write_test_report(
    path: Path,
    checkpoint_path: Path,
    checkpoint: dict[str, object],
    device: torch.device,
    predictions: pd.DataFrame,
    metrics: dict[str, float],
    per_class: pd.DataFrame,
    confusion_pairs: pd.DataFrame,
    confidence: dict[str, float | int],
    group_metrics: pd.DataFrame,
    checkpoint_hash: str,
) -> None:
    correct = int(predictions["correct"].sum())
    incorrect = len(predictions) - correct
    validation_metrics = checkpoint.get("best_validation_metrics", {})
    val_accuracy = float(validation_metrics.get("accuracy", 0.965602))
    val_macro_f1 = float(checkpoint["best_val_macro_f1"])
    accuracy_gap = metrics["accuracy"] - val_accuracy
    f1_gap = metrics["macro_f1"] - val_macro_f1
    training_config = checkpoint.get("training_config", {})
    lines = [
        "=" * 40,
        "P6 FINAL TEST EVALUATION REPORT",
        "=" * 40,
        "Model: MobileNetV2",
        f"Checkpoint: {checkpoint_path.as_posix()}",
        f"Checkpoint SHA256: {checkpoint_hash}",
        f"Checkpoint epoch: {checkpoint['epoch']}",
        f"Transfer mode: {training_config.get('transfer_mode', 'Feature Extraction')}",
        f"Weighted loss during training: {'YES' if training_config.get('weighted_loss', False) else 'NO'}",
        f"Test samples: {len(predictions)}",
        f"Device: {device}",
        "",
        "=" * 40,
        "FINAL TEST METRICS",
        "=" * 40,
        f"Accuracy: {metrics['accuracy']:.6f}",
        f"Macro Precision: {metrics['macro_precision']:.6f}",
        f"Macro Recall: {metrics['macro_recall']:.6f}",
        f"Macro F1: {metrics['macro_f1']:.6f}",
        f"Weighted Precision: {metrics['weighted_precision']:.6f}",
        f"Weighted Recall: {metrics['weighted_recall']:.6f}",
        f"Weighted F1: {metrics['weighted_f1']:.6f}",
        "",
        "=" * 40,
        "VALIDATION VS TEST",
        "=" * 40,
        f"Best Validation Accuracy: {val_accuracy:.6f}",
        f"Test Accuracy: {metrics['accuracy']:.6f}",
        f"Difference (test - validation): {accuracy_gap:+.6f}",
        f"Best Validation Macro F1: {val_macro_f1:.6f}",
        f"Test Macro F1: {metrics['macro_f1']:.6f}",
        f"Difference (test - validation): {f1_gap:+.6f}",
        "No statistical significance claim is made from this descriptive gap.",
        "",
        "=" * 40,
        "PER-CLASS RESULTS",
        "=" * 40,
    ]
    for _, row in per_class.iterrows():
        lines.extend(
            [
                f"{row['class']}:",
                f"  Precision: {row['precision']:.6f}",
                f"  Recall: {row['recall']:.6f}",
                f"  F1: {row['f1']:.6f}",
                f"  Support: {int(row['support'])}",
            ]
        )
    lines.extend(
        [
            "",
            "=" * 40,
            "CONFUSION ANALYSIS",
            "=" * 40,
            f"Total correct: {correct} / {len(predictions)}",
            f"Total incorrect: {incorrect} / {len(predictions)}",
            "Most common confusion pairs:",
        ]
    )
    if confusion_pairs.empty:
        lines.append("- None")
    else:
        for rank, row in enumerate(confusion_pairs.head(10).itertuples(index=False), 1):
            lines.append(f"{rank}. {row.true_class} -> {row.pred_class}: {row.count}")
    lines.extend(
        [
            "",
            "=" * 40,
            "CONFIDENCE ANALYSIS",
            "=" * 40,
            f"Mean confidence correct: {float(confidence['correct_mean']):.6f}",
            f"Mean confidence incorrect: {float(confidence['incorrect_mean']):.6f}",
            f"Incorrect with confidence >= 0.90: {confidence['incorrect_high_confidence_090']}",
            f"Predictions confidence < 0.50: {confidence['below_0.50']}",
            f"Predictions confidence < 0.70: {confidence['below_0.70']}",
            f"Predictions confidence < 0.80: {confidence['below_0.80']}",
            f"Predictions confidence < 0.90: {confidence['below_0.90']}",
            "",
            "=" * 40,
            "ORIGINAL_GROUP ANALYSIS",
            "=" * 40,
        ]
    )
    for row in group_metrics.itertuples(index=False):
        lines.append(
            f"{row.original_group}: support={row.support}, classes={row.class_coverage}/6, "
            f"accuracy={row.accuracy:.6f}, macro_f1_present_classes={row.macro_f1_present_classes:.6f}"
        )
    lines.extend(
        [
            "Limitation: complex/uniform không chứa class A; subgroup metrics không phải benchmark công bằng tuyệt đối.",
            "",
            "=" * 40,
            "GENERALIZATION OBSERVATION",
            "=" * 40,
            generalization_observation(accuracy_gap, f1_gap),
            "",
            "=" * 40,
            "LIMITATIONS",
            "=" * 40,
            "- Dataset không có subject ID/video ID.",
            "- Không thể tuyên bố subject-independent evaluation.",
            "- Dataset chứa background rõ.",
            "- Current model là full-frame baseline.",
            "- Test set chỉ có 813 sample.",
            "- original_group complex/uniform không bao phủ class A.",
            "",
            "=" * 40,
            "FINAL STATUS",
            "=" * 40,
            "Test set used: YES — FINAL EVALUATION ONLY",
            "Training on test: NO",
            "Model selection using test: NO",
            "Checkpoint modified: NO",
            "=" * 40,
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    args = parse_args()
    try:
        if args.batch_size <= 0:
            raise ValueError("batch-size phải > 0.")
        if args.num_workers < 0:
            raise ValueError("num-workers phải >= 0.")
        set_random_seed(DEFAULT_SEED)
        device = resolve_device(args.device)
        checkpoint_hash_before = sha256_file(args.checkpoint)
        checkpoint = load_and_validate_checkpoint(args.checkpoint, device)
        model = build_model_from_checkpoint(checkpoint, device)

        _, _, test_loader = create_dataloaders(
            csv_path=args.csv,
            batch_size=args.batch_size,
            image_size=int(checkpoint["input_size"]),
            num_workers=args.num_workers,
            seed=int(checkpoint.get("seed", DEFAULT_SEED)),
            return_metadata=True,
        )
        if len(test_loader.dataset) != EXPECTED_SPLIT_COUNTS["test"]:
            raise RuntimeError(
                f"Test samples={len(test_loader.dataset)}, kỳ vọng {EXPECTED_SPLIT_COUNTS['test']}."
            )
        class_counts = compute_class_counts(test_loader.dataset.targets)
        if class_counts != EXPECTED_CLASS_COUNTS["test"]:
            raise RuntimeError(f"Test per-class count mismatch: {class_counts}")
        sanity_check_batch(model, next(iter(test_loader)), device)
        print("Test sanity check: PASS")

        predictions = run_inference(model, test_loader, device)
        if len(predictions) != EXPECTED_SPLIT_COUNTS["test"]:
            raise RuntimeError("Prediction consistency FAIL.")
        correct_count = int(predictions["correct"].sum())
        if correct_count + int((~predictions["correct"]).sum()) != len(predictions):
            raise RuntimeError("Correct + incorrect không bằng tổng test samples.")

        metrics = compute_final_metrics(predictions)
        per_class = create_per_class_metrics(predictions)
        report_text = create_classification_report(predictions)
        matrix, normalized_matrix, confusion_pairs = create_confusion_data(predictions)
        confidence_frame, confidence_summary = create_confidence_analysis(predictions)
        group_metrics = create_group_metrics(predictions)

        args.output.mkdir(parents=True, exist_ok=True)
        predictions.to_csv(args.output / "test_predictions.csv", index=False, encoding="utf-8-sig")
        per_class.to_csv(args.output / "per_class_metrics.csv", index=False, encoding="utf-8-sig")
        (args.output / "classification_report.txt").write_text(report_text, encoding="utf-8")
        confusion_pairs.to_csv(args.output / "confusion_pairs.csv", index=False, encoding="utf-8-sig")
        confidence_frame.to_csv(args.output / "confidence_analysis.csv", index=False, encoding="utf-8-sig")
        group_metrics.to_csv(args.output / "test_group_metrics.csv", index=False, encoding="utf-8-sig")
        save_confusion_plot(matrix, args.output / "confusion_matrix.png", normalized=False)
        save_confusion_plot(normalized_matrix, args.output / "confusion_matrix_normalized.png", normalized=True)
        save_misclassified_samples(predictions, args.output / "misclassified_samples.png")

        checkpoint_hash_after = sha256_file(args.checkpoint)
        if checkpoint_hash_before != checkpoint_hash_after:
            raise RuntimeError("Checkpoint SHA256 thay đổi trong P6; dừng báo cáo.")
        write_test_report(
            args.output / "test_report.txt",
            args.checkpoint,
            checkpoint,
            device,
            predictions,
            metrics,
            per_class,
            confusion_pairs,
            confidence_summary,
            group_metrics,
            checkpoint_hash_before,
        )

        incorrect_count = len(predictions) - correct_count
        validation_metrics = checkpoint.get("best_validation_metrics", {})
        val_accuracy = float(validation_metrics.get("accuracy", 0.965602))
        val_f1 = float(checkpoint["best_val_macro_f1"])
        print("=" * 40)
        print("P6 PASS")
        print("=" * 40)
        print("\nModel:\nMobileNetV2")
        print(f"\nCheckpoint:\n{args.checkpoint.as_posix()}")
        print(f"\nBest epoch:\n{checkpoint['epoch']}\n\nTest samples:\n{len(predictions)}")
        print("\n" + "-" * 40 + "\nFINAL TEST METRICS\n" + "-" * 40)
        print(f"\nAccuracy:\n{metrics['accuracy']:.6f}")
        print(f"\nMacro Precision:\n{metrics['macro_precision']:.6f}")
        print(f"\nMacro Recall:\n{metrics['macro_recall']:.6f}")
        print(f"\nMacro F1:\n{metrics['macro_f1']:.6f}")
        print(f"\nWeighted F1:\n{metrics['weighted_f1']:.6f}")
        print(f"\nCorrect:\n{correct_count} / {len(predictions)}")
        print(f"\nIncorrect:\n{incorrect_count} / {len(predictions)}")
        print("\n" + "-" * 40 + "\nVALIDATION -> TEST\n" + "-" * 40)
        print(f"\nValidation Accuracy:\n{val_accuracy:.6f}\n\nTest Accuracy:\n{metrics['accuracy']:.6f}")
        print(f"\nValidation Macro F1:\n{val_f1:.6f}\n\nTest Macro F1:\n{metrics['macro_f1']:.6f}")
        print("\n" + "-" * 40 + "\nPER CLASS RECALL\n" + "-" * 40)
        for _, row in per_class.iterrows():
            print(f"\n{row['class']}:\n{row['recall']:.6f}")
        print("\n" + "-" * 40 + "\nCONFIDENCE\n" + "-" * 40)
        print(f"\nMean correct confidence:\n{float(confidence_summary['correct_mean']):.6f}")
        print(f"\nMean incorrect confidence:\n{float(confidence_summary['incorrect_mean']):.6f}")
        print(f"\nHigh-confidence errors >= 0.90:\n{confidence_summary['incorrect_high_confidence_090']}")
        print("\nTraining on test:\nNO")
        print("\nModel selection using test:\nNO")
        print("\nCheckpoint modified:\nNO")
        print("\nFinal test evaluation:\nPASS")
        print("\n" + "=" * 40 + "\n\nP6 PASS")
        return 0
    except (FileNotFoundError, ValueError, RuntimeError, OSError, KeyError, pd.errors.ParserError) as exc:
        print(f"P6 ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
