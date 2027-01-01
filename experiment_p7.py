"""P7 controlled improvement runner/comparison; không đánh giá test set."""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import pandas as pd
import torch

from src.data_loader import create_dataloaders
from src.experiments import (
    EXPERIMENTS,
    analyze_validation,
    build_experiment_model,
    load_checkpoint,
    load_experiment_summary,
    run_experiment,
    validation_predictions,
)
from src.model import count_parameters, create_model, get_device
from src.utils import CLASS_NAMES, CLASS_TO_IDX, DEFAULT_BATCH_SIZE, DEFAULT_IMAGE_SIZE, DEFAULT_SEED, set_random_seed


OUTPUT_DIR = Path("outputs/p7")
MODEL_DIR = Path("models/p7")
BASELINE_CHECKPOINT = Path("models/best_model.pth")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="P7 controlled train/validation experiments.")
    parser.add_argument("--experiment", choices=("weighted", "finetune", "all"), default=None)
    parser.add_argument("--compare", action="store_true")
    parser.add_argument("--csv", type=Path, default=Path("data_split.csv"))
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    return parser.parse_args()


def per_class_lookup(records: list[dict[str, object]]) -> dict[str, dict[str, float]]:
    return {str(row["class"]): row for row in records}


def confusion_count(matrix: list[list[int]], true_name: str, pred_name: str) -> int:
    return int(matrix[CLASS_TO_IDX[true_name]][CLASS_TO_IDX[pred_name]])


def summary_to_row(checkpoint: dict[str, object], checkpoint_path: Path) -> dict[str, object]:
    metrics = checkpoint["validation_metrics"]
    classes = per_class_lookup(checkpoint["per_class_metrics"])
    matrix = checkpoint["confusion_matrix"]
    row: dict[str, object] = {
        "experiment": checkpoint["experiment_name"],
        "model": "MobileNetV2",
        "transfer_mode": checkpoint["transfer_mode"],
        "weighted_loss": bool(checkpoint["weighted_loss"]),
        "trainable_params": int(checkpoint["trainable_params"]),
        "best_epoch": int(checkpoint["best_epoch"]),
        "val_loss": float(checkpoint["best_val_loss"]),
        "val_accuracy": float(metrics["accuracy"]),
        "val_macro_precision": float(metrics["macro_precision"]),
        "val_macro_recall": float(metrics["macro_recall"]),
        "val_macro_f1": float(metrics["macro_f1"]),
        "val_weighted_f1": float(metrics["weighted_f1"]),
        "V_to_Point": confusion_count(matrix, "V", "Point"),
        "Point_to_V": confusion_count(matrix, "Point", "V"),
        "training_time_seconds": float(checkpoint["training_time_seconds"]),
        "checkpoint": checkpoint_path.as_posix(),
    }
    for name in CLASS_NAMES:
        row[f"{name}_precision"] = float(classes[name]["precision"])
        row[f"{name}_recall"] = float(classes[name]["recall"])
        row[f"{name}_f1"] = float(classes[name]["f1"])
    return row


def baseline_summary(csv_path: Path, device: torch.device, batch_size: int, num_workers: int) -> dict[str, object]:
    checkpoint = load_checkpoint(BASELINE_CHECKPOINT, device)
    expected = {
        "model_name": "mobilenet_v2",
        "class_names": list(CLASS_NAMES),
        "class_to_idx": CLASS_TO_IDX,
        "num_classes": len(CLASS_NAMES),
    }
    for key, value in expected.items():
        if checkpoint.get(key) != value:
            raise RuntimeError(f"E0 baseline mismatch '{key}'.")
    history_path = Path("outputs/training_history.csv")
    if not history_path.is_file():
        raise FileNotFoundError(f"Thiếu baseline history: {history_path}")
    history = pd.read_csv(history_path)
    best_epoch = int(checkpoint.get("best_epoch", checkpoint["epoch"]))
    best_rows = history[history["epoch"] == best_epoch]
    if len(best_rows) != 1:
        raise RuntimeError("Không tìm thấy đúng một baseline history row tại best epoch.")
    best_row = best_rows.iloc[0]
    set_random_seed(DEFAULT_SEED)
    _, val_loader, _ = create_dataloaders(
        csv_path, batch_size, DEFAULT_IMAGE_SIZE, num_workers, seed=DEFAULT_SEED
    )
    model = create_model("mobilenet_v2", pretrained=False, freeze_backbone=True, seed=DEFAULT_SEED).to(device)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    predictions = validation_predictions(model, val_loader, device)
    metrics, per_class, matrix, pairs = analyze_validation(predictions)
    if abs(metrics["macro_f1"] - float(best_row["val_macro_f1"])) > 1e-9:
        raise RuntimeError("E0 validation inference không khớp historical best history.")
    baseline = {
        "experiment_name": "E0_baseline",
        "transfer_mode": "Feature Extraction",
        "weighted_loss": False,
        "trainable_params": count_parameters(model)["trainable"],
        "best_epoch": best_epoch,
        "best_val_loss": float(best_row["val_loss"]),
        "validation_metrics": metrics,
        "per_class_metrics": per_class.to_dict("records"),
        "confusion_matrix": matrix.tolist(),
        "confusion_pairs": pairs.to_dict("records"),
        "training_time_seconds": float(history["epoch_time_seconds"].sum()),
        "test_evaluation": "HISTORICAL P6 VALUES ONLY; NOT RUN IN P7",
    }
    return baseline


def choose_experiment(rows: list[dict[str, object]]) -> tuple[dict[str, object], str]:
    maximum = max(float(row["val_macro_f1"]) for row in rows)
    candidates = [row for row in rows if maximum - float(row["val_macro_f1"]) < 0.002]
    if len(candidates) == 1:
        selected = candidates[0]
        return selected, "Highest validation Macro F1."
    # <0.002 được xem gần tương đương theo engineering heuristic, không phải significance test.
    selected = max(
        candidates,
        key=lambda row: (
            float(row["V_f1"]),
            float(row["V_recall"]),
            -(int(row["V_to_Point"]) + int(row["Point_to_V"])),
            -int(row["trainable_params"]),
        ),
    )
    reason = (
        "Validation Macro F1 is within 0.002 of the best (engineering heuristic); selected by V F1, "
        "then V Recall, V<->Point confusion, and model simplicity. No statistical significance claim."
    )
    return selected, reason


def overfit_observation(history_path: Path) -> str:
    history = pd.read_csv(history_path)
    last = history.iloc[-1]
    if float(last["train_macro_f1"] - last["val_macro_f1"]) > 0.05 or (
        float(history["val_macro_f1"].max() - last["val_macro_f1"]) > 0.03
    ):
        return "possible overfitting/late validation degradation (descriptive heuristic)"
    return "no large train-validation divergence by the simple descriptive heuristic"


def write_report(rows: list[dict[str, object]], selected: dict[str, object], reason: str, path: Path) -> None:
    lookup = {str(row["experiment"]): row for row in rows}
    e0, e1, e2 = lookup["E0_baseline"], lookup["E1_weighted_feature"], lookup["E2_partial_finetune"]

    def non_target_degradation(candidate: dict[str, object]) -> str:
        deltas = {
            class_name: float(candidate[f"{class_name}_f1"]) - float(e0[f"{class_name}_f1"])
            for class_name in ("A", "B", "C", "Five")
        }
        formatted = ", ".join(f"{name}={delta:+.6f}" for name, delta in deltas.items())
        worst_class = min(deltas, key=deltas.get)
        worst_delta = deltas[worst_class]
        assessment = (
            "no large degradation observed"
            if worst_delta > -0.02
            else f"descriptive degradation flag for {worst_class}"
        )
        return f"A/B/C/Five F1 change vs E0: {formatted}; {assessment} (0.02 engineering flag)."
    lines = [
        "=" * 40,
        "P7 CONTROLLED IMPROVEMENT REPORT",
        "=" * 40,
        "Objective: Improve validation generalization, especially V / Point discrimination.",
        "Test set used for tuning: NO",
        "",
        "=" * 40,
        "E0 — BASELINE",
        "=" * 40,
        "Transfer: Feature Extraction",
        "Weighted loss: NO",
        f"Val Accuracy: {e0['val_accuracy']:.6f}",
        f"Val Macro F1: {e0['val_macro_f1']:.6f}",
        "Historical Test Accuracy: 0.918819",
        "Historical Test Macro F1: 0.909646",
        "Historical values shown for context only. NOT used for P7 selection.",
    ]
    for title, row, history_name in (
        ("E1 — WEIGHTED LOSS", e1, "weighted_history.csv"),
        ("E2 — PARTIAL FINE-TUNING", e2, "finetune_history.csv"),
    ):
        lines.extend(
            [
                "",
                "=" * 40,
                title,
                "=" * 40,
                f"Best epoch: {row['best_epoch']}",
                f"Val Loss: {row['val_loss']:.6f}",
                f"Val Accuracy: {row['val_accuracy']:.6f}",
                f"Val Macro Precision: {row['val_macro_precision']:.6f}",
                f"Val Macro Recall: {row['val_macro_recall']:.6f}",
                f"Val Macro F1: {row['val_macro_f1']:.6f}",
                f"Val Weighted F1: {row['val_weighted_f1']:.6f}",
                f"V: Precision={row['V_precision']:.6f}, Recall={row['V_recall']:.6f}, F1={row['V_f1']:.6f}",
                f"Point: Precision={row['Point_precision']:.6f}, Recall={row['Point_recall']:.6f}, F1={row['Point_f1']:.6f}",
                f"V -> Point: {row['V_to_Point']}",
                f"Point -> V: {row['Point_to_V']}",
                f"Training time: {row['training_time_seconds']:.2f} seconds",
                *(
                    ["BatchNorm strategy: frozen blocks stay in eval mode; only the unfrozen final logical block may update."]
                    if row["experiment"] == "E2_partial_finetune"
                    else []
                ),
                f"Overfitting check: {overfit_observation(OUTPUT_DIR / history_name)}",
            ]
        )
    best_v_recall = max(rows, key=lambda row: float(row["V_recall"]))
    best_v_f1 = max(rows, key=lambda row: float(row["V_f1"]))
    lowest_confusion = min(rows, key=lambda row: int(row["V_to_Point"]) + int(row["Point_to_V"]))
    lines.extend(
        [
            "",
            "=" * 40,
            "COMPARISON",
            "=" * 40,
            f"Best Validation Macro F1: {max(rows, key=lambda row: float(row['val_macro_f1']))['experiment']}",
            f"Best V Recall: {best_v_recall['experiment']} ({best_v_recall['V_recall']:.6f})",
            f"Best V F1: {best_v_f1['experiment']} ({best_v_f1['V_f1']:.6f})",
            f"Lowest V<->Point confusion: {lowest_confusion['experiment']} "
            f"({int(lowest_confusion['V_to_Point']) + int(lowest_confusion['Point_to_V'])})",
            f"Selected experiment: {selected['experiment']}",
            f"Selected checkpoint: {selected['checkpoint']}",
            f"Reason: {reason}",
            "",
            "=" * 40,
            "INTERPRETATION",
            "=" * 40,
            f"Weighted loss V Recall change vs E0: {float(e1['V_recall']) - float(e0['V_recall']):+.6f}.",
            f"Weighted loss V F1 change vs E0: {float(e1['V_f1']) - float(e0['V_f1']):+.6f}.",
            f"Partial fine-tuning V Recall change vs E0: {float(e2['V_recall']) - float(e0['V_recall']):+.6f}.",
            f"Partial fine-tuning V F1 change vs E0: {float(e2['V_f1']) - float(e0['V_f1']):+.6f}.",
            f"Weighted loss: {non_target_degradation(e1)}",
            f"Partial fine-tuning: {non_target_degradation(e2)}",
            "Per-class results are descriptive validation comparisons; no statistical significance claim.",
            "",
            "=" * 40,
            "LIMITATIONS",
            "=" * 40,
            "- Test set đã được sử dụng một lần ở P6; P7 không chạy hoặc dùng test để chọn model.",
            "- Dataset không có subject/video ID.",
            "- Full-frame model vẫn có thể học background.",
            "- V có support thấp hơn Point.",
            "- P7 chưa sử dụng hand ROI/MediaPipe.",
            "=" * 40,
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def compare(csv_path: Path, device: torch.device, batch_size: int, num_workers: int) -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    e0_checkpoint = baseline_summary(csv_path, device, batch_size, num_workers)
    weighted_path = MODEL_DIR / str(EXPERIMENTS["weighted"]["checkpoint_name"])
    finetune_path = MODEL_DIR / str(EXPERIMENTS["finetune"]["checkpoint_name"])
    e1_checkpoint = load_experiment_summary(weighted_path, device)
    e2_checkpoint = load_experiment_summary(finetune_path, device)
    rows = [
        summary_to_row(e0_checkpoint, BASELINE_CHECKPOINT),
        summary_to_row(e1_checkpoint, weighted_path),
        summary_to_row(e2_checkpoint, finetune_path),
    ]
    metric_columns = [
        "experiment", "model", "transfer_mode", "weighted_loss", "trainable_params",
        "best_epoch", "val_loss", "val_accuracy", "val_macro_precision", "val_macro_recall",
        "val_macro_f1", "val_weighted_f1",
    ]
    for class_name in ("A", "B", "C", "Five", "Point", "V"):
        metric_columns.extend(
            [f"{class_name}_precision", f"{class_name}_recall", f"{class_name}_f1"]
        )
    metric_columns.extend(["V_to_Point", "Point_to_V", "training_time_seconds", "checkpoint"])
    comparison = pd.DataFrame(rows, columns=metric_columns)
    selected, reason = choose_experiment(rows)
    comparison.to_csv(OUTPUT_DIR / "experiment_comparison.csv", index=False, encoding="utf-8-sig")
    selection = {
        "primary_metric": "validation_macro_f1",
        "near_equivalent_threshold": 0.002,
        "threshold_interpretation": "engineering heuristic, not statistical significance",
        "baseline": "E0_baseline",
        "selected_experiment": selected["experiment"],
        "selected_checkpoint": selected["checkpoint"],
        "reason": reason,
        "test_used_for_selection": False,
        "test_evaluation_in_p7": "NOT PERFORMED",
    }
    (OUTPUT_DIR / "p7_selection.json").write_text(
        json.dumps(selection, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    write_report(rows, selected, reason, OUTPUT_DIR / "experiment_report.txt")

    lookup = {str(row["experiment"]): row for row in rows}
    print("=" * 40)
    print("P7 PASS")
    print("=" * 40)
    print("\nObjective:\nControlled model improvement\n\nTest used for tuning:\nNO")
    for name, label in (
        ("E0_baseline", "E0 BASELINE"),
        ("E1_weighted_feature", "E1 WEIGHTED LOSS"),
        ("E2_partial_finetune", "E2 PARTIAL FINE-TUNING"),
    ):
        row = lookup[name]
        print("\n" + "-" * 40 + f"\n{label}\n" + "-" * 40)
        print(f"\nBest epoch:\n{row['best_epoch']}")
        print(f"\nVal Accuracy:\n{row['val_accuracy']:.6f}")
        print(f"\nVal Macro F1:\n{row['val_macro_f1']:.6f}")
        print(f"\nV Recall:\n{row['V_recall']:.6f}\n\nV F1:\n{row['V_f1']:.6f}")
        print(f"\nPoint Recall:\n{row['Point_recall']:.6f}\n\nPoint F1:\n{row['Point_f1']:.6f}")
        print(f"\nV -> Point:\n{row['V_to_Point']}\n\nPoint -> V:\n{row['Point_to_V']}")
    print("\n" + "-" * 40 + "\nSELECTED\n" + "-" * 40)
    print(f"\nExperiment:\n{selected['experiment']}")
    print(f"\nCheckpoint:\n{selected['checkpoint']}")
    print("\nSelection metric:\nValidation Macro F1")
    print(f"\nReason:\n{reason}")
    print("\nTest evaluation:\nNOT PERFORMED\n\nMediaPipe:\nNOT USED")
    print("\n" + "=" * 40 + "\n\nP7 PASS")


def main() -> int:
    args = parse_args()
    try:
        if args.experiment is None and not args.compare:
            raise ValueError("Chọn --experiment weighted|finetune|all hoặc --compare.")
        if args.batch_size <= 0 or args.num_workers < 0:
            raise ValueError("batch-size phải > 0 và num-workers phải >= 0.")
        device = get_device()
        print(f"Device: {device}")
        if device.type == "cpu":
            print("WARNING: P7 experiments may take significant time on CPU.")
        if args.experiment in ("weighted", "all"):
            run_experiment(
                "weighted", args.csv, OUTPUT_DIR, MODEL_DIR, BASELINE_CHECKPOINT,
                device, args.batch_size, args.num_workers, args.seed,
            )
        if args.experiment in ("finetune", "all"):
            run_experiment(
                "finetune", args.csv, OUTPUT_DIR, MODEL_DIR, BASELINE_CHECKPOINT,
                device, args.batch_size, args.num_workers, args.seed,
            )
        if args.compare or args.experiment == "all":
            compare(args.csv, device, args.batch_size, args.num_workers)
        return 0
    except (FileNotFoundError, ValueError, RuntimeError, OSError, KeyError, pd.errors.ParserError) as exc:
        print(f"P7 ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
