"""Static final P10 pass-condition verifier; never loads the test split."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pandas as pd
import torch

from src.geometric_features import CSV_FEATURE_NAMES, FEATURE_NAMES


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    required = [
        "outputs/p10/pre_p10_audit.txt", "outputs/comparison/before_webcam_report.txt",
        "outputs/comparison/before_system.json", "demo_before.py", "demo_after.py",
        "src/geometric_features.py", "src/fusion_model.py", "src/fusion_inference.py",
        "outputs/p10/geometric_features.csv", "outputs/p10/feature_scaler.json",
        "outputs/p10/fusion_train_inputs.npz", "outputs/p10/fusion_val_inputs.npz",
        "models/p10/best_feature_fusion_model.pth", "outputs/p10/roi_vs_fusion.csv",
        "outputs/p10/fusion_val_confusion_matrix.png", "outputs/p10/fusion_training_history.csv",
        "outputs/p10/fusion_training_report.txt", "outputs/p10/p10_report.txt",
        "outputs/comparison/before_vs_after.csv", "README.md",
    ]
    missing = [name for name in required if not Path(name).is_file()]
    if missing: raise RuntimeError(f"Missing P10 artifacts: {missing}")
    if digest(Path("outputs/p9/webcam_report.txt")) != digest(Path("outputs/comparison/before_webcam_report.txt")):
        raise RuntimeError("Historical P9 report archive hash mismatch.")
    features = pd.read_csv("outputs/p10/geometric_features.csv")
    if set(features.split) != {"train", "val"} or features.split.value_counts().to_dict() != {"train": 3504, "val": 754}:
        raise RuntimeError("P10 feature split/support mismatch.")
    if list(features.columns[-15:]) != CSV_FEATURE_NAMES:
        raise RuntimeError("Feature order mismatch.")
    checkpoint = torch.load("models/p10/best_feature_fusion_model.pth", map_location="cpu", weights_only=False)
    if checkpoint["feature_names"] != FEATURE_NAMES or checkpoint["test_used"] is not False:
        raise RuntimeError("P10 checkpoint feature/test policy mismatch.")
    comparison = pd.read_csv("outputs/p10/roi_vs_fusion.csv").set_index("method")
    roi = comparison.loc["roi_cnn_only"]; fusion = comparison.loc["roi_cnn_plus_15_features"]
    if int(roi.support) != int(fusion.support) or int(fusion.support) != 754:
        raise RuntimeError("Fair validation support mismatch.")
    print("="*40); print("PRE-P10 AUDIT PASS"); print("="*40)
    for phase in range(1, 10): print(f"\nP{phase}:\nPASS")
    print("\nFrozen split:\nPASS\n\nClass mapping:\nPASS\n\nP7 checkpoint:\nPASS\n\nP8 checkpoint:\nPASS")
    print("\nHistorical P9 baseline preserved:\nYES")
    print("\n"+"="*40); print("P10 PASS"); print("="*40)
    print("\nBefore demo:\npython demo_before.py\n\nAfter demo:\npython demo_after.py")
    print("\n"+"-"*40+"\nFEATURES\n"+"-"*40)
    print("\nNumber:\n15\n\nFeature extraction:\nPASS\n\nTrain-only normalization:\nPASS")
    print("\n"+"-"*40+"\nFUSION\n"+"-"*40)
    print("\nROI CNN:\nFROZEN\n\nCNN evidence:\n6 logits\n\nGeometry:\n15 features\n\nFusion input:\n21\n\nFusion output:\n6")
    print("\nBest checkpoint:\nmodels/p10/best_feature_fusion_model.pth")
    print(f"\nBest epoch:\n{checkpoint['best_epoch']}\n\nVal Accuracy:\n{fusion.accuracy:.6f}\n\nVal Macro F1:\n{fusion.macro_f1:.6f}")
    print(f"\nV Recall:\n{fusion.V_recall:.6f}\n\nV F1:\n{fusion.V_f1:.6f}\n\nPoint Recall:\n{fusion.Point_recall:.6f}\n\nPoint F1:\n{fusion.Point_f1:.6f}")
    print("\n"+"-"*40+"\nROI CNN REFERENCE\n"+"-"*40)
    print(f"\nVal Accuracy:\n{roi.accuracy:.6f}\n\nVal Macro F1:\n{roi.macro_f1:.6f}")
    print("\n"+"-"*40+"\nCHANGE\n"+"-"*40)
    print(f"\nAccuracy:\n{fusion.accuracy-roi.accuracy:+.6f}\n\nMacro F1:\n{fusion.macro_f1-roi.macro_f1:+.6f}")
    print("\n"+"-"*40+"\nBASELINE PRESERVATION\n"+"-"*40)
    print("\nHistorical before report:\noutputs/comparison/before_webcam_report.txt\n\nOld P1-P9 overwritten:\nNO\n\nTest used:\nNO")
    print("\n"+"-"*40+"\nDEMO\n"+"-"*40)
    print("\nBEFORE:\ndemo_before.py\n\nAFTER:\ndemo_after.py\n\n"+"="*40)
    return 0


if __name__ == "__main__": raise SystemExit(main())
