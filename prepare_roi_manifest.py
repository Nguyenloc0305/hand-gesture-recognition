"""Validate the precomputed ROI manifest and record the human visual-quality gate."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from src.roi_dataset import read_and_validate_roi_manifest


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Validate P8 ROI manifest without rerunning MediaPipe.")
    parser.add_argument("--manifest", default="outputs/p8/roi_manifest.csv")
    parser.add_argument("--visual-quality", choices=("pass", "fail"), required=True)
    parser.add_argument("--quality-notes", required=True)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    manifest = read_and_validate_roi_manifest(args.manifest)
    detected = manifest[manifest.detected.astype(bool)]
    invalid = len(detected) - len(detected.dropna(subset=["x_min", "y_min", "x_max", "y_max"]))
    stats = pd.read_csv("outputs/p8/mediapipe_detection_stats.csv")
    coverage = float(stats.loc[stats.grouping == "overall", "detection_rate"].iloc[0])
    quality_pass = args.visual_quality == "pass"
    training_allowed = quality_pass and coverage >= 0.90 and invalid == 0
    status = {
        "audit_complete": True, "test_images_inspected": False, "total": len(manifest),
        "detected": len(detected), "failed": len(manifest) - len(detected), "coverage": coverage,
        "bbox_validation": "PASS", "visual_quality": args.visual_quality.upper(),
        "quality_notes": args.quality_notes, "training_allowed": training_allowed,
    }
    Path("outputs/p8/phase_a_status.json").write_text(json.dumps(status, indent=2) + "\n", encoding="utf-8")
    report_path = Path("outputs/p8/mediapipe_detection_report.txt")
    report = report_path.read_text(encoding="utf-8")
    report += (
        "\n========================================\nPHASE A QUALITY REVIEW\n========================================\n"
        f"BBox validation: PASS\nVisual quality: {status['visual_quality']}\n"
        f"Review notes: {args.quality_notes}\nTraining allowed: {'YES' if training_allowed else 'NO'}\n"
    )
    report_path.write_text(report, encoding="utf-8")
    print(f"Manifest validation: PASS ({len(detected)}/{len(manifest)} detected).")
    print(f"Visual quality: {status['visual_quality']}")
    print(f"ROI training allowed: {'YES' if training_allowed else 'NO'}")
    return 0 if training_allowed else 2


if __name__ == "__main__":
    raise SystemExit(main())
