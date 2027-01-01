"""Audit P15 live calibration quality without deleting or relabeling samples."""

from __future__ import annotations

from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.calibration_utils import TARGETS, blur_score, dhash, hamming, landmarks_xy, load_manifest
from src.geometric_features_pool import FEATURE_POOL_NAMES, extract_feature_pool
from src.utils import CLASS_NAMES


OUT = Path("outputs/p15")
BLUR_THRESHOLD = 40.0


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True); frame = load_manifest()
    if frame.empty: raise RuntimeError("No calibration samples. Run collect_live_calibration.py first.")
    rows, hashes = [], {}
    for record in frame.itertuples(index=False):
        raw = cv2.imread(str(record.raw_path)); roi = cv2.imread(str(record.roi_path)); errors = []
        if raw is None: errors.append("raw_unreadable")
        if roi is None or roi.size == 0: errors.append("roi_unreadable")
        if str(record.class_name) not in CLASS_NAMES: errors.append("invalid_class")
        try:
            landmarks = landmarks_xy(pd.Series(record._asdict())); recomputed = extract_feature_pool(landmarks)
            stored = np.asarray([getattr(record, name) for name in FEATURE_POOL_NAMES], np.float32)
            if not np.isfinite(stored).all() or not np.allclose(recomputed, stored, rtol=1e-4, atol=1e-5): errors.append("feature_invalid_or_mismatch")
        except Exception: errors.append("landmarks_invalid")
        score = blur_score(roi) if roi is not None and roi.size else np.nan
        hash_value = dhash(roi) if roi is not None and roi.size else None; hashes[str(record.sample_id)] = hash_value
        rows.append({"sample_id": record.sample_id, "class_name": record.class_name, "valid": not errors,
                     "errors": ";".join(errors), "blur_score": score, "blur_flag": bool(np.isfinite(score) and score < BLUR_THRESHOLD),
                     "near_duplicate_previous": False, "near_duplicate_hamming": np.nan})
    audit = pd.DataFrame(rows)
    for class_name in CLASS_NAMES:
        indices = frame.index[frame.class_name.eq(class_name)].tolist()
        for previous, current in zip(indices, indices[1:]):
            a, b = hashes.get(str(frame.loc[previous, "sample_id"])), hashes.get(str(frame.loc[current, "sample_id"]))
            if a is not None and b is not None:
                distance = hamming(a, b); audit.loc[current, "near_duplicate_hamming"] = distance
                audit.loc[current, "near_duplicate_previous"] = distance <= 3
    audit.to_csv(OUT / "calibration_sample_audit.csv", index=False, encoding="utf-8-sig")
    duplicate_paths = int(frame.raw_path.duplicated().sum() + frame.roi_path.duplicated().sum())
    missing_files = int(sum(not Path(p).is_file() for p in frame.raw_path) + sum(not Path(p).is_file() for p in frame.roi_path))
    count_rows = []
    for name in CLASS_NAMES:
        mask = frame.class_name.eq(name); valid = int(audit.loc[mask, "valid"].sum())
        count_rows.append({"class_name": name, "target": TARGETS[name], "actual": int(mask.sum()), "valid": valid, "invalid": int(mask.sum())-valid})
    counts = pd.DataFrame(count_rows); counts.to_csv(OUT / "calibration_class_counts.csv", index=False, encoding="utf-8-sig")

    representatives = {"A": 2, "B": 2, "C": 4, "Five": 4, "Point": 2, "V": 4}; chosen = []
    for name, number in representatives.items():
        subset = frame[frame.class_name.eq(name)]
        if len(subset): chosen.extend(subset.iloc[np.linspace(0, len(subset)-1, min(number, len(subset)), dtype=int)].itertuples(index=False))
    fig, axes = plt.subplots(3, 6, figsize=(15, 8)); axes = axes.ravel()
    for axis in axes: axis.axis("off")
    for axis, record in zip(axes, chosen):
        image = cv2.imread(str(record.roi_path))
        if image is not None: axis.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB)); axis.set_title(str(record.class_name)); axis.axis("off")
    fig.suptitle("P15 representative calibration ROIs (visual label/crop review required)"); fig.tight_layout()
    fig.savefig(OUT / "calibration_roi_samples.png", dpi=150); plt.close(fig)
    complete = bool((counts.valid >= counts.target).all() and duplicate_paths == 0 and missing_files == 0 and audit.valid.all())
    lines = ["P15 CALIBRATION DATA QUALITY REPORT", "", f"Audit status: {'PASS' if complete else 'INCOMPLETE/FAIL'}",
             f"Samples: {len(frame)}", f"Duplicate filepaths: {duplicate_paths}", f"Missing files: {missing_files}",
             f"Invalid samples: {int((~audit.valid).sum())}", f"Blur flags (diagnostic only): {int(audit.blur_flag.sum())}",
             f"Very-near temporal duplicates, dHash <= 3 (diagnostic only): {int(audit.near_duplicate_previous.sum())}",
             "No samples were deleted automatically.", "ROI montage requires human visual review.", "", "PER CLASS"]
    for row in counts.itertuples(): lines.append(f"{row.class_name}: target={row.target}, actual={row.actual}, valid={row.valid}, invalid={row.invalid}")
    lines += ["", "Temporal groups/split: run prepare_live_calibration.py after all targets pass."]
    (OUT / "calibration_audit_report.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines)); return 0 if complete else 2


if __name__ == "__main__": raise SystemExit(main())
