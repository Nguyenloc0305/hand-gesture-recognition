"""P8 Phase A: audit MediaPipe Hands on frozen train+validation images only."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Rectangle

from src.hand_roi import MediaPipeHandDetector, crop_hand_roi, read_rgb_image
from src.utils import CLASS_NAMES, EXPECTED_SPLIT_COUNTS


OUTPUT_DIR = Path("outputs/p8")
MANIFEST_COLUMNS = [
    "filepath", "class_name", "split", "original_group", "detected", "num_hands",
    "x_min", "y_min", "x_max", "y_max", "roi_width", "roi_height", "roi_area_ratio",
    "detection_confidence", "image_width", "image_height", "reason",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Audit MediaPipe ROI on frozen train+validation only.")
    parser.add_argument("--csv", default="data_split.csv")
    parser.add_argument("--padding-ratio", type=float, default=0.20)
    parser.add_argument("--min-detection-confidence", type=float, default=0.5)
    parser.add_argument("--max-num-hands", type=int, default=1)
    parser.add_argument(
        "--reuse-manifest", action="store_true",
        help="Rebuild stats/figures/report from an already completed baseline manifest without rerunning MediaPipe.",
    )
    return parser.parse_args()


def aggregate_stats(manifest: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    dimensions = [
        ("overall", [("train+val", manifest)]),
        ("class", list(manifest.groupby("class_name", sort=False))),
        ("split", list(manifest.groupby("split", sort=False))),
        ("original_group", list(manifest.groupby("original_group", sort=False))),
    ]
    for grouping, groups in dimensions:
        for category, frame in groups:
            detected = int(frame["detected"].sum())
            support = len(frame)
            rows.append({
                "grouping": grouping, "category": category, "support": support,
                "detected": detected, "failed": support - detected,
                "detection_rate": detected / support,
                "roi_area_ratio_mean": float(frame.loc[frame.detected, "roi_area_ratio"].mean()),
                "roi_area_ratio_median": float(frame.loc[frame.detected, "roi_area_ratio"].median()),
            })
    return pd.DataFrame(rows)


def sample_evenly(frame: pd.DataFrame, count: int) -> pd.DataFrame:
    if len(frame) <= count:
        return frame
    positions = np.linspace(0, len(frame) - 1, count, dtype=int)
    return frame.iloc[positions]


def save_roi_samples(manifest: pd.DataFrame, project_root: Path) -> None:
    fig, axes = plt.subplots(len(CLASS_NAMES), 3, figsize=(15, 4.2 * len(CLASS_NAMES)), squeeze=False)
    for row_index, class_name in enumerate(CLASS_NAMES):
        candidates = manifest[(manifest.class_name == class_name) & manifest.detected].sort_values(
            ["original_group", "filepath"]
        )
        selected = sample_evenly(candidates, 3)
        for axis in axes[row_index]:
            axis.axis("off")
        for axis, (_, record) in zip(axes[row_index], selected.iterrows()):
            path = Path(str(record.filepath)); path = path if path.is_absolute() else project_root / path
            image = read_rgb_image(path)
            roi = image.crop((int(record.x_min), int(record.y_min), int(record.x_max), int(record.y_max)))
            original = np.asarray(image).copy()
            # Side-by-side display retains the original scale relationship and makes clipping visible.
            axis.imshow(original)
            axis.add_patch(Rectangle(
                (int(record.x_min), int(record.y_min)), int(record.roi_width), int(record.roi_height),
                fill=False, edgecolor="lime", linewidth=2,
            ))
            inset = axis.inset_axes([0.62, 0.02, 0.36, 0.36])
            inset.imshow(roi); inset.set_title("ROI", fontsize=8); inset.axis("off")
            axis.set_title(f"{class_name} | {Path(str(record.filepath)).name}\n{record.original_group}", fontsize=9)
            axis.axis("off")
    fig.suptitle("MediaPipe hand ROI audit — original + padded bbox + crop", fontsize=15)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "mediapipe_roi_samples.png", dpi=150)
    plt.close(fig)


def save_failure_samples(failed: pd.DataFrame, project_root: Path) -> None:
    selected = sample_evenly(failed.sort_values(["class_name", "filepath"]), 24)
    if selected.empty:
        fig, axis = plt.subplots(figsize=(8, 3)); axis.axis("off")
        axis.text(0.5, 0.5, "No MediaPipe detection failures", ha="center", va="center")
    else:
        columns, rows = 4, int(np.ceil(len(selected) / 4))
        fig, axes = plt.subplots(rows, columns, figsize=(14, 3.4 * rows), squeeze=False)
        for axis in axes.flat: axis.axis("off")
        for axis, (_, record) in zip(axes.flat, selected.iterrows()):
            path = Path(str(record.filepath)); path = path if path.is_absolute() else project_root / path
            try:
                axis.imshow(read_rgb_image(path))
            except Exception:
                axis.text(0.5, 0.5, "image unreadable", ha="center", va="center")
            axis.set_title(f"{record.class_name} | {Path(str(record.filepath)).name}\n{record.reason}", fontsize=8)
            axis.axis("off")
    fig.suptitle("MediaPipe failure samples")
    fig.tight_layout(); fig.savefig(OUTPUT_DIR / "mediapipe_failure_samples.png", dpi=150); plt.close(fig)


def write_report(manifest: pd.DataFrame, stats: pd.DataFrame, seconds: float, args: argparse.Namespace) -> None:
    overall = stats[(stats.grouping == "overall")].iloc[0]
    lines = [
        "=" * 40, "P8 MEDIAPIPE DETECTION REPORT", "=" * 40,
        "Scope: frozen train + validation only", "Test images inspected: NO", "",
        f"Detector: MediaPipe Hands static_image_mode=True, max_num_hands={args.max_num_hands}",
        "Multiple-hand rule: largest landmark bounding-box area (supported when max_num_hands > 1)",
        f"Min detection confidence: {args.min_detection_confidence:.2f}",
        f"ROI padding ratio: {args.padding_ratio:.2f}", "",
        f"Train+Validation total: {int(overall.support)}", f"Detected: {int(overall.detected)}",
        f"Failed: {int(overall.failed)}", f"Coverage: {float(overall.detection_rate):.6f}",
        f"Audit time: {seconds:.2f} seconds" if np.isfinite(seconds) else "Audit time: not retained after manifest reuse",
        "",
    ]
    for grouping, title in (("class", "PER CLASS"), ("split", "PER SPLIT"), ("original_group", "ORIGINAL GROUP")):
        lines.extend(["=" * 40, title, "=" * 40])
        for row in stats[stats.grouping == grouping].itertuples():
            lines.append(
                f"{row.category}: support={row.support}, detected={row.detected}, failed={row.failed}, "
                f"coverage={row.detection_rate:.6f}, ROI area mean={row.roi_area_ratio_mean:.6f}, "
                f"median={row.roi_area_ratio_median:.6f}"
            )
        lines.append("")
    rate = float(overall.detection_rate)
    risk = "NORMAL" if rate >= 0.95 else "LIMITATION (90-95%)" if rate >= 0.90 else "HIGH RISK (<90%)"
    lines.extend([
        "=" * 40, "ENGINEERING GATE", "=" * 40, f"Detection coverage status: {risk}",
        "Thresholds are engineering heuristics, not scientific significance thresholds.",
        "A has no complex/uniform source group in the frozen metadata.", "",
        "Failure observations: visual review required; no cause is inferred automatically.",
        "ROI quality: PENDING MANUAL VISUAL REVIEW.",
        "MediaPipe ROI reduces background context; it does not remove background completely.",
        "=" * 40,
    ])
    (OUTPUT_DIR / "mediapipe_detection_report.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    args = parse_args()
    if args.padding_ratio != 0.20 or args.min_detection_confidence != 0.5:
        print("WARNING: non-baseline detector configuration requested; do not choose it using test data.")
    print("WARNING: CPU MediaPipe audit processes all 4621 train+validation images; test is excluded.", flush=True)
    csv_path = Path(args.csv)
    frame = pd.read_csv(csv_path)
    required = {"filepath", "class_name", "split", "original_group"}
    if not required.issubset(frame.columns):
        raise ValueError(f"data_split.csv thiếu cột: {sorted(required - set(frame.columns))}")
    frame = frame[frame["split"].isin(["train", "val"])].copy().reset_index(drop=True)
    if len(frame) != EXPECTED_SPLIT_COUNTS["train"] + EXPECTED_SPLIT_COUNTS["val"]:
        raise ValueError(f"Frozen train+val count mismatch: {len(frame)}")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    root = csv_path.resolve().parent
    manifest_path = OUTPUT_DIR / "roi_manifest.csv"
    if args.reuse_manifest:
        if not manifest_path.is_file():
            raise FileNotFoundError("--reuse-manifest yêu cầu outputs/p8/roi_manifest.csv đã tồn tại.")
        manifest = pd.read_csv(manifest_path).reindex(columns=MANIFEST_COLUMNS)
        elapsed = float("nan")
        print("Reusing completed ROI manifest; MediaPipe inference is not rerun.", flush=True)
    else:
        rows: list[dict[str, object]] = []
        start = time.perf_counter()
        with MediaPipeHandDetector(args.min_detection_confidence, args.padding_ratio, args.max_num_hands) as detector:
            for index, record in frame.iterrows():
                base = {key: record[key] for key in ("filepath", "class_name", "split", "original_group")}
                try:
                    path = Path(str(record.filepath)); path = path if path.is_absolute() else root / path
                    image = read_rgb_image(path)
                    detection = detector.detect(image)
                    row = {**base, **detection.to_dict(), "image_width": image.width, "image_height": image.height}
                except Exception as exc:
                    row = {**base, "detected": False, "num_hands": 0, "reason": "image_error",
                           "image_width": np.nan, "image_height": np.nan}
                    print(f"Image error: {record.filepath}: {exc}", flush=True)
                rows.append(row)
                if (index + 1) % 250 == 0:
                    print(f"Audited {index + 1}/{len(frame)}", flush=True)
        elapsed = time.perf_counter() - start
        manifest = pd.DataFrame(rows).reindex(columns=MANIFEST_COLUMNS)
        manifest.to_csv(manifest_path, index=False, encoding="utf-8-sig")
    if len(manifest) != 4621 or manifest.filepath.duplicated().any():
        raise RuntimeError("Audit output count/uniqueness invariant failed.")
    failed = manifest[~manifest.detected.astype(bool)][["filepath", "class_name", "split", "original_group", "reason"]]
    failed.to_csv(OUTPUT_DIR / "mediapipe_failed_samples.csv", index=False, encoding="utf-8-sig")
    stats = aggregate_stats(manifest)
    stats.to_csv(OUTPUT_DIR / "mediapipe_detection_stats.csv", index=False, encoding="utf-8-sig")
    save_roi_samples(manifest, root); save_failure_samples(failed, root); write_report(manifest, stats, elapsed, args)
    overall = stats[stats.grouping == "overall"].iloc[0]
    status = {
        "audit_complete": True, "test_images_inspected": False, "total": int(overall.support),
        "detected": int(overall.detected), "failed": int(overall.failed),
        "coverage": float(overall.detection_rate), "bbox_validation": "PENDING",
        "visual_quality": "PENDING", "training_allowed": False,
    }
    (OUTPUT_DIR / "phase_a_status.json").write_text(json.dumps(status, indent=2) + "\n", encoding="utf-8")
    print(f"Audit complete: detected={status['detected']}/{status['total']} ({100*status['coverage']:.2f}%).")
    print("Phase A remains PENDING until manifest validation and visual review.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
