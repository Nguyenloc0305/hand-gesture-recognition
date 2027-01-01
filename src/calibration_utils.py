"""Shared, leakage-safe utilities for the P15 live calibration pipeline."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
import json

import cv2
import numpy as np
import pandas as pd

from .geometric_features_pool import FEATURE_POOL_NAMES
from .utils import CLASS_NAMES


TARGETS = {"A": 150, "B": 150, "C": 250, "Five": 300, "Point": 200, "V": 300}
LANDMARK_COLUMNS = [f"landmark_{i}_{axis}" for i in range(21) for axis in ("x", "y")]
BASE_COLUMNS = ["sample_id", "session_id", "timestamp", "class_name", "raw_path", "roi_path",
                "frame_width", "frame_height", "bbox_x1", "bbox_y1", "bbox_x2", "bbox_y2",
                "roi_width", "roi_height", "hand_detected", "mediapipe_detection_confidence"]
MANIFEST_COLUMNS = BASE_COLUMNS + LANDMARK_COLUMNS + FEATURE_POOL_NAMES
MANIFEST = Path("calibration_data/manifests/live_calibration_manifest.csv")
SPLIT = Path("calibration_data/manifests/live_calibration_split.csv")


def ensure_structure() -> None:
    for root in (Path("calibration_data/raw"), Path("calibration_data/roi")):
        for name in CLASS_NAMES: (root / name).mkdir(parents=True, exist_ok=True)
    Path("calibration_data/manifests").mkdir(parents=True, exist_ok=True)
    Path("outputs/p15").mkdir(parents=True, exist_ok=True); Path("models/p15").mkdir(parents=True, exist_ok=True)


def load_manifest() -> pd.DataFrame:
    if not MANIFEST.is_file(): return pd.DataFrame(columns=MANIFEST_COLUMNS)
    frame = pd.read_csv(MANIFEST)
    missing = set(MANIFEST_COLUMNS) - set(frame.columns)
    if missing: raise RuntimeError(f"Calibration manifest missing columns: {sorted(missing)}")
    return frame


def save_manifest(frame: pd.DataFrame) -> None:
    MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    frame[MANIFEST_COLUMNS].to_csv(MANIFEST, index=False, encoding="utf-8-sig")


def padded_bbox(landmarks: object, width: int, height: int, padding: float = .20):
    points = landmarks.landmark
    xs = np.asarray([float(p.x) * width for p in points]); ys = np.asarray([float(p.y) * height for p in points])
    rw, rh = xs.max()-xs.min(), ys.max()-ys.min()
    x1 = max(0, min(width, int(np.floor(xs.min()-padding*rw)))); x2 = max(0, min(width, int(np.ceil(xs.max()+padding*rw))))
    y1 = max(0, min(height, int(np.floor(ys.min()-padding*rh)))); y2 = max(0, min(height, int(np.ceil(ys.max()+padding*rh))))
    return x1, y1, x2, y2


def landmarks_xy(row: pd.Series) -> np.ndarray:
    values = [[row[f"landmark_{i}_x"], row[f"landmark_{i}_y"]] for i in range(21)]
    array = np.asarray(values, dtype=np.float32)
    if array.shape != (21, 2) or not np.isfinite(array).all(): raise ValueError("Invalid stored landmarks.")
    return array


def temporal_split(frame: pd.DataFrame, chunk_size: int = 15, seed: int = 42) -> pd.DataFrame:
    """Assign whole chronological chunks, approximately 80/20 within every class."""
    if chunk_size < 10 or chunk_size > 20: raise ValueError("chunk_size must be 10..20.")
    rows = []
    for class_index, class_name in enumerate(CLASS_NAMES):
        subset = frame[frame.class_name.eq(class_name)].sort_values(["session_id", "timestamp", "sample_id"]).reset_index(drop=True)
        if subset.empty: continue
        subset["chunk_number"] = np.arange(len(subset)) // chunk_size
        groups = []
        for (session, chunk), block in subset.groupby(["session_id", "chunk_number"], sort=False):
            group_id = f"{class_name}_{session}_block{int(chunk):03d}"; groups.append(group_id)
            subset.loc[block.index, "group_id"] = group_id
        rng = np.random.default_rng(seed + class_index); shuffled = list(groups); rng.shuffle(shuffled)
        val_groups, val_count = set(), 0; target_val = max(1, round(.20 * len(subset)))
        for group in shuffled:
            if val_count >= target_val: break
            val_groups.add(group); val_count += int((subset.group_id == group).sum())
        subset["cal_split"] = np.where(subset.group_id.isin(val_groups), "val", "train")
        rows.append(subset[["sample_id", "class_name", "cal_split", "group_id"]])
    result = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame(columns=["sample_id", "class_name", "cal_split", "group_id"])
    if result.sample_id.duplicated().any(): raise RuntimeError("Duplicate sample IDs during split.")
    return result


def utc_session_id() -> str:
    return datetime.now(timezone.utc).strftime("session_%Y%m%dT%H%M%SZ")


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True); path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def blur_score(image: np.ndarray) -> float:
    return float(cv2.Laplacian(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var())


def dhash(image: np.ndarray, size: int = 8) -> int:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY); small = cv2.resize(gray, (size + 1, size), interpolation=cv2.INTER_AREA)
    bits = small[:, 1:] > small[:, :-1]; value = 0
    for bit in bits.ravel(): value = (value << 1) | int(bit)
    return value


def hamming(first: int, second: int) -> int:
    return (first ^ second).bit_count()
