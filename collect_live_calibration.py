"""Interactive, automatic and resumable P15 webcam calibration collector."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import platform
from pathlib import Path
import time

import cv2
import mediapipe as mp
import numpy as np

from src.calibration_utils import (MANIFEST, MANIFEST_COLUMNS, TARGETS, ensure_structure,
                                   load_manifest, padded_bbox, save_manifest, utc_session_id, write_json)
from src.geometric_features_pool import FEATURE_POOL_NAMES, extract_feature_pool
from src.utils import CLASS_NAMES


DIVERSITY = ["Change hand distance slightly", "Move gently around the frame", "Tilt left/right slightly",
             "Move slightly forward/back", "Vary wrist angle", "Use natural demo lighting"]


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description="P15 automatic live calibration collector (Q quits safely; D removes last sample).")
    result.add_argument("--camera", type=int, default=0); result.add_argument("--width", type=int, default=640)
    result.add_argument("--height", type=int, default=480); result.add_argument("--capture-interval-ms", type=int, default=200)
    result.add_argument("--prepare-seconds", type=int, default=3); result.add_argument("--mirror", action="store_true")
    return result


def draw(frame, class_name, accepted, target, hand, roi, interval, note, prepare=None):
    lines = [f"Class: {class_name}", f"Accepted: {accepted} / {target}", f"Hand: {'DETECTED' if hand else 'NOT DETECTED'}",
             f"ROI: {'VALID' if roi else 'INVALID'}", f"Capture interval: {interval} ms", note, "Q: safe quit   D: delete last accepted"]
    if prepare is not None: lines.insert(1, f"Prepare: {prepare}")
    for i, value in enumerate(lines): cv2.putText(frame, value, (12, 30 + 28*i), cv2.FONT_HERSHEY_SIMPLEX, .62, (20, 240, 30), 2)


def main() -> int:
    args = parser().parse_args()
    if args.camera < 0 or args.width <= 0 or args.height <= 0 or args.capture_interval_ms < 50 or args.prepare_seconds < 0:
        raise ValueError("Invalid camera/resolution/interval/prepare argument.")
    ensure_structure(); frame_manifest = load_manifest(); session_id = utc_session_id()
    counts = frame_manifest.class_name.value_counts().to_dict() if len(frame_manifest) else {}
    metadata_path = Path("calibration_data/manifests/session_metadata.json")
    started = datetime.now(timezone.utc).isoformat(); completed = False; last_capture = None
    capture = cv2.VideoCapture(args.camera); capture.set(cv2.CAP_PROP_FRAME_WIDTH, args.width); capture.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
    hands = mp.solutions.hands.Hands(static_image_mode=False, max_num_hands=1, min_detection_confidence=.50, min_tracking_confidence=.50)

    def flush_metadata(user_completed: bool) -> None:
        actual = frame_manifest.class_name.value_counts().reindex(CLASS_NAMES, fill_value=0).astype(int).to_dict() if len(frame_manifest) else {c: 0 for c in CLASS_NAMES}
        write_json(metadata_path, {"session_id": session_id, "start_utc": started, "last_flush_utc": datetime.now(timezone.utc).isoformat(),
            "camera": args.camera, "requested_resolution": [args.width, args.height], "mediapipe": {"static_image_mode": False,
            "max_num_hands": 1, "min_detection_confidence": .50, "min_tracking_confidence": .50}, "roi_padding": .20,
            "capture_interval_ms": args.capture_interval_ms, "class_targets": TARGETS, "actual_counts": actual,
            "device": platform.platform(), "user_confirmed_session_completed": user_completed,
            "privacy": "Only gesture frames and technical metadata are stored locally."})

    try:
        if not capture.isOpened(): raise RuntimeError("Cannot open camera.")
        for class_name in CLASS_NAMES:
            accepted = int(counts.get(class_name, 0)); target = TARGETS[class_name]
            if accepted >= target: print(f"{class_name}: already complete ({accepted}/{target}), skip."); continue
            last_capture = None
            prepare_start = time.monotonic()
            while time.monotonic() - prepare_start < args.prepare_seconds:
                ok, frame = capture.read()
                if not ok: continue
                if args.mirror: frame = cv2.flip(frame, 1)
                remaining = max(1, int(np.ceil(args.prepare_seconds - (time.monotonic()-prepare_start))))
                draw(frame, class_name, accepted, target, False, False, args.capture_interval_ms, f"SHOW GESTURE: {class_name}", remaining)
                cv2.imshow("P15 Live Calibration", frame)
                if cv2.waitKey(1) & 0xFF in (ord("q"), ord("Q")): flush_metadata(False); return 0
            last_saved_at = 0.; sequence = accepted
            while accepted < target:
                ok, frame = capture.read()
                if not ok or frame is None: continue
                if args.mirror: frame = cv2.flip(frame, 1)
                height, width = frame.shape[:2]; rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB); result = hands.process(rgb)
                detected = list(result.multi_hand_landmarks or []); usable = len(detected) == 1; roi_valid = False; bbox = None; features = None
                if usable:
                    landmarks = detected[0]
                    try:
                        bbox = padded_bbox(landmarks, width, height, .20); x1, y1, x2, y2 = bbox
                        roi_valid = x2 > x1 and y2 > y1 and frame[y1:y2, x1:x2].size > 0
                        features = extract_feature_pool(landmarks)
                    except (ValueError, RuntimeError): roi_valid = False
                now = time.monotonic()
                if usable and roi_valid and features is not None and now-last_saved_at >= args.capture_interval_ms/1000:
                    sequence += 1
                    while True:
                        sample_id = f"{class_name}_live_{sequence:06d}"
                        raw_path = Path("calibration_data/raw") / class_name / f"{sample_id}.jpg"
                        roi_path = Path("calibration_data/roi") / class_name / f"{sample_id}_roi.jpg"
                        if not raw_path.exists() and not roi_path.exists() and not (len(frame_manifest) and frame_manifest.sample_id.eq(sample_id).any()): break
                        sequence += 1
                    x1, y1, x2, y2 = bbox; roi_image = frame[y1:y2, x1:x2]
                    if not cv2.imwrite(str(raw_path), frame) or not cv2.imwrite(str(roi_path), roi_image):
                        raise RuntimeError("Failed to save calibration image/ROI.")
                    handedness = list(result.multi_handedness or []); confidence = np.nan
                    if handedness and handedness[0].classification: confidence = float(handedness[0].classification[0].score)
                    row = {"sample_id": sample_id, "session_id": session_id, "timestamp": datetime.now(timezone.utc).isoformat(),
                           "class_name": class_name, "raw_path": raw_path.as_posix(), "roi_path": roi_path.as_posix(),
                           "frame_width": width, "frame_height": height, "bbox_x1": x1, "bbox_y1": y1, "bbox_x2": x2, "bbox_y2": y2,
                           "roi_width": x2-x1, "roi_height": y2-y1, "hand_detected": True,
                           "mediapipe_detection_confidence": confidence}
                    for i, point in enumerate(landmarks.landmark): row[f"landmark_{i}_x"], row[f"landmark_{i}_y"] = float(point.x), float(point.y)
                    row.update(dict(zip(FEATURE_POOL_NAMES, map(float, features))))
                    frame_manifest.loc[len(frame_manifest)] = [row[column] for column in MANIFEST_COLUMNS]
                    save_manifest(frame_manifest); accepted += 1; counts[class_name] = accepted; last_saved_at = now
                    last_capture = (sample_id, raw_path, roi_path); print(f"{class_name}: {accepted} / {target}", flush=True)
                note = DIVERSITY[(accepted // 20) % len(DIVERSITY)]
                draw(frame, class_name, accepted, target, usable, roi_valid, args.capture_interval_ms, note)
                cv2.imshow("P15 Live Calibration", frame); key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), ord("Q")): flush_metadata(False); print("Manifest flushed. Resume with the same command."); return 0
                if key in (ord("d"), ord("D")) and last_capture is not None:
                    sample_id, raw_path, roi_path = last_capture
                    if len(frame_manifest) and frame_manifest.iloc[-1].sample_id == sample_id:
                        raw_path.unlink(missing_ok=True); roi_path.unlink(missing_ok=True)
                        frame_manifest = frame_manifest.iloc[:-1].copy(); save_manifest(frame_manifest)
                        accepted -= 1; counts[class_name] = accepted; last_capture = None; print(f"Deleted last sample: {sample_id}")
            print(f"Next: {CLASS_NAMES[CLASS_NAMES.index(class_name)+1] if class_name != CLASS_NAMES[-1] else 'complete'}")
        completed = all(int(counts.get(name, 0)) >= TARGETS[name] for name in CLASS_NAMES)
        flush_metadata(completed)
        if completed: print("CALIBRATION COLLECTION COMPLETE")
        return 0
    finally:
        capture.release(); hands.close(); cv2.destroyAllWindows()
        if not metadata_path.exists(): flush_metadata(completed)


if __name__ == "__main__": raise SystemExit(main())
