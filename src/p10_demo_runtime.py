"""Shared display-only runtime/reporting for P10 BEFORE and AFTER demos."""

from __future__ import annotations

from collections import Counter
import csv
import re
import time
from pathlib import Path

import cv2

from .gesture_controller import GestureController
from .inference import FALLBACK_SOURCE


COMPARISON_DIR = Path("outputs/comparison")
GESTURES = ("A", "B", "C", "Five", "Point", "V", "Unknown", "No hand")


def parse_runtime_report(path: Path, system: str) -> dict[str, object]:
    available = path.is_file()
    text = path.read_text(encoding="utf-8-sig") if available else ""
    def number(pattern: str, default: object = "") -> object:
        match = re.search(pattern, text, re.IGNORECASE | re.MULTILINE)
        if not match: return default
        value = match.group(1)
        return float(value) if "." in value else int(value)
    frames = number(r"Frames processed:\s*(\d+)", 0)
    unknown = number(r"Unknown(?: frames)?:\s*(\d+)", 0)
    row: dict[str, object] = {
        "system": system, "report_available": available, "frames_processed": frames, "unknown_frames": unknown,
        "unknown_rate": (float(unknown) / int(frames)) if int(frames) > 0 else "",
        "no_hand_frames": number(r"No-hand frames:\s*(\d+)", 0),
        "primary_branch_frames": number(r"(?:ROI|Fusion) frames:\s*(\d+)", 0),
        "fallback_frames": number(r"Fallback frames:\s*(\d+)", 0),
        "average_fps": number(r"Average FPS:\s*([0-9.]+)"),
        "average_inference_ms": number(r"Average inference time:\s*([0-9.]+)"),
    }
    for gesture in GESTURES[:6]: row[f"{gesture}_count"] = number(rf"^{re.escape(gesture)}:\s*(\d+)\s*$", 0)
    if not available:
        for key in tuple(row):
            if key not in {"system", "report_available"}: row[key] = ""
    return row


def update_comparison_csv() -> None:
    before = parse_runtime_report(COMPARISON_DIR / "before_webcam_report.txt", "before_historical_p9")
    after = parse_runtime_report(COMPARISON_DIR / "after_webcam_report.txt", "after_p10_latest")
    fields = [
        "system", "report_available", "frames_processed", "unknown_frames", "unknown_rate", "no_hand_frames",
        "primary_branch_frames", "fallback_frames", "average_fps", "average_inference_ms",
        "A_count", "B_count", "C_count", "Five_count", "Point_count", "V_count",
    ]
    COMPARISON_DIR.mkdir(parents=True, exist_ok=True)
    with (COMPARISON_DIR / "before_vs_after.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields); writer.writeheader(); writer.writerows([before, after])


def draw_overlay(frame, result, fps: float, mode: str) -> None:
    if result.bbox is not None:
        x1, y1, x2, y2 = result.bbox; cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
    lines = [
        f"MODE: {mode}", f"Gesture: {result.gesture}", f"Confidence: {100*result.confidence:.1f}%",
        f"Source: {result.source}", f"FPS: {fps:.1f}",
    ]
    if mode.startswith("AFTER"): lines.append("Geometric features: 15")
    for index, text in enumerate(lines):
        cv2.putText(frame, text, (12, 28 + 27*index), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (30, 240, 30), 2)


def run_live(args, recognizer, mode: str, primary_source: str, report_path: Path, title: str) -> dict[str, object]:
    controller = GestureController(
        stable_frames=args.stable_frames, cooldown=args.cooldown, enable_actions=False,
        action_log=COMPARISON_DIR / ("after_action_log.csv" if primary_source == "FUSION" else "before_live_action_log.csv"),
    )
    capture = cv2.VideoCapture(args.camera)
    if args.width > 0: capture.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    if args.height > 0: capture.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
    stats = {"frames": 0, "primary": 0, "fallback": 0, "no_hand": 0, "unknown": 0,
             "counts": Counter(), "inference": 0.0, "fps_sum": 0.0}
    previous_time = time.perf_counter(); previous_source = None; fps_ema = 0.0
    try:
        if not capture.isOpened(): raise RuntimeError("Không mở được camera.")
        if not any(capture.read()[0] for _ in range(5)): raise RuntimeError("Camera không đọc được warm-up frame.")
        while True:
            ok, frame = capture.read()
            if not ok or frame is None: break
            if args.mirror: frame = cv2.flip(frame, 1)
            start = time.perf_counter(); result = recognizer.recognize(frame); elapsed = time.perf_counter()-start
            now = time.perf_counter(); current_fps = 1.0/max(now-previous_time, 1e-9); previous_time = now
            fps_ema = current_fps if fps_ema == 0 else 0.9*fps_ema + 0.1*current_fps
            if previous_source is not None and result.source != previous_source: controller.reset_stability()
            previous_source = result.source
            controller.update(result.gesture, result.confidence, result.source, result.action_hand_evidence)
            stats["frames"] += 1; stats["inference"] += elapsed; stats["fps_sum"] += fps_ema
            stats["primary" if result.source == primary_source else "fallback"] += 1
            stats["no_hand"] += int(result.gesture == "No hand"); stats["unknown"] += int(result.gesture == "Unknown")
            stats["counts"][result.gesture] += 1
            draw_overlay(frame, result, fps_ema, mode)
            if not args.headless:
                cv2.imshow(title, frame); key = cv2.waitKey(1) & 0xFF
                if key == ord("q"): break
                if key == ord("r"): recognizer.reset(); controller.reset()
            if args.max_frames > 0 and stats["frames"] >= args.max_frames: break
    finally:
        capture.release(); cv2.destroyAllWindows(); recognizer.close()
    if stats["frames"] == 0: raise RuntimeError("Không có inference frame nào được xử lý.")
    average_fps = stats["fps_sum"] / stats["frames"]
    average_ms = 1000*stats["inference"] / stats["frames"]
    lines = [
        "="*40, f"{mode} RUNTIME STATISTICS", "="*40,
        f"Frames processed: {stats['frames']}", f"{'Fusion' if primary_source == 'FUSION' else 'ROI'} frames: {stats['primary']}",
        f"Fallback frames: {stats['fallback']}", f"No-hand frames: {stats['no_hand']}",
        f"Unknown frames: {stats['unknown']}", f"Unknown rate: {stats['unknown']/stats['frames']:.6f}",
        f"Average FPS: {average_fps:.3f}", f"Average inference time: {average_ms:.3f} ms", "", "GESTURE COUNTS",
    ]
    lines += [f"{name}: {stats['counts'].get(name, 0)}" for name in GESTURES]
    lines += ["", "Runtime statistics without ground-truth are not accuracy."]
    report_path.write_text("\n".join(lines)+"\n", encoding="utf-8")
    update_comparison_csv()
    return stats
