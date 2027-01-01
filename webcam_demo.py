"""P9 real-time hybrid webcam demo. Display only: no OS actions are executed here."""

from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from pathlib import Path

import cv2

from src.gesture_controller import GestureController
from src.inference import FALLBACK_SOURCE, ROI_SOURCE, HybridGestureRecognizer, RecognitionResult


OUTPUT_DIR = Path("outputs/p9")


def create_parser(control: bool = False) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="P9 hybrid ROI/full-frame webcam inference.")
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--roi-threshold", type=float, default=0.80)
    parser.add_argument("--fallback-threshold", type=float, default=0.85)
    parser.add_argument("--smoothing-window", type=int, default=7)
    parser.add_argument("--stable-frames", type=int, default=5)
    parser.add_argument("--cooldown", type=float, default=1.5)
    parser.add_argument("--hand-grace-frames", type=int, default=5)
    parser.add_argument("--width", type=int, default=0)
    parser.add_argument("--height", type=int, default=0)
    parser.add_argument("--mirror", action="store_true", help="Mirror display and inference frame; default OFF.")
    parser.add_argument("--debug", action="store_true")
    parser.add_argument("--headless", action="store_true", help="Process camera without cv2 window (smoke/runtime check).")
    parser.add_argument("--max-frames", type=int, default=0, help="0 runs until q; positive value enables bounded sessions.")
    if control:
        group = parser.add_mutually_exclusive_group()
        group.add_argument("--enable-actions", action="store_true", help="Explicitly enable safe pyautogui key actions.")
        group.add_argument("--dry-run", action="store_true", help="Print/log actions without executing them (default).")
    return parser


def validate_args(args: argparse.Namespace) -> None:
    if args.camera < 0 or args.smoothing_window <= 0 or args.stable_frames <= 0:
        raise ValueError("camera>=0, smoothing-window>0 và stable-frames>0 là bắt buộc.")
    if args.cooldown < 0 or args.hand_grace_frames < 0 or args.max_frames < 0:
        raise ValueError("cooldown, hand-grace-frames và max-frames phải >=0.")
    if (args.width < 0) or (args.height < 0):
        raise ValueError("width/height phải >=0.")


def write_config(args: argparse.Namespace, recognizer: HybridGestureRecognizer) -> None:
    config = {
        "roi_checkpoint": str(recognizer.roi_checkpoint_path),
        "fullframe_checkpoint": str(recognizer.fullframe_checkpoint_path),
        "camera_index": args.camera, "roi_padding": 0.20,
        "mediapipe_detection_confidence": 0.50, "mediapipe_tracking_confidence": 0.50,
        "roi_confidence_threshold": args.roi_threshold,
        "fallback_confidence_threshold": args.fallback_threshold,
        "smoothing_window": args.smoothing_window, "stable_frames": args.stable_frames,
        "cooldown": args.cooldown, "hand_grace_frames": args.hand_grace_frames,
        "mirror": args.mirror, "device": str(recognizer.device),
        "actions_enabled": bool(getattr(args, "enable_actions", False)),
        "camera_data_processing": "local_only", "test_set_used": False, "training": False,
    }
    (OUTPUT_DIR / "webcam_config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")


def draw_overlay(frame, result: RecognitionResult, fps: float, action_text: str, cooldown: float) -> None:
    if result.bbox is not None:
        x_min, y_min, x_max, y_max = result.bbox
        cv2.rectangle(frame, (x_min, y_min), (x_max, y_max), (0, 255, 0), 2)
    lines = [
        f"Gesture: {result.gesture}", f"Confidence: {100*result.confidence:.1f}%",
        f"Source: {result.source}", f"FPS: {fps:.1f}",
        f"Hand: {'DETECTED' if result.hand_detected else 'NOT DETECTED'}",
        f"Action: {action_text}", f"Cooldown: {cooldown:.1f}s",
    ]
    for index, text in enumerate(lines):
        cv2.putText(frame, text, (12, 28 + 26 * index), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (30, 240, 30), 2)


def write_report(args: argparse.Namespace, recognizer: HybridGestureRecognizer, stats: dict[str, object]) -> None:
    counts: Counter = stats["gesture_counts"]
    lines = [
        "=" * 40, "P9 REAL-TIME HYBRID WEBCAM REPORT", "=" * 40,
        f"ROI checkpoint: {recognizer.roi_checkpoint_path}",
        f"Full-frame checkpoint: {recognizer.fullframe_checkpoint_path}", f"Device: {recognizer.device}",
        f"Camera: {args.camera} (OPEN and frame-read PASS)", "MediaPipe: enabled (video tracking mode)",
        "ROI padding: 0.20", "Detection threshold: 0.50", "Tracking threshold: 0.50",
        f"ROI confidence threshold: {args.roi_threshold:.2f}",
        f"Fallback threshold: {args.fallback_threshold:.2f}", "Smoothing: moving average; resets on source switch",
        f"Window: {args.smoothing_window}", f"Stable frames: {args.stable_frames}",
        f"Cooldown: {args.cooldown:.1f} sec", f"Hand grace frames: {args.hand_grace_frames}",
        f"Mirror: {args.mirror}", f"Actions enabled: {bool(getattr(args, 'enable_actions', False))}", "",
        "=" * 40, "RUNTIME", "=" * 40,
        f"Frames processed: {stats['frames']}", f"ROI frames: {stats['roi_frames']}",
        f"Fallback frames: {stats['fallback_frames']}", f"No-hand frames: {stats['no_hand_frames']}",
        f"Unknown frames: {stats['unknown_frames']}", f"Average FPS: {stats['average_fps']:.3f}",
        f"Average inference time: {stats['average_inference_ms']:.3f} ms", "",
        "=" * 40, "GESTURE COUNTS", "=" * 40,
    ]
    lines.extend(f"{name}: {counts.get(name, 0)}" for name in ("A", "B", "C", "Five", "Point", "V", "Unknown", "No hand"))
    lines.extend([
        "", "=" * 40, "LIMITATIONS", "=" * 40,
        "- Webcam domain differs from the dataset.", "- No explicit no-hand class exists.",
        "- MediaPipe may fail on blur/occlusion.",
        "- Full-frame fallback can produce false positives without hand gating.",
        "- CPU inference FPS may be limited.", "- Runtime session has no ground-truth; no live accuracy is claimed.",
        "- Camera frames are processed locally and are not saved/uploaded by default.", "=" * 40,
    ])
    (OUTPUT_DIR / "webcam_report.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_webcam(args: argparse.Namespace, controller: GestureController | None = None) -> dict[str, object]:
    validate_args(args); OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    recognizer = HybridGestureRecognizer(
        roi_threshold=args.roi_threshold, fallback_threshold=args.fallback_threshold,
        smoothing_window=args.smoothing_window, hand_grace_frames=args.hand_grace_frames,
    )
    print(f"Device: {recognizer.device}")
    print("Checkpoint mapping + dummy forward (ROI and full-frame): PASS")
    write_config(args, recognizer)
    cap = cv2.VideoCapture(args.camera)
    if args.width > 0: cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    if args.height > 0: cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
    stats: dict[str, object] = {
        "frames": 0, "roi_frames": 0, "fallback_frames": 0, "no_hand_frames": 0,
        "unknown_frames": 0, "gesture_counts": Counter(), "inference_seconds": 0.0,
        "fps_sum": 0.0, "average_fps": 0.0, "average_inference_ms": 0.0,
    }
    previous_time = time.perf_counter(); fps_ema = 0.0; previous_source: str | None = None
    try:
        if not cap.isOpened():
            raise RuntimeError("Không mở được camera.")
        warmup_ok = 0
        for _ in range(5):
            ret, frame = cap.read()
            if ret and frame is not None: warmup_ok += 1
        if warmup_ok == 0:
            raise RuntimeError("Camera mở nhưng không đọc được frame trong 5 lần warm-up.")
        print(f"Camera: OPEN; warm-up frames read: {warmup_ok}/5")
        previous_time = time.perf_counter()
        fps_ema = 0.0
        failures = 0
        while True:
            ret, frame = cap.read()
            if not ret or frame is None:
                failures += 1; print(f"WARNING: camera frame read failed ({failures}/10)", flush=True)
                if failures >= 10: break
                continue
            failures = 0
            if args.mirror: frame = cv2.flip(frame, 1)
            inference_start = time.perf_counter(); result = recognizer.recognize(frame)
            inference_seconds = time.perf_counter() - inference_start
            now = time.perf_counter(); instantaneous = 1.0 / max(now - previous_time, 1e-9); previous_time = now
            fps_ema = instantaneous if fps_ema == 0 else 0.9 * fps_ema + 0.1 * instantaneous
            if controller is not None and previous_source is not None and result.source != previous_source:
                controller.reset_stability()
            previous_source = result.source
            if controller is None:
                action_text, cooldown_remaining = "DISABLED", 0.0
            else:
                decision = controller.update(
                    result.gesture, result.confidence, result.source, result.action_hand_evidence
                )
                action_text = decision.action or decision.reason
                cooldown_remaining = decision.cooldown_remaining
            stats["frames"] += 1; stats["inference_seconds"] += inference_seconds; stats["fps_sum"] += fps_ema
            stats["roi_frames" if result.source == ROI_SOURCE else "fallback_frames"] += 1
            stats["no_hand_frames"] += int(result.gesture == "No hand")
            stats["unknown_frames"] += int(result.gesture == "Unknown")
            stats["gesture_counts"][result.gesture] += 1
            if args.debug:
                print(f"source={result.source} raw={result.raw_gesture}:{result.raw_confidence:.3f} "
                      f"smooth={result.gesture}:{result.confidence:.3f} hand={result.hand_detected} "
                      f"frame_ms={1000*inference_seconds:.1f}")
            draw_overlay(frame, result, fps_ema, action_text, cooldown_remaining)
            if not args.headless:
                cv2.imshow("P9 Hybrid Hand Gesture Recognition", frame)
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"): break
                if key == ord("r"):
                    recognizer.reset()
                    if controller is not None: controller.reset()
            if args.max_frames > 0 and int(stats["frames"]) >= args.max_frames: break
    finally:
        cap.release(); cv2.destroyAllWindows(); recognizer.close()
    frames = int(stats["frames"])
    if frames == 0:
        raise RuntimeError("Camera opened but no inference frame was processed.")
    stats["average_fps"] = float(stats["fps_sum"]) / frames
    stats["average_inference_ms"] = 1000 * float(stats["inference_seconds"]) / frames
    write_report(args, recognizer, stats)
    print(f"Clean exit: PASS; frames={frames}, average_fps={stats['average_fps']:.2f}")
    return stats


def main() -> int:
    args = create_parser(control=False).parse_args()
    run_webcam(args, controller=None)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
