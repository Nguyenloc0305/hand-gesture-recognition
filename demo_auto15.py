"""P14 AUTO15 display demo; camera runs only without --smoke-test."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
import time

import cv2

from src.fusion_inference_auto15 import AUTO15_SOURCE, Auto15FusionRecognizer
from src.gesture_controller import GestureController
from webcam_demo import create_parser, validate_args


MODE = "AUTO15 — CNN + AUTOMATIC SELECTED 15 FEATURES"


def overlay(frame, result, fps, old_count, new_count):
    if result.bbox is not None:
        x1, y1, x2, y2 = result.bbox; cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
    lines = [f"MODE: {MODE}", f"Gesture: {result.gesture}", f"Confidence: {100*result.confidence:.1f}%",
             f"Source: {result.source}", f"FPS: {fps:.1f}", f"Selected: {old_count} OLD + {new_count} NEW"]
    for i, value in enumerate(lines): cv2.putText(frame, value, (12, 28 + 27*i), cv2.FONT_HERSHEY_SIMPLEX, .60, (30, 240, 30), 2)


def main() -> int:
    parser = create_parser(control=False); parser.description = "P14 AUTO15 fusion demo."
    parser.add_argument("--smoke-test", action="store_true"); args = parser.parse_args(); validate_args(args)
    recognizer = Auto15FusionRecognizer(fusion_threshold=args.roi_threshold, fallback_threshold=args.fallback_threshold,
                                        smoothing_window=args.smoothing_window, hand_grace_frames=args.hand_grace_frames)
    print(f"MODE: {MODE}"); print("P7/P8/P14 checkpoints + pool30 scaler + selected15 + dummy forwards: PASS")
    if args.smoke_test: recognizer.close(); print("demo_auto15 static smoke: PASS"); return 0
    controller = GestureController(stable_frames=args.stable_frames, cooldown=args.cooldown, enable_actions=False,
                                   action_log="outputs/p14/auto15_action_log.csv")
    capture = cv2.VideoCapture(args.camera); stats = {"frames": 0, "auto15": 0, "fallback": 0, "counts": Counter(), "time": 0.}
    previous, ema, previous_source = time.perf_counter(), 0., None
    try:
        if not capture.isOpened(): raise RuntimeError("Không mở được camera.")
        if not any(capture.read()[0] for _ in range(5)): raise RuntimeError("Camera không đọc được warm-up frame.")
        while True:
            ok, frame = capture.read()
            if not ok or frame is None: break
            if args.mirror: frame = cv2.flip(frame, 1)
            start = time.perf_counter(); result = recognizer.recognize(frame); elapsed = time.perf_counter() - start
            now = time.perf_counter(); current = 1/max(now-previous, 1e-9); previous = now; ema = current if not ema else .9*ema+.1*current
            if previous_source is not None and result.source != previous_source: controller.reset_stability()
            previous_source = result.source; controller.update(result.gesture, result.confidence, result.source, result.action_hand_evidence)
            stats["frames"] += 1; stats["auto15" if result.source == AUTO15_SOURCE else "fallback"] += 1
            stats["counts"][result.gesture] += 1; stats["time"] += elapsed
            overlay(frame, result, ema, recognizer.old_count, recognizer.new_count)
            if not args.headless:
                cv2.imshow(MODE, frame); key = cv2.waitKey(1) & 0xFF
                if key == ord("q"): break
                if key == ord("r"): recognizer.reset(); controller.reset()
            if args.max_frames > 0 and stats["frames"] >= args.max_frames: break
    finally: capture.release(); cv2.destroyAllWindows(); recognizer.close()
    if not stats["frames"]: raise RuntimeError("No AUTO15 inference frame processed.")
    Path("outputs/p14/auto15_live_latest.txt").write_text(
        f"P14 AUTO15 RUNTIME STATISTICS\nFrames processed: {stats['frames']}\nAUTO15 frames: {stats['auto15']}\n"
        f"Fallback frames: {stats['fallback']}\nAverage inference: {1000*stats['time']/stats['frames']:.3f} ms\n"
        "Runtime statistics without ground truth are not accuracy.\n", encoding="utf-8")
    return 0


if __name__ == "__main__": raise SystemExit(main())
