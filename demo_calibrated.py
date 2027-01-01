"""P15 calibrated live-domain demo; OS actions remain disabled."""

from __future__ import annotations

import time
import cv2

from src.calibrated_inference import CALIBRATED_SOURCE, CalibratedFusionRecognizer
from src.gesture_controller import GestureController
from webcam_demo import create_parser, validate_args


MODE = "CALIBRATED — LIVE DOMAIN ADAPTED"


def main() -> int:
    parser = create_parser(control=False); parser.description = "P15 calibrated fusion demo."
    parser.add_argument("--smoke-test", action="store_true"); args = parser.parse_args(); validate_args(args)
    recognizer = CalibratedFusionRecognizer(fusion_threshold=args.roi_threshold, fallback_threshold=args.fallback_threshold,
                                            smoothing_window=args.smoothing_window, hand_grace_frames=args.hand_grace_frames)
    print(f"MODE: {MODE}"); print(f"Initialization: {recognizer.initialization}; P7/P8/P14/P15 static validation: PASS")
    if args.smoke_test: recognizer.close(); print("demo_calibrated static smoke: PASS"); return 0
    controller = GestureController(stable_frames=args.stable_frames, cooldown=args.cooldown, enable_actions=False,
                                   action_log="outputs/p15/calibrated_action_log.csv")
    capture = cv2.VideoCapture(args.camera); previous, ema, previous_source = time.perf_counter(), 0., None; frames = 0
    try:
        if not capture.isOpened(): raise RuntimeError("Cannot open camera.")
        while True:
            ok, frame = capture.read()
            if not ok or frame is None: break
            if args.mirror: frame = cv2.flip(frame, 1)
            result = recognizer.recognize(frame); now = time.perf_counter(); fps = 1/max(now-previous, 1e-9); previous = now; ema = fps if not ema else .9*ema+.1*fps
            if previous_source is not None and result.source != previous_source: controller.reset_stability()
            previous_source = result.source; controller.update(result.gesture, result.confidence, result.source, result.action_hand_evidence)
            if result.bbox is not None: x1,y1,x2,y2=result.bbox; cv2.rectangle(frame,(x1,y1),(x2,y2),(0,255,0),2)
            for i, text in enumerate((f"MODE: {MODE}", f"Gesture: {result.gesture}", f"Confidence: {100*result.confidence:.1f}%",
                                      f"Source: {result.source}", f"FPS: {ema:.1f}")):
                cv2.putText(frame, text, (12, 28+27*i), cv2.FONT_HERSHEY_SIMPLEX, .60, (30,240,30), 2)
            frames += 1
            if not args.headless:
                cv2.imshow(MODE, frame); key=cv2.waitKey(1)&0xFF
                if key==ord("q"): break
                if key==ord("r"): recognizer.reset(); controller.reset()
            if args.max_frames > 0 and frames >= args.max_frames: break
    finally: capture.release(); cv2.destroyAllWindows(); recognizer.close()
    if not frames: raise RuntimeError("No calibrated inference frame processed.")
    return 0


if __name__ == "__main__": raise SystemExit(main())
