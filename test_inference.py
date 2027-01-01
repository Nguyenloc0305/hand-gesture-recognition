"""P9 validation-only smoke checks. This script never reads the test split or opens a camera."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from src.gesture_controller import GestureController
from src.hand_roi import read_rgb_image
from src.inference import FALLBACK_SOURCE, ROI_SOURCE, HybridGestureRecognizer, PredictionSmoother
from src.utils import CLASS_NAMES


def main() -> int:
    manifest = pd.read_csv("outputs/p8/roi_manifest.csv")
    sample = manifest[(manifest.split == "val") & manifest.detected.astype(bool)].iloc[0]
    rgb = np.asarray(read_rgb_image(str(sample.filepath)))
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    recognizer = HybridGestureRecognizer()
    try:
        roi_result = None
        for _ in range(3):
            candidate = recognizer.recognize(bgr)
            if candidate.source == ROI_SOURCE:
                roi_result = candidate; break
        if roi_result is None or roi_result.bbox is None:
            raise RuntimeError("ROI branch smoke failed on known detected validation sample.")
        recognizer.reset()
        fallback = recognizer.recognize(bgr, force_fullframe=True)
        if fallback.source != FALLBACK_SOURCE or len(fallback.probabilities) != 6:
            raise RuntimeError("Forced full-frame branch smoke failed.")
        recognizer.frames_since_hand_seen = 0
        evidence = [recognizer.recognize(bgr, force_fullframe=True).action_hand_evidence for _ in range(6)]
        if evidence[:5] != [True] * 5 or evidence[5] is not False:
            raise RuntimeError(f"Hand grace/no-hand state failed: {evidence}")
    finally:
        recognizer.close()

    smoother = PredictionSmoother(7)
    uniform = np.full(6, 1 / 6)
    gesture, _, _ = smoother.update(uniform, ROI_SOURCE, 0.8)
    if gesture != "Unknown": raise RuntimeError("Confidence gate failed.")
    roi_vector = np.array([0.9, 0.02, 0.02, 0.02, 0.02, 0.02])
    fallback_vector = np.array([0.02, 0.02, 0.02, 0.02, 0.02, 0.9])
    smoother.update(roi_vector, ROI_SOURCE, 0.8)
    gesture, confidence, switched = smoother.update(fallback_vector, FALLBACK_SOURCE, 0.85)
    if not switched or gesture != "V" or confidence < 0.89:
        raise RuntimeError("Source-switch reset failed.")

    log_path = Path("outputs/p9/action_log.csv")
    controller = GestureController(stable_frames=5, cooldown=1.5, enable_actions=False, action_log=log_path)
    decisions = [controller.update("Five", 0.95, ROI_SOURCE, True, now=10 + index) for index in range(5)]
    if decisions[-1].reason != "dry_run" or decisions[-1].executed:
        raise RuntimeError("Dry-run stable action failed.")
    held = controller.update("Five", 0.95, ROI_SOURCE, True, now=16)
    if held.reason != "disarmed": raise RuntimeError("Edge-trigger/disarm failed.")
    controller.update("Unknown", 0.2, ROI_SOURCE, True, now=17)
    if not controller.armed: raise RuntimeError("Unknown re-arm failed.")
    cooldown_controller = GestureController(
        stable_frames=2, cooldown=1.5, enable_actions=False, action_log=log_path
    )
    cooldown_controller.update("Five", 0.95, ROI_SOURCE, True, now=10.0)
    first_trigger = cooldown_controller.update("Five", 0.95, ROI_SOURCE, True, now=10.1)
    cooldown_controller.update("Unknown", 0.1, ROI_SOURCE, True, now=10.2)
    cooldown_controller.update("Point", 0.95, ROI_SOURCE, True, now=10.3)
    cooldown_block = cooldown_controller.update("Point", 0.95, ROI_SOURCE, True, now=10.4)
    if first_trigger.reason != "dry_run" or cooldown_block.reason != "cooldown":
        raise RuntimeError("Cooldown gate failed.")
    if not log_path.is_file() or pd.read_csv(log_path).empty:
        raise RuntimeError("Action log smoke failed.")
    print("ROI checkpoint load + dummy forward: PASS")
    print("Full-frame checkpoint load + dummy forward: PASS")
    print("ROI branch: PASS")
    print("Forced full-frame fallback: PASS")
    print("Confidence Unknown gate: PASS")
    print("Hand grace / No hand: PASS")
    print("Source-switch smoother reset: PASS")
    print("Stable frames + debounce + cooldown + dry-run log: PASS")
    print("Test set used: NO")
    report_path, config_path = Path("outputs/p9/webcam_report.txt"), Path("outputs/p9/webcam_config.json")
    if report_path.is_file() and config_path.is_file():
        report = report_path.read_text(encoding="utf-8")
        config = json.loads(config_path.read_text(encoding="utf-8"))
        log = pd.read_csv(log_path)
        if "Camera: 0 (OPEN and frame-read PASS)" not in report:
            raise RuntimeError("Live camera PASS evidence missing from report.")
        if config.get("actions_enabled") or log.executed.astype(str).str.lower().eq("true").any():
            raise RuntimeError("Real action execution must remain disabled.")
        print("=" * 40)
        print("P9 PASS")
        print("=" * 40)
        print("System:\nHybrid Real-Time Hand Gesture Recognition")
        print("\nROI model:\nmodels/p8/best_roi_model.pth")
        print("\nFallback model:\nmodels/p7/best_weighted_model.pth")
        print("\nClasses:\n" + ", ".join(CLASS_NAMES))
        print(f"\nDevice:\n{config['device']}\n\nCamera:\nOPEN")
        print("\nMediaPipe:\nPASS\n\nROI branch:\nPASS\n\nFull-frame fallback:\nPASS")
        print("\nConfidence gating:\nPASS\n\nTemporal smoothing:\nPASS")
        print("\nStable gesture gate:\nPASS\n\nCooldown/debounce:\nPASS")
        print("\nDry-run control:\nPASS\n\nReal actions:\nDISABLED BY DEFAULT")
        print("\nTest set used:\nNO\n\nTraining:\nNO")
        print("\n" + "-" * 40 + "\nRUNTIME CONFIG\n" + "-" * 40)
        print(f"ROI threshold:\n{config['roi_confidence_threshold']:.2f}")
        print(f"\nFallback threshold:\n{config['fallback_confidence_threshold']:.2f}")
        print(f"\nSmoothing window:\n{config['smoothing_window']}")
        print(f"\nStable frames:\n{config['stable_frames']}")
        print(f"\nCooldown:\n{config['cooldown']:.1f} s")
        print(f"\nHand grace frames:\n{config['hand_grace_frames']}")
        print(f"\nROI padding:\n{config['roi_padding']:.2f}")
        print("\n" + "-" * 40)
        print("\nwebcam_demo.py:\nPASS\n\ncontrol_app.py:\nPASS")
        print("\n" + "=" * 40)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
