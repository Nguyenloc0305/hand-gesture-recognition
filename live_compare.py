"""P11 controlled live, same-frame BEFORE/AFTER evaluation with ground truth."""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import random
import time

import cv2
import pandas as pd

from src.live_evaluation import SameFrameEvaluator
from src.live_metrics import finalize_outputs, print_final_console
from src.utils import CLASS_NAMES


OUTPUT_DIR = Path("outputs/p11")
FRAME_CSV = OUTPUT_DIR / "p11_frame_predictions.csv"
CONFIG_PATH = OUTPUT_DIR / "p11_session_config.json"
LOG_PATH = OUTPUT_DIR / "p11_session_log.txt"
PREPARE_SECONDS = 3.0
TEST_SECONDS = 10.0
FRAME_COLUMNS = [
    "frame_id", "timestamp", "ground_truth", "phase", "class_elapsed_seconds", "hand_detected",
    "before_source", "before_raw_pred", "before_raw_confidence", "before_final_pred", "before_final_confidence",
    "after_source", "after_raw_pred", "after_raw_confidence", "after_final_pred", "after_final_confidence",
    "before_correct", "after_correct", "before_inference_ms", "after_inference_ms",
    "shared_detection_ms", "combined_loop_fps", "after_error",
]


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description="P11 controlled same-frame live BEFORE/AFTER evaluation.")
    result.add_argument("--camera", type=int, default=0)
    result.add_argument("--prepare-seconds", type=float, default=PREPARE_SECONDS)
    result.add_argument("--test-seconds", type=float, default=TEST_SECONDS)
    result.add_argument("--width", type=int, default=0); result.add_argument("--height", type=int, default=0)
    result.add_argument("--shuffle", action="store_true", help="Shuffle class order deterministically with seed 42.")
    result.add_argument("--save-video", action="store_true", help="Save annotated (not raw) session video.")
    result.add_argument("--smoke-test", action="store_true", help="Validate models/scaler/dummy forwards without camera.")
    return result


def validate_args(args: argparse.Namespace) -> None:
    if args.camera < 0 or args.prepare_seconds <= 0 or args.test_seconds <= 0:
        raise ValueError("camera>=0, prepare-seconds>0 and test-seconds>0 are required.")
    if args.width < 0 or args.height < 0:
        raise ValueError("width/height must be >=0.")


def now_iso() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="milliseconds")


def log(message: str) -> None:
    line = f"{now_iso()} | {message}"
    print(line, flush=True)
    with LOG_PATH.open("a", encoding="utf-8") as stream: stream.write(line+"\n")


def color_for(prediction: str, truth: str) -> tuple[int, int, int]:
    if prediction == truth: return (30, 220, 30)
    if prediction in {"Unknown", "No hand"}: return (0, 190, 255)
    return (30, 30, 230)


def put(frame, text: str, position: tuple[int, int], scale: float = 0.65, color=(255, 255, 255), thickness: int = 2) -> None:
    cv2.putText(frame, text, position, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thickness, cv2.LINE_AA)


def draw_ready(frame) -> None:
    height, width = frame.shape[:2]
    cv2.rectangle(frame, (0, 0), (width, height), (0, 0, 0), 2)
    put(frame, "P11 CONTROLLED LIVE TEST", (25, 55), 1.0, (30, 240, 240), 3)
    put(frame, "Press SPACE to start controlled test.", (25, height//2-10), 0.8, (255, 255, 255), 2)
    put(frame, "Press Q to quit.", (25, height//2+35), 0.75, (255, 255, 255), 2)
    put(frame, "One camera session; same frame for BEFORE and AFTER.", (25, height-35), 0.55, (180, 220, 180), 1)


def draw_comparison(frame, result, truth: str, phase: str, elapsed: float, duration: float, frame_id: int) -> None:
    height, width = frame.shape[:2]
    if result.bbox is not None:
        x1, y1, x2, y2 = result.bbox; cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
    cv2.rectangle(frame, (0, 0), (width, 105), (0, 0, 0), -1)
    put(frame, "P11 CONTROLLED LIVE TEST", (15, 28), 0.67, (30, 240, 240), 2)
    if phase == "prepare":
        countdown = max(1, int(math.ceil(duration-elapsed)))
        put(frame, f"SHOW GESTURE: {truth}", (15, 66), 1.05, (0, 220, 255), 3)
        put(frame, f"PREPARE: {countdown}", (width-230, 65), 0.8, (0, 220, 255), 2)
    else:
        put(frame, f"GROUND TRUTH: {truth}", (15, 66), 1.0, (255, 255, 255), 3)
        put(frame, f"RECORDING: {elapsed:.1f} / {duration:.1f}s", (width-330, 65), 0.65, (20, 20, 255), 2)
    divider = width//2; cv2.line(frame, (divider, 115), (divider, height-50), (200, 200, 200), 1)
    before_color = color_for(result.before.final_pred, truth); after_color = color_for(result.after.final_pred, truth)
    put(frame, "BEFORE", (20, 145), 0.8, (255, 220, 100), 2)
    put(frame, f"Pred: {result.before.final_pred}", (20, 182), 0.75, before_color, 2)
    put(frame, f"Confidence: {100*result.before.final_confidence:.1f}%", (20, 215), 0.55, before_color, 1)
    put(frame, f"Source: {result.before.source}", (20, 245), 0.5, (230, 230, 230), 1)
    put(frame, "AFTER", (divider+20, 145), 0.8, (100, 220, 255), 2)
    put(frame, f"Pred: {result.after.final_pred}", (divider+20, 182), 0.75, after_color, 2)
    put(frame, f"Confidence: {100*result.after.final_confidence:.1f}%", (divider+20, 215), 0.55, after_color, 1)
    put(frame, f"Source: {result.after.source}", (divider+20, 245), 0.5, (230, 230, 230), 1)
    fps = 1000.0/max(result.combined_loop_ms, 1e-9)
    cv2.rectangle(frame, (0, height-45), (width, height), (0, 0, 0), -1)
    put(frame, f"Frame: {frame_id}   Combined loop FPS: {fps:.1f}   Press Q to abort   S screenshot", (15, height-16), 0.52, (255, 255, 255), 1)


def save_config(config: dict[str, object]) -> None:
    CONFIG_PATH.write_text(json.dumps(config, indent=2)+"\n", encoding="utf-8")


def incomplete_without_frames(config: dict[str, object]) -> None:
    (OUTPUT_DIR/"p11_report.txt").write_text(
        "="*40+"\nP11 CONTROLLED LIVE BEFORE/AFTER TEST\n"+"="*40+
        "\n\nSession completed: NO\nRecorded TEST frames: 0\nTraining: NO\nTest split used: NO\n\nP11 INCOMPLETE\n",
        encoding="utf-8",
    )


def main() -> int:
    args = parser().parse_args(); validate_args(args)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    evaluator = SameFrameEvaluator()
    print("Static validation: P7/P8/P10/scaler/mapping/dummy forwards PASS")
    print("Shared detector: ENABLED; model weights loaded once; actions: DISABLED")
    if args.smoke_test:
        evaluator.close()
        LOG_PATH.write_text(f"{now_iso()} | P11 static smoke PASS; camera not opened.\n", encoding="utf-8")
        print("P11 static smoke: PASS (camera not opened; no P11 result claimed)")
        return 0

    gesture_order = list(CLASS_NAMES)
    if args.shuffle: random.Random(42).shuffle(gesture_order)
    config: dict[str, object] = {
        "date_time_started": now_iso(), "date_time_finished": None, "camera_index": args.camera,
        "gesture_order": gesture_order, "prepare_seconds": args.prepare_seconds, "test_seconds": args.test_seconds,
        "frame_resolution": None, "before_roi_checkpoint": "models/p8/best_roi_model.pth",
        "before_fallback_checkpoint": "models/p7/best_weighted_model.pth",
        "after_roi_checkpoint": "models/p8/best_roi_model.pth",
        "after_fusion_checkpoint": "models/p10/best_feature_fusion_model.pth",
        "after_fallback_checkpoint": "models/p7/best_weighted_model.pth",
        "roi_padding": 0.20, "mediapipe_detection_threshold": 0.50, "mediapipe_tracking_threshold": 0.50,
        "primary_confidence_threshold": 0.80, "fallback_confidence_threshold": 0.85,
        "smoothing_window": 7, "stable_frames": 5, "hand_grace": 5,
        "shared_mediapipe_detection": True, "same_frame_guarantee": True,
        "device": str(evaluator.device), "seed": 42, "test_set_used": False, "training": False,
        "save_video": bool(args.save_video), "session_completed": False, "completed_classes": [],
    }
    LOG_PATH.write_text("", encoding="utf-8"); save_config(config)
    capture = cv2.VideoCapture(args.camera)
    if args.width > 0: capture.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    if args.height > 0: capture.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
    video_writer = None; aborted = False; started = False; completed_classes: list[str] = []; frame_id = 0
    screenshot_dir = OUTPUT_DIR/"screenshots"
    session_error: str | None = None
    with FRAME_CSV.open("w", newline="", encoding="utf-8-sig") as csv_stream:
        writer = csv.DictWriter(csv_stream, fieldnames=FRAME_COLUMNS); writer.writeheader(); csv_stream.flush()
        try:
            if not capture.isOpened(): raise RuntimeError(f"Cannot open camera index {args.camera}.")
            warmup = 0; first_frame = None
            for _ in range(25):
                ok, candidate = capture.read()
                if ok and candidate is not None: warmup += 1; first_frame = candidate
            if warmup == 0 or first_frame is None: raise RuntimeError("Camera opened but no warmup frames were readable.")
            height, width = first_frame.shape[:2]; config["frame_resolution"] = {"width": width, "height": height}; save_config(config)
            log(f"Camera opened once; warmup={warmup}/25; resolution={width}x{height}")
            if args.save_video:
                video_writer = cv2.VideoWriter(str(OUTPUT_DIR/"p11_session.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 20.0, (width, height))
                if not video_writer.isOpened(): raise RuntimeError("Cannot open annotated video writer.")
            while not started:
                ok, frame = capture.read()
                if not ok or frame is None: raise RuntimeError("Camera frame read failed before session start.")
                draw_ready(frame); cv2.imshow("P11 Controlled Live Same-Frame Comparison", frame)
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"): aborted = True; break
                if key == 32: started = True; log("SPACE pressed; controlled session started")
            for truth in gesture_order if started and not aborted else []:
                prepare_start = time.perf_counter()
                while time.perf_counter()-prepare_start < args.prepare_seconds:
                    ok, frame = capture.read()
                    if not ok or frame is None: raise RuntimeError(f"Camera read failed during {truth} prepare.")
                    result = evaluator.infer(frame)
                    elapsed = time.perf_counter()-prepare_start
                    draw_comparison(frame, result, truth, "prepare", elapsed, args.prepare_seconds, frame_id)
                    if video_writer is not None: video_writer.write(frame)
                    cv2.imshow("P11 Controlled Live Same-Frame Comparison", frame)
                    key = cv2.waitKey(1) & 0xFF
                    if key == ord("q"): aborted = True; break
                    if key == ord("s"):
                        screenshot_dir.mkdir(parents=True, exist_ok=True)
                        cv2.imwrite(str(screenshot_dir/f"{truth}_prepare_{int(time.time()*1000)}.png"), frame)
                if aborted: break
                evaluator.reset_states(); log(f"TEST start: {truth}; BEFORE/AFTER temporal states reset")
                test_start = time.perf_counter(); class_frames = 0
                while time.perf_counter()-test_start < args.test_seconds:
                    ok, frame = capture.read()
                    if not ok or frame is None: raise RuntimeError(f"Camera read failed during {truth} TEST.")
                    result = evaluator.infer(frame); elapsed = time.perf_counter()-test_start; frame_id += 1; class_frames += 1
                    row = {
                        "frame_id": frame_id, "timestamp": now_iso(), "ground_truth": truth, "phase": "test",
                        "class_elapsed_seconds": f"{elapsed:.6f}", "hand_detected": result.hand_detected,
                        "before_source": result.before.source, "before_raw_pred": result.before.raw_pred,
                        "before_raw_confidence": f"{result.before.raw_confidence:.8f}",
                        "before_final_pred": result.before.final_pred, "before_final_confidence": f"{result.before.final_confidence:.8f}",
                        "after_source": result.after.source, "after_raw_pred": result.after.raw_pred,
                        "after_raw_confidence": f"{result.after.raw_confidence:.8f}",
                        "after_final_pred": result.after.final_pred, "after_final_confidence": f"{result.after.final_confidence:.8f}",
                        "before_correct": result.before.final_pred == truth, "after_correct": result.after.final_pred == truth,
                        "before_inference_ms": f"{result.before.inference_ms:.6f}", "after_inference_ms": f"{result.after.inference_ms:.6f}",
                        "shared_detection_ms": f"{result.detection_ms:.6f}",
                        "combined_loop_fps": f"{1000.0/max(result.combined_loop_ms,1e-9):.6f}",
                        "after_error": result.after_error or "",
                    }
                    writer.writerow(row); csv_stream.flush()
                    if result.after_error: log(f"Frame {frame_id} geometry failure: {result.after_error}")
                    draw_comparison(frame, result, truth, "test", elapsed, args.test_seconds, frame_id)
                    if video_writer is not None: video_writer.write(frame)
                    cv2.imshow("P11 Controlled Live Same-Frame Comparison", frame)
                    key = cv2.waitKey(1) & 0xFF
                    if key == ord("q"): aborted = True; break
                    if key == ord("s"):
                        screenshot_dir.mkdir(parents=True, exist_ok=True)
                        cv2.imwrite(str(screenshot_dir/f"{truth}_test_{frame_id}.png"), frame)
                if aborted: break
                if class_frames > 0:
                    completed_classes.append(truth); log(f"TEST complete: {truth}; recorded_frames={class_frames}")
        except Exception as exc:
            session_error = f"{type(exc).__name__}: {exc}"
            log(f"SESSION ERROR: {session_error}")
        finally:
            capture.release()
            if video_writer is not None: video_writer.release()
            cv2.destroyAllWindows(); evaluator.close()

    completed = set(completed_classes) == set(CLASS_NAMES)
    config["date_time_finished"] = now_iso(); config["session_completed"] = completed
    config["completed_classes"] = completed_classes; config["aborted"] = aborted
    config["session_error"] = session_error; save_config(config)
    log(f"Session exit; completed={completed}; classes={completed_classes}; frames={frame_id}")
    frame = pd.read_csv(FRAME_CSV)
    if frame.empty:
        incomplete_without_frames(config)
        print(f"P11 INCOMPLETE: no TEST frames recorded; partial config/log saved. Error: {session_error or 'none'}")
        return 2
    results = finalize_outputs(frame, config, completed, OUTPUT_DIR)
    print_final_console(results, completed)
    return 0 if completed else 2


if __name__ == "__main__": raise SystemExit(main())
