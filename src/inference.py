"""P9 hybrid ROI/full-frame inference with source-aware probability smoothing."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Deque

import cv2
import numpy as np
import torch
from PIL import Image

from .hand_roi import HandROIResult, MediaPipeHandDetector, crop_hand_roi
from .model import create_model, forward_logits, get_device
from .preprocessing import IMAGENET_MEAN, IMAGENET_STD, get_eval_transform
from .utils import CLASS_NAMES, CLASS_TO_IDX, DEFAULT_IMAGE_SIZE


ROI_SOURCE = "ROI"
FALLBACK_SOURCE = "FULLFRAME_FALLBACK"


@dataclass(frozen=True)
class RecognitionResult:
    gesture: str
    confidence: float
    raw_gesture: str
    raw_confidence: float
    source: str
    hand_detected: bool
    bbox: tuple[int, int, int, int] | None
    probabilities: tuple[float, ...]
    frames_since_hand_seen: int
    action_hand_evidence: bool
    detector_error: str | None = None


class PredictionSmoother:
    def __init__(self, window_size: int = 7) -> None:
        if window_size <= 0:
            raise ValueError("smoothing window phải > 0.")
        self.window_size = int(window_size)
        self._buffer: Deque[np.ndarray] = deque(maxlen=self.window_size)
        self.source: str | None = None
        self.source_switches = 0

    def reset(self) -> None:
        self._buffer.clear()
        self.source = None

    def update(self, probabilities: np.ndarray, source: str, threshold: float) -> tuple[str, float, bool]:
        vector = np.asarray(probabilities, dtype=np.float64)
        if vector.shape != (len(CLASS_NAMES),) or not np.isfinite(vector).all():
            raise ValueError(f"Probability vector không hợp lệ: shape={vector.shape}")
        if not np.isclose(vector.sum(), 1.0, atol=1e-4):
            raise ValueError(f"Probabilities không có tổng 1: {vector.sum()}")
        switched = self.source is not None and source != self.source
        if switched:
            self._buffer.clear()
            self.source_switches += 1
        self.source = source
        self._buffer.append(vector)
        mean_probabilities = np.mean(np.stack(tuple(self._buffer)), axis=0)
        index = int(mean_probabilities.argmax())
        confidence = float(mean_probabilities[index])
        gesture = CLASS_NAMES[index] if confidence >= threshold else "Unknown"
        return gesture, confidence, switched


def _load_checkpoint(path: Path, device: torch.device) -> dict[str, object]:
    if not path.is_file():
        raise FileNotFoundError(f"Missing checkpoint: {path}")
    try:
        checkpoint = torch.load(path, map_location=device, weights_only=False)
    except (OSError, RuntimeError, ValueError, EOFError) as exc:
        raise RuntimeError(f"Không load được checkpoint '{path}': {exc}") from exc
    required = {"model_name", "model_state_dict", "class_names", "class_to_idx", "num_classes",
                "input_size", "normalization"}
    missing = sorted(required - set(checkpoint))
    if missing:
        raise RuntimeError(f"Checkpoint '{path}' thiếu metadata: {missing}")
    expected = {
        "model_name": "mobilenet_v2", "class_names": list(CLASS_NAMES), "class_to_idx": CLASS_TO_IDX,
        "num_classes": len(CLASS_NAMES), "input_size": DEFAULT_IMAGE_SIZE,
        "normalization": {"mean": list(IMAGENET_MEAN), "std": list(IMAGENET_STD)},
    }
    for key, value in expected.items():
        if checkpoint.get(key) != value:
            raise RuntimeError(f"Checkpoint mismatch {path} [{key}]: {checkpoint.get(key)} != {value}")
    return checkpoint


def _build_model(checkpoint: dict[str, object], device: torch.device) -> torch.nn.Module:
    model = create_model(
        "mobilenet_v2", num_classes=len(CLASS_NAMES), pretrained=False, freeze_backbone=True,
        unfreeze_last_n=int(checkpoint.get("unfreeze_last_n", 0)), seed=int(checkpoint.get("seed", 42)),
    )
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    return model.to(device).eval()


class HybridGestureRecognizer:
    def __init__(
        self,
        roi_checkpoint: str | Path = "models/p8/best_roi_model.pth",
        fullframe_checkpoint: str | Path = "models/p7/best_weighted_model.pth",
        roi_threshold: float = 0.80,
        fallback_threshold: float = 0.85,
        smoothing_window: int = 7,
        hand_grace_frames: int = 5,
        roi_padding: float = 0.20,
        detection_confidence: float = 0.5,
        tracking_confidence: float = 0.5,
        device: torch.device | None = None,
    ) -> None:
        for name, value in (("roi_threshold", roi_threshold), ("fallback_threshold", fallback_threshold)):
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} phải trong [0,1].")
        if hand_grace_frames < 0:
            raise ValueError("hand_grace_frames phải >= 0.")
        self.device = device or get_device()
        self.roi_checkpoint_path, self.fullframe_checkpoint_path = Path(roi_checkpoint), Path(fullframe_checkpoint)
        roi_metadata = _load_checkpoint(self.roi_checkpoint_path, self.device)
        full_metadata = _load_checkpoint(self.fullframe_checkpoint_path, self.device)
        if not roi_metadata.get("roi_enabled"):
            raise RuntimeError("ROI checkpoint không có roi_enabled=true.")
        if roi_metadata["class_names"] != full_metadata["class_names"] or roi_metadata["class_to_idx"] != full_metadata["class_to_idx"]:
            raise RuntimeError("ROI/full-frame checkpoint class mapping mismatch.")
        self.roi_model = _build_model(roi_metadata, self.device)
        self.fullframe_model = _build_model(full_metadata, self.device)
        self.transform = get_eval_transform(DEFAULT_IMAGE_SIZE)
        self.detector = MediaPipeHandDetector(
            min_detection_confidence=detection_confidence, padding_ratio=roi_padding,
            max_num_hands=1, static_image_mode=False, min_tracking_confidence=tracking_confidence,
        )
        self.roi_threshold, self.fallback_threshold = float(roi_threshold), float(fallback_threshold)
        self.hand_grace_frames = int(hand_grace_frames)
        self.frames_since_hand_seen = self.hand_grace_frames + 1
        self.smoother = PredictionSmoother(smoothing_window)
        self._sanity_check_models()

    def _sanity_check_models(self) -> None:
        dummy = torch.zeros((1, 3, DEFAULT_IMAGE_SIZE, DEFAULT_IMAGE_SIZE), device=self.device)
        with torch.inference_mode():
            for name, model in (("ROI", self.roi_model), ("full-frame", self.fullframe_model)):
                logits = forward_logits(model, dummy)
                if tuple(logits.shape) != (1, len(CLASS_NAMES)) or not torch.isfinite(logits).all():
                    raise RuntimeError(f"{name} dummy-forward sanity failed.")

    def reset(self) -> None:
        self.smoother.reset()
        self.frames_since_hand_seen = self.hand_grace_frames + 1

    def close(self) -> None:
        self.detector.close()

    def _infer_image(self, image: Image.Image, model: torch.nn.Module) -> np.ndarray:
        tensor = self.transform(image).unsqueeze(0).to(self.device)
        with torch.inference_mode():
            logits = forward_logits(model, tensor)
            probabilities = torch.softmax(logits, dim=1)[0]
        if not torch.isfinite(probabilities).all():
            raise RuntimeError("Inference probabilities chứa NaN/Inf.")
        return probabilities.cpu().numpy()

    def recognize(self, frame_bgr: np.ndarray, force_fullframe: bool = False) -> RecognitionResult:
        if not isinstance(frame_bgr, np.ndarray) or frame_bgr.ndim != 3 or frame_bgr.shape[2] != 3:
            raise ValueError("Webcam frame phải là BGR ndarray [H,W,3].")
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        image = Image.fromarray(rgb, mode="RGB")
        detection = HandROIResult(False, 0, reason="forced_fullframe")
        detector_error: str | None = None
        if not force_fullframe:
            try:
                detection = self.detector.detect(image)
            except Exception as exc:
                detector_error = f"{type(exc).__name__}: {exc}"
                detection = HandROIResult(False, 0, reason="detector_error")
        if detection.detected and not force_fullframe:
            source, model_input, model = ROI_SOURCE, crop_hand_roi(image, detection), self.roi_model
            threshold = self.roi_threshold
            self.frames_since_hand_seen = 0
            bbox = (int(detection.x_min), int(detection.y_min), int(detection.x_max), int(detection.y_max))
        else:
            source, model_input, model = FALLBACK_SOURCE, image, self.fullframe_model
            threshold = self.fallback_threshold
            self.frames_since_hand_seen += 1
            bbox = None
        probabilities = self._infer_image(model_input, model)
        raw_index = int(probabilities.argmax())
        raw_gesture, raw_confidence = CLASS_NAMES[raw_index], float(probabilities[raw_index])
        gesture, confidence, _ = self.smoother.update(probabilities, source, threshold)
        action_hand_evidence = detection.detected or self.frames_since_hand_seen <= self.hand_grace_frames
        display_gesture = "No hand" if not action_hand_evidence else gesture
        return RecognitionResult(
            display_gesture, confidence, raw_gesture, raw_confidence, source, bool(detection.detected), bbox,
            tuple(float(value) for value in probabilities), self.frames_since_hand_seen,
            action_hand_evidence, detector_error,
        )
