"""Shared-detector, same-frame BEFORE/AFTER inference for P11."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import time

import cv2
import mediapipe as mp
import numpy as np
from PIL import Image
import torch

from .fusion_model import GestureFeatureFusionModel
from .geometric_features import FEATURE_NAMES, extract_geometric_features
from .hand_roi import HandROIResult, crop_hand_roi
from .inference import FALLBACK_SOURCE, ROI_SOURCE, PredictionSmoother, _build_model, _load_checkpoint
from .model import forward_logits, get_device
from .preprocessing import get_eval_transform
from .utils import CLASS_NAMES, CLASS_TO_IDX, DEFAULT_IMAGE_SIZE


FUSION_SOURCE = "FUSION"
GEOMETRY_FAILURE_SOURCE = "GEOMETRY_FAILURE_FALLBACK"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


@dataclass(frozen=True)
class BranchPrediction:
    source: str
    raw_pred: str
    raw_confidence: float
    final_pred: str
    final_confidence: float
    inference_ms: float


@dataclass(frozen=True)
class SameFramePrediction:
    hand_detected: bool
    bbox: tuple[int, int, int, int] | None
    before: BranchPrediction
    after: BranchPrediction
    detection_ms: float
    combined_loop_ms: float
    after_error: str | None = None


class _BranchState:
    """Independent temporal state; stable counter is tracked but does not alter visible P9 output."""

    def __init__(self, smoothing_window: int, stable_frames: int, hand_grace: int) -> None:
        self.smoother = PredictionSmoother(smoothing_window)
        self.stable_frames = int(stable_frames)
        self.hand_grace = int(hand_grace)
        self.frames_since_hand = self.hand_grace + 1
        self.previous_source: str | None = None
        self.stable_label: str | None = None
        self.stable_count = 0

    def reset(self) -> None:
        self.smoother.reset()
        self.frames_since_hand = self.hand_grace + 1
        self.previous_source = None
        self.stable_label = None
        self.stable_count = 0

    def update(self, probabilities: np.ndarray, source: str, threshold: float, hand_detected: bool) -> tuple[str, float]:
        if self.previous_source is not None and source != self.previous_source:
            self.stable_label = None; self.stable_count = 0
        self.previous_source = source
        self.frames_since_hand = 0 if hand_detected else self.frames_since_hand + 1
        gesture, confidence, _ = self.smoother.update(probabilities, source, threshold)
        visible = gesture if (hand_detected or self.frames_since_hand <= self.hand_grace) else "No hand"
        if visible == self.stable_label:
            self.stable_count += 1
        else:
            self.stable_label, self.stable_count = visible, 1
        return visible, confidence


class SameFrameEvaluator:
    """Loads P7/P8/P10 once and evaluates both systems from one shared detection."""

    def __init__(
        self,
        roi_checkpoint: str | Path = "models/p8/best_roi_model.pth",
        fallback_checkpoint: str | Path = "models/p7/best_weighted_model.pth",
        fusion_checkpoint: str | Path = "models/p10/best_feature_fusion_model.pth",
        scaler_path: str | Path = "outputs/p10/feature_scaler.json",
        primary_threshold: float = 0.80,
        fallback_threshold: float = 0.85,
        smoothing_window: int = 7,
        stable_frames: int = 5,
        hand_grace: int = 5,
        roi_padding: float = 0.20,
        detection_confidence: float = 0.50,
        tracking_confidence: float = 0.50,
        device: torch.device | None = None,
    ) -> None:
        self.device = device or get_device()
        self.roi_checkpoint_path = Path(roi_checkpoint)
        self.fallback_checkpoint_path = Path(fallback_checkpoint)
        self.fusion_checkpoint_path = Path(fusion_checkpoint)
        self.scaler_path = Path(scaler_path)
        self.primary_threshold = float(primary_threshold)
        self.fallback_threshold = float(fallback_threshold)
        self.roi_padding = float(roi_padding)
        self.detection_confidence = float(detection_confidence)
        self.tracking_confidence = float(tracking_confidence)

        roi_meta = _load_checkpoint(self.roi_checkpoint_path, self.device)
        fallback_meta = _load_checkpoint(self.fallback_checkpoint_path, self.device)
        if not roi_meta.get("roi_enabled"):
            raise RuntimeError("P8 checkpoint is not ROI-enabled.")
        for key, expected in (("class_names", list(CLASS_NAMES)), ("class_to_idx", CLASS_TO_IDX)):
            if roi_meta[key] != expected or fallback_meta[key] != expected:
                raise RuntimeError(f"P7/P8 class metadata mismatch: {key}")
        self.roi_model = _build_model(roi_meta, self.device)
        self.fallback_model = _build_model(fallback_meta, self.device)
        for model in (self.roi_model, self.fallback_model):
            model.eval()
            for parameter in model.parameters(): parameter.requires_grad = False

        if not self.fusion_checkpoint_path.is_file() or not self.scaler_path.is_file():
            raise FileNotFoundError("Missing P10 fusion checkpoint or feature scaler.")
        fusion_meta = torch.load(self.fusion_checkpoint_path, map_location=self.device, weights_only=False)
        scaler = json.loads(self.scaler_path.read_text(encoding="utf-8"))
        expected_fusion = {
            "class_names": list(CLASS_NAMES), "class_to_idx": CLASS_TO_IDX,
            "feature_names": FEATURE_NAMES, "num_geometric_features": 15,
            "fusion_input_dim": 21, "fusion_hidden_dim": 64, "test_used": False,
        }
        for key, expected in expected_fusion.items():
            if fusion_meta.get(key) != expected:
                raise RuntimeError(f"P10 checkpoint mismatch [{key}]")
        if sha256(self.roi_checkpoint_path) != fusion_meta.get("roi_checkpoint_sha256"):
            raise RuntimeError("P10 was not trained with the current P8 checkpoint SHA256.")
        if scaler.get("feature_names") != FEATURE_NAMES or scaler.get("fit_split") != "train" or scaler.get("test_used") is not False:
            raise RuntimeError("Train-only feature scaler metadata mismatch.")
        self.feature_mean = np.asarray(scaler.get("mean"), dtype=np.float32)
        self.feature_std = np.asarray(scaler.get("std"), dtype=np.float32)
        self.scaler_epsilon = float(scaler.get("epsilon", 1e-6))
        if self.feature_mean.shape != (15,) or self.feature_std.shape != (15,):
            raise RuntimeError("Feature scaler must contain exactly 15 means/stds.")
        if not np.allclose(self.feature_mean, np.asarray(fusion_meta["feature_mean"], dtype=np.float32)) or not np.allclose(self.feature_std, np.asarray(fusion_meta["feature_std"], dtype=np.float32)):
            raise RuntimeError("Checkpoint/scaler numeric mismatch.")
        self.fusion_model = GestureFeatureFusionModel().to(self.device)
        self.fusion_model.load_state_dict(fusion_meta["fusion_model_state_dict"], strict=True)
        self.fusion_model.eval()
        self.transform = get_eval_transform(DEFAULT_IMAGE_SIZE)
        self.before_state = _BranchState(smoothing_window, stable_frames, hand_grace)
        self.after_state = _BranchState(smoothing_window, stable_frames, hand_grace)
        self.hands = mp.solutions.hands.Hands(
            static_image_mode=False, max_num_hands=1,
            min_detection_confidence=self.detection_confidence,
            min_tracking_confidence=self.tracking_confidence,
        )
        self._dummy_forward()

    def _dummy_forward(self) -> None:
        image = torch.zeros(1, 3, 224, 224, device=self.device)
        geometry = torch.zeros(1, 15, device=self.device)
        with torch.inference_mode():
            roi_logits = forward_logits(self.roi_model, image)
            fallback_logits = forward_logits(self.fallback_model, image)
            fusion_logits = self.fusion_model(roi_logits, geometry)
        for name, logits in (("P8", roi_logits), ("P7", fallback_logits), ("P10", fusion_logits)):
            if tuple(logits.shape) != (1, 6) or not torch.isfinite(logits).all():
                raise RuntimeError(f"{name} dummy forward failed.")

    def close(self) -> None:
        self.hands.close()

    def reset_states(self) -> None:
        self.before_state.reset(); self.after_state.reset()

    def _shared_detection(self, rgb: np.ndarray) -> tuple[HandROIResult, object | None]:
        result = self.hands.process(rgb)
        landmark_lists = list(result.multi_hand_landmarks or [])
        if not landmark_lists:
            return HandROIResult(False, 0, reason="no_hand_detected"), None
        landmarks = landmark_lists[0]
        height, width = rgb.shape[:2]
        xs = np.asarray([float(point.x) * width for point in landmarks.landmark])
        ys = np.asarray([float(point.y) * height for point in landmarks.landmark])
        raw_width, raw_height = float(xs.max()-xs.min()), float(ys.max()-ys.min())
        x1 = max(0, min(width, int(np.floor(xs.min()-raw_width*self.roi_padding))))
        y1 = max(0, min(height, int(np.floor(ys.min()-raw_height*self.roi_padding))))
        x2 = max(0, min(width, int(np.ceil(xs.max()+raw_width*self.roi_padding))))
        y2 = max(0, min(height, int(np.ceil(ys.max()+raw_height*self.roi_padding))))
        if x2 <= x1 or y2 <= y1:
            return HandROIResult(False, 1, reason="invalid_roi"), None
        detection = HandROIResult(
            True, 1, x1, y1, x2, y2, x2-x1, y2-y1,
            float(((x2-x1)*(y2-y1))/(width*height)), None, "",
        )
        return detection, landmarks

    def _image_logits(self, image: Image.Image, model: torch.nn.Module) -> torch.Tensor:
        tensor = self.transform(image).unsqueeze(0).to(self.device)
        with torch.inference_mode(): return forward_logits(model, tensor)

    @staticmethod
    def _raw(probabilities: np.ndarray) -> tuple[str, float]:
        index = int(probabilities.argmax())
        return CLASS_NAMES[index], float(probabilities[index])

    def infer(self, frame_bgr: np.ndarray) -> SameFramePrediction:
        loop_start = time.perf_counter()
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        image = Image.fromarray(rgb, mode="RGB")
        detection_start = time.perf_counter()
        detection, landmarks = self._shared_detection(rgb)
        detection_ms = 1000.0 * (time.perf_counter()-detection_start)
        bbox = None
        if detection.detected and landmarks is not None:
            bbox = (int(detection.x_min), int(detection.y_min), int(detection.x_max), int(detection.y_max))
            model_start = time.perf_counter()
            common_logits = self._image_logits(crop_hand_roi(image, detection), self.roi_model)
            common_model_ms = 1000.0 * (time.perf_counter()-model_start)
            before_probabilities = torch.softmax(common_logits, dim=1)[0].cpu().numpy()
            before_source, before_threshold = ROI_SOURCE, self.primary_threshold
        else:
            model_start = time.perf_counter()
            common_logits = self._image_logits(image, self.fallback_model)
            common_model_ms = 1000.0 * (time.perf_counter()-model_start)
            before_probabilities = torch.softmax(common_logits, dim=1)[0].cpu().numpy()
            before_source, before_threshold = FALLBACK_SOURCE, self.fallback_threshold

        state_start = time.perf_counter()
        before_final, before_final_conf = self.before_state.update(
            before_probabilities, before_source, before_threshold, detection.detected,
        )
        before_state_ms = 1000.0 * (time.perf_counter()-state_start)
        before_raw, before_raw_conf = self._raw(before_probabilities)
        before_ms = detection_ms + common_model_ms + before_state_ms

        after_error: str | None = None
        after_start = time.perf_counter()
        if detection.detected and landmarks is not None:
            try:
                raw_geometry = extract_geometric_features(landmarks)
                geometry = (raw_geometry-self.feature_mean)/(self.feature_std+self.scaler_epsilon)
                geometry_tensor = torch.from_numpy(geometry).unsqueeze(0).to(self.device)
                with torch.inference_mode(): after_logits = self.fusion_model(common_logits, geometry_tensor)
                after_probabilities = torch.softmax(after_logits, dim=1)[0].cpu().numpy()
                after_source, after_threshold = FUSION_SOURCE, self.primary_threshold
            except Exception as exc:
                after_error = f"{type(exc).__name__}: {exc}"
                fallback_logits = self._image_logits(image, self.fallback_model)
                after_probabilities = torch.softmax(fallback_logits, dim=1)[0].cpu().numpy()
                after_source, after_threshold = GEOMETRY_FAILURE_SOURCE, self.fallback_threshold
        else:
            after_probabilities = before_probabilities.copy()
            after_source, after_threshold = FALLBACK_SOURCE, self.fallback_threshold
        after_final, after_final_conf = self.after_state.update(
            after_probabilities, after_source, after_threshold, detection.detected,
        )
        after_extra_ms = 1000.0 * (time.perf_counter()-after_start)
        after_raw, after_raw_conf = self._raw(after_probabilities)
        # Logical per-system cost includes the shared detector and P8/P7 forward for both systems.
        after_ms = detection_ms + common_model_ms + after_extra_ms
        combined_ms = 1000.0 * (time.perf_counter()-loop_start)
        return SameFramePrediction(
            bool(detection.detected), bbox,
            BranchPrediction(before_source, before_raw, before_raw_conf, before_final, before_final_conf, before_ms),
            BranchPrediction(after_source, after_raw, after_raw_conf, after_final, after_final_conf, after_ms),
            detection_ms, combined_ms, after_error,
        )
