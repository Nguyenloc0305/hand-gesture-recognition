"""P10 webcam inference: P8 ROI logits + 15 geometry, with P7 fallback."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from PIL import Image
import torch

from .fusion_model import GestureFeatureFusionModel
from .geometric_features import FEATURE_NAMES, extract_geometric_features
from .hand_roi import HandROIResult, crop_hand_roi
from .inference import FALLBACK_SOURCE, PredictionSmoother, RecognitionResult, _build_model, _load_checkpoint
from .model import forward_logits, get_device
from .preprocessing import get_eval_transform
from .utils import CLASS_NAMES, CLASS_TO_IDX, DEFAULT_IMAGE_SIZE


FUSION_SOURCE = "FUSION"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


class FusionGestureRecognizer:
    def __init__(
        self,
        fusion_checkpoint: str | Path = "models/p10/best_feature_fusion_model.pth",
        roi_checkpoint: str | Path = "models/p8/best_roi_model.pth",
        fullframe_checkpoint: str | Path = "models/p7/best_weighted_model.pth",
        scaler_path: str | Path = "outputs/p10/feature_scaler.json",
        fusion_threshold: float = 0.80,
        fallback_threshold: float = 0.85,
        smoothing_window: int = 7,
        hand_grace_frames: int = 5,
        device: torch.device | None = None,
    ) -> None:
        self.device = device or get_device()
        self.fusion_checkpoint_path = Path(fusion_checkpoint)
        self.roi_checkpoint_path = Path(roi_checkpoint)
        self.fullframe_checkpoint_path = Path(fullframe_checkpoint)
        if not self.fusion_checkpoint_path.is_file():
            raise FileNotFoundError(f"Missing P10 checkpoint: {self.fusion_checkpoint_path}")
        checkpoint = torch.load(self.fusion_checkpoint_path, map_location=self.device, weights_only=False)
        required = {
            "fusion_model_state_dict", "roi_checkpoint_sha256", "class_names", "class_to_idx",
            "feature_names", "feature_mean", "feature_std", "num_geometric_features",
            "fusion_input_dim", "fusion_hidden_dim", "test_used",
        }
        if missing := sorted(required - set(checkpoint)):
            raise RuntimeError(f"P10 checkpoint thiếu metadata: {missing}")
        expected = {
            "class_names": list(CLASS_NAMES), "class_to_idx": CLASS_TO_IDX,
            "feature_names": FEATURE_NAMES, "num_geometric_features": 15,
            "fusion_input_dim": 21, "fusion_hidden_dim": 64, "test_used": False,
        }
        for key, value in expected.items():
            if checkpoint[key] != value:
                raise RuntimeError(f"P10 checkpoint mismatch [{key}]: {checkpoint[key]} != {value}")
        if _sha256(self.roi_checkpoint_path) != checkpoint["roi_checkpoint_sha256"]:
            raise RuntimeError("P8 checkpoint SHA256 không khớp P10 checkpoint.")
        scaler = json.loads(Path(scaler_path).read_text(encoding="utf-8"))
        if scaler.get("feature_names") != FEATURE_NAMES or scaler.get("fit_split") != "train" or scaler.get("test_used") is not False:
            raise RuntimeError("feature_scaler.json metadata mismatch.")
        for key in ("mean", "std"):
            if len(scaler.get(key, [])) != 15:
                raise RuntimeError(f"feature_scaler.json {key} phải có 15 phần tử.")
        self.feature_mean = np.asarray(checkpoint["feature_mean"], dtype=np.float32)
        self.feature_std = np.asarray(checkpoint["feature_std"], dtype=np.float32)
        self.scaler_epsilon = float(checkpoint.get("feature_scaler_epsilon", 1e-6))
        if not np.allclose(self.feature_mean, np.asarray(scaler["mean"], dtype=np.float32)) or not np.allclose(self.feature_std, np.asarray(scaler["std"], dtype=np.float32)):
            raise RuntimeError("Scaler trong P10 checkpoint không khớp feature_scaler.json.")

        roi_metadata = _load_checkpoint(self.roi_checkpoint_path, self.device)
        full_metadata = _load_checkpoint(self.fullframe_checkpoint_path, self.device)
        if not roi_metadata.get("roi_enabled") or roi_metadata["class_to_idx"] != full_metadata["class_to_idx"]:
            raise RuntimeError("P8/P7 checkpoint compatibility failed.")
        self.roi_model = _build_model(roi_metadata, self.device)
        self.fullframe_model = _build_model(full_metadata, self.device)
        for model in (self.roi_model, self.fullframe_model):
            model.eval()
            for parameter in model.parameters(): parameter.requires_grad = False
        self.fusion_model = GestureFeatureFusionModel().to(self.device)
        self.fusion_model.load_state_dict(checkpoint["fusion_model_state_dict"], strict=True)
        self.fusion_model.eval()
        self.transform = get_eval_transform(DEFAULT_IMAGE_SIZE)
        self.hands = mp.solutions.hands.Hands(
            static_image_mode=False, max_num_hands=1,
            min_detection_confidence=0.50, min_tracking_confidence=0.50,
        )
        self.fusion_threshold = float(fusion_threshold)
        self.fallback_threshold = float(fallback_threshold)
        self.hand_grace_frames = int(hand_grace_frames)
        self.frames_since_hand_seen = self.hand_grace_frames + 1
        self.smoother = PredictionSmoother(smoothing_window)
        self._sanity_check()

    def _sanity_check(self) -> None:
        image = torch.zeros(1, 3, 224, 224, device=self.device)
        geometry = torch.zeros(1, 15, device=self.device)
        with torch.inference_mode():
            roi_logits = forward_logits(self.roi_model, image)
            fallback_logits = forward_logits(self.fullframe_model, image)
            fusion_logits = self.fusion_model(roi_logits, geometry)
        for name, value in (("P8", roi_logits), ("P7", fallback_logits), ("P10", fusion_logits)):
            if tuple(value.shape) != (1, 6) or not torch.isfinite(value).all():
                raise RuntimeError(f"{name} dummy forward failed.")

    def reset(self) -> None:
        self.smoother.reset(); self.frames_since_hand_seen = self.hand_grace_frames + 1

    def close(self) -> None:
        self.hands.close()

    def _detect(self, rgb: np.ndarray) -> tuple[HandROIResult, object | None]:
        result = self.hands.process(rgb)
        hands = list(result.multi_hand_landmarks or [])
        if not hands:
            return HandROIResult(False, 0, reason="no_hand_detected"), None
        landmarks = hands[0]
        height, width = rgb.shape[:2]
        xs = np.asarray([float(point.x) * width for point in landmarks.landmark])
        ys = np.asarray([float(point.y) * height for point in landmarks.landmark])
        raw_width, raw_height = float(xs.max() - xs.min()), float(ys.max() - ys.min())
        x_min = max(0, min(width, int(np.floor(xs.min() - raw_width * 0.20))))
        y_min = max(0, min(height, int(np.floor(ys.min() - raw_height * 0.20))))
        x_max = max(0, min(width, int(np.ceil(xs.max() + raw_width * 0.20))))
        y_max = max(0, min(height, int(np.ceil(ys.max() + raw_height * 0.20))))
        if x_max <= x_min or y_max <= y_min:
            return HandROIResult(False, 1, reason="invalid_roi"), None
        detection = HandROIResult(
            True, 1, x_min, y_min, x_max, y_max, x_max-x_min, y_max-y_min,
            float(((x_max-x_min)*(y_max-y_min))/(width*height)), None, "",
        )
        return detection, landmarks

    def _model_logits(self, image: Image.Image, model: torch.nn.Module) -> torch.Tensor:
        tensor = self.transform(image).unsqueeze(0).to(self.device)
        with torch.inference_mode(): return forward_logits(model, tensor)

    def recognize(self, frame_bgr: np.ndarray) -> RecognitionResult:
        if not isinstance(frame_bgr, np.ndarray) or frame_bgr.ndim != 3 or frame_bgr.shape[2] != 3:
            raise ValueError("Webcam frame phải là BGR ndarray [H,W,3].")
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        image = Image.fromarray(rgb, mode="RGB")
        detector_error: str | None = None
        try:
            detection, landmarks = self._detect(rgb)
        except Exception as exc:
            detector_error = f"{type(exc).__name__}: {exc}"
            detection, landmarks = HandROIResult(False, 0, reason="detector_error"), None
        if detection.detected and landmarks is not None:
            roi_logits = self._model_logits(crop_hand_roi(image, detection), self.roi_model)
            raw_geometry = extract_geometric_features(landmarks)
            geometry = (raw_geometry - self.feature_mean) / (self.feature_std + self.scaler_epsilon)
            geometry_tensor = torch.from_numpy(geometry).unsqueeze(0).to(self.device)
            with torch.inference_mode(): logits = self.fusion_model(roi_logits, geometry_tensor)
            source, threshold = FUSION_SOURCE, self.fusion_threshold
            self.frames_since_hand_seen = 0
            bbox = (int(detection.x_min), int(detection.y_min), int(detection.x_max), int(detection.y_max))
        else:
            logits = self._model_logits(image, self.fullframe_model)
            source, threshold = FALLBACK_SOURCE, self.fallback_threshold
            self.frames_since_hand_seen += 1; bbox = None
        probabilities = torch.softmax(logits, dim=1)[0].cpu().numpy()
        raw_index = int(probabilities.argmax())
        gesture, confidence, _ = self.smoother.update(probabilities, source, threshold)
        action_hand_evidence = detection.detected or self.frames_since_hand_seen <= self.hand_grace_frames
        display = gesture if action_hand_evidence else "No hand"
        return RecognitionResult(
            display, confidence, CLASS_NAMES[raw_index], float(probabilities[raw_index]), source,
            bool(detection.detected), bbox, tuple(map(float, probabilities)), self.frames_since_hand_seen,
            action_hand_evidence, detector_error,
        )

