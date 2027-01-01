"""P14 AUTO15 webcam inference with frozen P8 ROI and P7 fallback models."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from PIL import Image
import torch

from .fusion_model_auto15 import GestureFeatureFusionAuto15
from .geometric_features_pool import FEATURE_POOL_NAMES, extract_feature_pool
from .hand_roi import HandROIResult, crop_hand_roi
from .inference import FALLBACK_SOURCE, PredictionSmoother, RecognitionResult, _build_model, _load_checkpoint
from .model import forward_logits, get_device
from .preprocessing import get_eval_transform
from .utils import CLASS_NAMES, CLASS_TO_IDX, DEFAULT_IMAGE_SIZE


AUTO15_SOURCE = "AUTO15"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class Auto15FusionRecognizer:
    def __init__(self, fusion_checkpoint="models/p14/best_feature_fusion_auto15_model.pth",
                 roi_checkpoint="models/p8/best_roi_model.pth", fallback_checkpoint="models/p7/best_weighted_model.pth",
                 scaler_path="outputs/p14/feature_pool_scaler_30.json",
                 selection_path="outputs/p14/selected_features_15.json", fusion_threshold=.80,
                 fallback_threshold=.85, smoothing_window=7, hand_grace_frames=5, device=None) -> None:
        self.device = device or get_device(); self.roi_checkpoint_path = Path(roi_checkpoint)
        checkpoint = torch.load(fusion_checkpoint, map_location=self.device, weights_only=False)
        selected = json.loads(Path(selection_path).read_text(encoding="utf-8"))
        scaler = json.loads(Path(scaler_path).read_text(encoding="utf-8"))
        if checkpoint.get("fusion_version") != "auto15" or checkpoint.get("pool_size") != 30 or checkpoint.get("selected_count") != 15:
            raise RuntimeError("P14 checkpoint identity mismatch.")
        if checkpoint.get("class_names") != list(CLASS_NAMES) or checkpoint.get("class_to_idx") != CLASS_TO_IDX:
            raise RuntimeError("P14 class mapping mismatch.")
        if checkpoint.get("pool_feature_names") != FEATURE_POOL_NAMES or scaler.get("feature_names") != FEATURE_POOL_NAMES:
            raise RuntimeError("P14 pool ordering mismatch.")
        self.indices = np.asarray(selected["selected_indices_in_pool30"], dtype=np.int64)
        if len(self.indices) != 15 or len(set(self.indices.tolist())) != 15 or checkpoint.get("selected_pool_indices") != self.indices.tolist():
            raise RuntimeError("P14 selection mapping mismatch.")
        if checkpoint.get("selected_feature_names") != [FEATURE_POOL_NAMES[i] for i in self.indices]:
            raise RuntimeError("P14 selected names mismatch.")
        self.mean, self.std = np.asarray(scaler["mean"], np.float32), np.asarray(scaler["std"], np.float32)
        self.epsilon = float(scaler["epsilon"])
        if self.mean.shape != (30,) or self.std.shape != (30,) or scaler.get("fit_split") != "train":
            raise RuntimeError("P14 scaler mismatch.")
        if checkpoint.get("roi_checkpoint_sha256") != sha256(self.roi_checkpoint_path):
            raise RuntimeError("P14/P8 checkpoint SHA256 mismatch.")
        roi_meta = _load_checkpoint(self.roi_checkpoint_path, self.device)
        fallback_meta = _load_checkpoint(Path(fallback_checkpoint), self.device)
        if not roi_meta.get("roi_enabled") or roi_meta["class_to_idx"] != fallback_meta["class_to_idx"]:
            raise RuntimeError("P8/P7 compatibility failed.")
        self.roi_model = _build_model(roi_meta, self.device); self.fallback_model = _build_model(fallback_meta, self.device)
        for model in (self.roi_model, self.fallback_model):
            model.eval()
            for parameter in model.parameters(): parameter.requires_grad = False
        self.fusion_model = GestureFeatureFusionAuto15().to(self.device)
        self.fusion_model.load_state_dict(checkpoint["fusion_model_state_dict"], strict=True); self.fusion_model.eval()
        self.transform = get_eval_transform(DEFAULT_IMAGE_SIZE)
        self.hands = mp.solutions.hands.Hands(static_image_mode=False, max_num_hands=1,
                                              min_detection_confidence=.50, min_tracking_confidence=.50)
        self.fusion_threshold, self.fallback_threshold = float(fusion_threshold), float(fallback_threshold)
        self.hand_grace_frames = int(hand_grace_frames); self.frames_since_hand = self.hand_grace_frames + 1
        self.smoother = PredictionSmoother(smoothing_window)
        self.old_count = int(selected["old_feature_count"]); self.new_count = int(selected["new_feature_count"])
        self._dummy()

    def _dummy(self) -> None:
        image = torch.zeros(1, 3, 224, 224, device=self.device); geometry = torch.zeros(1, 15, device=self.device)
        with torch.inference_mode():
            roi = forward_logits(self.roi_model, image); fallback = forward_logits(self.fallback_model, image)
            fusion = self.fusion_model(roi, geometry)
        for name, value in (("P8", roi), ("P7", fallback), ("P14", fusion)):
            if tuple(value.shape) != (1, 6) or not torch.isfinite(value).all(): raise RuntimeError(f"{name} dummy failed.")

    def close(self): self.hands.close()
    def reset(self): self.smoother.reset(); self.frames_since_hand = self.hand_grace_frames + 1

    def _detect(self, rgb):
        result = self.hands.process(rgb); hands = list(result.multi_hand_landmarks or [])
        if not hands: return HandROIResult(False, 0, reason="no_hand_detected"), None
        landmarks = hands[0]; height, width = rgb.shape[:2]
        xs = np.asarray([p.x * width for p in landmarks.landmark]); ys = np.asarray([p.y * height for p in landmarks.landmark])
        rw, rh = float(xs.max() - xs.min()), float(ys.max() - ys.min())
        x1, x2 = max(0, min(width, int(np.floor(xs.min() - .2 * rw)))), max(0, min(width, int(np.ceil(xs.max() + .2 * rw))))
        y1, y2 = max(0, min(height, int(np.floor(ys.min() - .2 * rh)))), max(0, min(height, int(np.ceil(ys.max() + .2 * rh))))
        if x2 <= x1 or y2 <= y1: return HandROIResult(False, 1, reason="invalid_roi"), None
        return HandROIResult(True, 1, x1, y1, x2, y2, x2-x1, y2-y1,
                             float((x2-x1)*(y2-y1)/(width*height)), None, ""), landmarks

    def _logits(self, image, model):
        tensor = self.transform(image).unsqueeze(0).to(self.device)
        with torch.inference_mode(): return forward_logits(model, tensor)

    def selected_geometry(self, landmarks: object) -> torch.Tensor:
        pool = extract_feature_pool(landmarks)
        standardized = (pool - self.mean) / (self.std + self.epsilon)
        return torch.from_numpy(standardized[self.indices].astype(np.float32)).unsqueeze(0).to(self.device)

    def recognize(self, frame_bgr):
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB); image = Image.fromarray(rgb, mode="RGB"); error = None
        try: detection, landmarks = self._detect(rgb)
        except Exception as exc: detection, landmarks, error = HandROIResult(False, 0, reason="detector_error"), None, f"{type(exc).__name__}: {exc}"
        if detection.detected and landmarks is not None:
            roi_logits = self._logits(crop_hand_roi(image, detection), self.roi_model)
            with torch.inference_mode(): logits = self.fusion_model(roi_logits, self.selected_geometry(landmarks))
            source, threshold, self.frames_since_hand = AUTO15_SOURCE, self.fusion_threshold, 0
            bbox = (int(detection.x_min), int(detection.y_min), int(detection.x_max), int(detection.y_max))
        else:
            logits = self._logits(image, self.fallback_model); source, threshold = FALLBACK_SOURCE, self.fallback_threshold
            self.frames_since_hand += 1; bbox = None
        probabilities = torch.softmax(logits, 1)[0].cpu().numpy(); index = int(probabilities.argmax())
        gesture, confidence, _ = self.smoother.update(probabilities, source, threshold)
        evidence = detection.detected or self.frames_since_hand <= self.hand_grace_frames
        return RecognitionResult(gesture if evidence else "No hand", confidence, CLASS_NAMES[index], float(probabilities[index]),
                                 source, bool(detection.detected), bbox, tuple(map(float, probabilities)),
                                 self.frames_since_hand, evidence, error)
