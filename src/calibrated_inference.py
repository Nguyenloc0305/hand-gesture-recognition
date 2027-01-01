"""P15 calibrated runtime, preserving the P14 scaler and selected feature indices."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import hashlib

import torch

from .calibrated_fusion_model import CalibratedFusionModel
from .fusion_inference_auto15 import Auto15FusionRecognizer
from .utils import CLASS_NAMES, CLASS_TO_IDX


CALIBRATED_SOURCE = "CALIBRATED_FUSION"


class CalibratedFusionRecognizer(Auto15FusionRecognizer):
    def __init__(self, calibrated_checkpoint="models/p15/best_calibrated_fusion_model.pth", **kwargs):
        super().__init__(**kwargs)
        checkpoint = torch.load(calibrated_checkpoint, map_location=self.device, weights_only=False)
        if checkpoint.get("model_version") != "p15_calibrated" or checkpoint.get("class_names") != list(CLASS_NAMES) or checkpoint.get("class_to_idx") != CLASS_TO_IDX:
            raise RuntimeError("P15 checkpoint identity/mapping mismatch.")
        p14_hash = hashlib.sha256(Path("models/p14/best_feature_fusion_auto15_model.pth").read_bytes()).hexdigest()
        if checkpoint.get("p14_checkpoint_sha256") != p14_hash or checkpoint.get("selected_indices") != self.indices.tolist():
            raise RuntimeError("P15/P14 fixed-feature provenance mismatch.")
        if checkpoint.get("test_used") or checkpoint.get("P11_used") or checkpoint.get("P13_used") or not checkpoint.get("roi_cnn_frozen"):
            raise RuntimeError("P15 policy metadata mismatch.")
        self.fusion_model = CalibratedFusionModel().to(self.device)
        self.fusion_model.load_state_dict(checkpoint["fusion_model_state_dict"], strict=True); self.fusion_model.eval(); self._dummy()
        self.initialization = checkpoint["initialization"]

    def recognize(self, frame_bgr):
        result = super().recognize(frame_bgr)
        return replace(result, source=CALIBRATED_SOURCE if result.source == "AUTO15" else result.source)
