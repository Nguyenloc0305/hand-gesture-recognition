"""Reload P8 + P10 + scaler and run one full detected validation sample."""

from __future__ import annotations

import json
from pathlib import Path

import mediapipe as mp
import numpy as np
import pandas as pd
from PIL import Image
import torch

from src.fusion_model import GestureFeatureFusionModel
from src.geometric_features import CSV_FEATURE_NAMES, FEATURE_NAMES, extract_geometric_features
from src.inference import _build_model, _load_checkpoint
from src.model import forward_logits
from src.preprocessing import get_eval_transform


def main() -> int:
    device = torch.device("cpu")
    roi_meta = _load_checkpoint(Path("models/p8/best_roi_model.pth"), device)
    roi_model = _build_model(roi_meta, device).eval()
    checkpoint = torch.load("models/p10/best_feature_fusion_model.pth", map_location=device, weights_only=False)
    scaler = json.loads(Path("outputs/p10/feature_scaler.json").read_text(encoding="utf-8"))
    assert checkpoint["feature_names"] == scaler["feature_names"] == FEATURE_NAMES
    assert len(scaler["mean"]) == len(scaler["std"]) == 15 and scaler["fit_split"] == "train"
    fusion = GestureFeatureFusionModel().to(device)
    fusion.load_state_dict(checkpoint["fusion_model_state_dict"], strict=True); fusion.eval()

    manifest = pd.read_csv("outputs/p8/roi_manifest.csv")
    row = manifest[(manifest.split == "val") & manifest.detected.astype(bool)].iloc[0]
    saved = pd.read_csv("outputs/p10/geometric_features.csv").set_index("filepath").loc[row.filepath]
    with Image.open(Path(row.filepath)) as source:
        image = source.convert("RGB")
        rgb = np.asarray(image)
        roi = image.crop(tuple(int(row[key]) for key in ("x_min", "y_min", "x_max", "y_max")))
    with mp.solutions.hands.Hands(static_image_mode=True, max_num_hands=1, min_detection_confidence=0.50) as hands:
        result = hands.process(rgb); landmark_lists = list(result.multi_hand_landmarks or [])
    assert landmark_lists and len(landmark_lists[0].landmark) == 21
    raw_geometry = extract_geometric_features(landmark_lists[0])
    assert np.allclose(raw_geometry, saved[CSV_FEATURE_NAMES].to_numpy(dtype=np.float32), atol=1e-5)
    mean = np.asarray(scaler["mean"], dtype=np.float32); std = np.asarray(scaler["std"], dtype=np.float32)
    geometry = torch.from_numpy((raw_geometry-mean)/(std+float(scaler["epsilon"]))).unsqueeze(0)
    image_tensor = get_eval_transform(224)(roi).unsqueeze(0)
    with torch.inference_mode():
        roi_logits = forward_logits(roi_model, image_tensor)
        fusion_logits = fusion(roi_logits, geometry)
    assert tuple(roi_logits.shape) == (1, 6) and tuple(fusion_logits.shape) == (1, 6)
    assert torch.isfinite(fusion_logits).all()
    print(f"test_p10_checkpoint_reload: PASS ({row.filepath})")
    return 0


if __name__ == "__main__": raise SystemExit(main())

