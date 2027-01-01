"""Static P14 acceptance checks. Never opens a webcam and never reads test rows."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image
import torch

from src.fusion_inference_auto15 import Auto15FusionRecognizer
from src.geometric_features_pool import FEATURE_POOL_NAMES, extract_feature_pool
from src.hand_roi import crop_hand_roi


OUT = Path("outputs/p14")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    protected = json.loads((OUT / "pre_p14_protected_hashes.json").read_text(encoding="utf-8"))["files"]
    actual = {name: sha256(Path(name)) for name in protected}
    hashes_ok = actual == protected
    if not hashes_ok: raise RuntimeError("A protected P10/P12/P13/demo file changed.")
    checkpoint = torch.load("models/p14/best_feature_fusion_auto15_model.pth", map_location="cpu", weights_only=False)
    if checkpoint["test_used"] or checkpoint["p13_used_for_training"] or not checkpoint["roi_cnn_frozen"]:
        raise RuntimeError("Checkpoint policy metadata failed.")
    recognizer = Auto15FusionRecognizer(device=torch.device("cpu"))
    manifest = pd.read_csv("outputs/p8/roi_manifest.csv")
    rows = manifest[manifest.split.eq("val") & manifest.detected.astype(bool)]
    checked_path, output_shape = None, None
    try:
        for record in rows.itertuples(index=False):
            bgr = cv2.imread(str(record.filepath))
            if bgr is None: continue
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB); detection, landmarks = recognizer._detect(rgb)
            if not detection.detected or landmarks is None: continue
            pool = extract_feature_pool(landmarks)
            geometry = recognizer.selected_geometry(landmarks)
            roi_logits = recognizer._logits(crop_hand_roi(Image.fromarray(rgb, mode="RGB"), detection), recognizer.roi_model)
            with torch.inference_mode(): output = recognizer.fusion_model(roi_logits, geometry)
            if pool.shape != (30,) or geometry.shape != (1, 15) or output.shape != (1, 6):
                raise RuntimeError("Detected validation end-to-end shape check failed.")
            if not np.isfinite(pool).all() or not torch.isfinite(output).all():
                raise RuntimeError("Detected validation end-to-end finite check failed.")
            checked_path, output_shape = str(record.filepath), list(output.shape); break
    finally: recognizer.close()
    if checked_path is None: raise RuntimeError("Could not replay any detected validation sample.")
    result = {"status": "PASS", "static_only": True, "webcam_opened": False,
              "detected_validation_sample": checked_path, "output_shape": output_shape,
              "pool_shape": [30], "selected_shape": [1, 15], "protected_hashes_unchanged": hashes_ok,
              "p10_protected": True, "p12_protected": True, "p13_protected": True,
              "test_used": False, "p13_used_for_selection": False, "roi_cnn_frozen": True,
              "actual_hashes": actual}
    (OUT / "p14_validation_result.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"P14 checkpoint reload end-to-end: PASS ({checked_path} -> {output_shape})")
    print("Protected hashes unchanged: PASS")
    return 0


if __name__ == "__main__": raise SystemExit(main())
