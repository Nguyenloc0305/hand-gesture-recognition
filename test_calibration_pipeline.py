"""Static P15 schema, grouping, fixed-feature and tensor-contract tests."""

from __future__ import annotations

from pathlib import Path
import json

import numpy as np
import pandas as pd
import torch

from src.calibrated_fusion_model import CalibratedFusionModel
from src.calibration_utils import MANIFEST_COLUMNS, temporal_split
from src.geometric_features_pool import FEATURE_POOL_NAMES
from src.utils import CLASS_NAMES


def main() -> int:
    assert len(MANIFEST_COLUMNS) == 16 + 42 + 30 and len(set(MANIFEST_COLUMNS)) == len(MANIFEST_COLUMNS)
    rows = []
    for name in CLASS_NAMES:
        for i in range(60): rows.append({"sample_id": f"{name}_{i:03d}", "session_id": "synthetic", "timestamp": i, "class_name": name})
    split = temporal_split(pd.DataFrame(rows), chunk_size=15, seed=42)
    assert set(split.cal_split) == {"train", "val"} and split.groupby("group_id").cal_split.nunique().max() == 1
    assert not split.sample_id.duplicated().any()
    selected = json.loads(Path("outputs/p14/selected_features_15.json").read_text(encoding="utf-8"))
    scaler = json.loads(Path("outputs/p14/feature_pool_scaler_30.json").read_text(encoding="utf-8"))
    assert len(selected["selected_indices_in_pool30"]) == 15 and scaler["feature_names"] == FEATURE_POOL_NAMES
    original = np.load("outputs/p14/cnn_logits_train.npz")
    assert original["cnn_logits"].shape[1] == 6 and original["geometry"].shape[1] == 15
    assert np.isfinite(original["cnn_logits"]).all() and np.isfinite(original["geometry"]).all()
    model = CalibratedFusionModel(); output = model(torch.from_numpy(original["cnn_logits"][:2].astype(np.float32)),
                                                   torch.from_numpy(original["geometry"][:2].astype(np.float32)))
    assert output.shape == (2, 6) and torch.isfinite(output).all()
    for script in ("train_calibrated_fusion.py", "prepare_live_calibration.py"):
        source = Path(script).read_text(encoding="utf-8").lower()
        assert "outputs/p11" not in source and "outputs/p13" not in source and "data_split.csv" not in source
    final = Path("models/p15/best_calibrated_fusion_model.pth")
    if final.is_file():
        checkpoint = torch.load(final, map_location="cpu", weights_only=False)
        assert not checkpoint["test_used"] and not checkpoint["P11_used"] and not checkpoint["P13_used"]
    for path in (Path("outputs/p15/calibration_train_inputs.npz"), Path("outputs/p15/calibration_val_inputs.npz")):
        if path.is_file():
            prepared = np.load(path, allow_pickle=False)
            assert all(prepared[key].dtype.kind != "O" for key in prepared.files)
    print("test_calibration_pipeline: PASS")
    return 0


if __name__ == "__main__": raise SystemExit(main())
