from __future__ import annotations

import json
from pathlib import Path

from src.geometric_features_pool import FEATURE_POOL_NAMES


def main() -> int:
    out = Path("outputs/p14")
    selected = json.loads((out / "selected_features_15.json").read_text(encoding="utf-8"))
    scaler = json.loads((out / "feature_pool_scaler_30.json").read_text(encoding="utf-8"))
    names, indices = selected["selected_feature_names"], selected["selected_indices_in_pool30"]
    assert len(names) == len(indices) == 15 and len(set(indices)) == 15
    assert all(0 <= i < 30 for i in indices) and names == [FEATURE_POOL_NAMES[i] for i in indices]
    assert scaler["feature_names"] == FEATURE_POOL_NAMES and len(scaler["mean"]) == len(scaler["std"]) == 30
    assert scaler["fit_split"] == "train" and not scaler["validation_used"] and not scaler["test_used"] and not scaler["p13_used"]
    assert not selected["validation_used_for_selection"] and not selected["test_used"] and not selected["p13_used_for_selection"]
    print("test_feature_selection: PASS")
    return 0


if __name__ == "__main__": raise SystemExit(main())
