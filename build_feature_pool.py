"""Build P14 OLD15+NEW15 pool and fit its scaler on TRAIN only."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.geometric_features import CSV_FEATURE_NAMES
from src.geometric_features_v2 import CSV_FEATURE_NAMES_V2
from src.geometric_features_pool import FEATURE_POOL_NAMES, OLD_FEATURE_NAMES, NEW_FEATURE_NAMES


OUT = Path("outputs/p14")
EPSILON = 1e-6


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    old = pd.read_csv("outputs/p10/geometric_features.csv")
    new = pd.read_csv("outputs/p12/geometric_features_v2.csv")
    keys = ["filepath", "class_name", "split", "original_group"]
    manifest = pd.read_csv("outputs/p8/roi_manifest.csv")
    detected = manifest[manifest.detected.astype(bool)].reset_index(drop=True)
    if set(detected.split.astype(str)) != {"train", "val"}:
        raise RuntimeError("Frozen P8 manifest contains a split other than train/val.")
    if list(old.filepath.astype(str)) != list(new.filepath.astype(str)) or list(old.filepath.astype(str)) != list(detected.filepath.astype(str)):
        raise RuntimeError("P10, P12 and P8 detected sample ordering differs.")
    for key in keys[1:]:
        if not old[key].astype(str).equals(new[key].astype(str)) or not old[key].astype(str).equals(detected[key].astype(str)):
            raise RuntimeError(f"Metadata mismatch for {key}.")
    old_values = old[CSV_FEATURE_NAMES].to_numpy(np.float32)
    new_values = new[CSV_FEATURE_NAMES_V2].to_numpy(np.float32)
    values = np.concatenate((old_values, new_values), axis=1)
    if values.shape != (len(detected), 30) or not np.isfinite(values).all():
        raise RuntimeError("Invalid 30-feature pool.")
    pool = detected[keys].copy()
    for index, name in enumerate(FEATURE_POOL_NAMES):
        pool[name] = values[:, index]
    pool.to_csv(OUT / "feature_pool_30.csv", index=False, encoding="utf-8-sig")

    train = pool[pool.split.eq("train")]
    train_values = train[FEATURE_POOL_NAMES].to_numpy(np.float64)
    mean, std = train_values.mean(0), train_values.std(0, ddof=0)
    scaler = {"feature_names": FEATURE_POOL_NAMES, "mean": mean.tolist(), "std": std.tolist(),
              "epsilon": EPSILON, "fit_split": "train", "fit_support": int(len(train)),
              "validation_used": False, "test_used": False, "p13_used": False}
    (OUT / "feature_pool_scaler_30.json").write_text(json.dumps(scaler, indent=2) + "\n", encoding="utf-8")
    quality = pd.DataFrame({"feature": FEATURE_POOL_NAMES, "variance": train_values.var(0),
                            "missing_count": np.isnan(train_values).sum(0),
                            "finite_count": np.isfinite(train_values).sum(0),
                            "near_zero_variance": train_values.var(0) < 1e-12})
    quality.to_csv(OUT / "feature_quality_30.csv", index=False, encoding="utf-8-sig")
    if quality.near_zero_variance.any() or (quality.finite_count != len(train)).any():
        raise RuntimeError("Pool contains unusable TRAIN features.")
    standardized = (train_values - mean) / (std + EPSILON)
    pd.DataFrame(np.corrcoef(standardized, rowvar=False), index=FEATURE_POOL_NAMES,
                 columns=FEATURE_POOL_NAMES).to_csv(OUT / "feature_pool_correlation.csv", encoding="utf-8-sig")
    print(f"P14 pool built: {len(pool)} detected rows; train={len(train)}; val={len(pool)-len(train)}")
    print(f"OLD={len(OLD_FEATURE_NAMES)} NEW={len(NEW_FEATURE_NAMES)} TOTAL={len(FEATURE_POOL_NAMES)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
