"""P14 fixed-order pool containing the frozen P10 OLD15 and P12 NEW15 features."""

from __future__ import annotations

import numpy as np

from .geometric_features import FEATURE_NAMES, extract_geometric_features
from .geometric_features_v2 import FEATURE_NAMES_V2, extract_geometric_features_v2


OLD_FEATURE_NAMES = [f"old_{name}" for name in FEATURE_NAMES]
NEW_FEATURE_NAMES = [f"new_{name}" for name in FEATURE_NAMES_V2]
FEATURE_POOL_NAMES = OLD_FEATURE_NAMES + NEW_FEATURE_NAMES


def extract_feature_pool(landmarks: object) -> np.ndarray:
    old = np.asarray(extract_geometric_features(landmarks), dtype=np.float32)
    new = np.asarray(extract_geometric_features_v2(landmarks), dtype=np.float32)
    if old.shape != (15,) or new.shape != (15,):
        raise RuntimeError(f"Invalid component shape: old={old.shape}, new={new.shape}.")
    pool = np.concatenate((old, new)).astype(np.float32, copy=False)
    if pool.shape != (30,) or not np.isfinite(pool).all():
        raise ValueError("Feature pool must be finite float32 with shape (30,).")
    return pool
