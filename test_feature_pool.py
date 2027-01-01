from __future__ import annotations

import numpy as np

from src.geometric_features_pool import FEATURE_POOL_NAMES, OLD_FEATURE_NAMES, NEW_FEATURE_NAMES, extract_feature_pool


def main() -> int:
    landmarks = np.asarray([[.1 + .03 * (i % 5), .1 + .04 * (i // 5)] for i in range(21)], dtype=np.float32)
    result = extract_feature_pool(landmarks)
    assert len(OLD_FEATURE_NAMES) == 15 and len(NEW_FEATURE_NAMES) == 15
    assert FEATURE_POOL_NAMES == OLD_FEATURE_NAMES + NEW_FEATURE_NAMES
    assert result.shape == (30,) and result.dtype == np.float32 and np.isfinite(result).all()
    print("test_feature_pool: PASS")
    return 0


if __name__ == "__main__": raise SystemExit(main())
