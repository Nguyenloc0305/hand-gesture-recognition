"""Unit tests không cần MediaPipe runtime cho 15 geometric features."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from src.geometric_features import extract_geometric_features


@dataclass
class Point:
    x: float
    y: float


def sample_hand() -> list[Point]:
    values = [
        (0.50, 0.90), (0.42, 0.78), (0.35, 0.66), (0.28, 0.55), (0.20, 0.45),
        (0.43, 0.68), (0.42, 0.52), (0.41, 0.36), (0.40, 0.20),
        (0.50, 0.65), (0.50, 0.47), (0.50, 0.30), (0.50, 0.13),
        (0.57, 0.68), (0.58, 0.52), (0.59, 0.37), (0.60, 0.23),
        (0.64, 0.72), (0.66, 0.58), (0.68, 0.45), (0.70, 0.33),
    ]
    return [Point(*value) for value in values]


def main() -> int:
    base = extract_geometric_features(sample_hand())
    assert base.shape == (15,) and base.dtype == np.float32
    assert np.isfinite(base).all()
    translated = extract_geometric_features([Point(p.x + 3.5, p.y - 2.25) for p in sample_hand()])
    scaled = extract_geometric_features([Point(p.x * 7.0, p.y * 7.0) for p in sample_hand()])
    assert np.allclose(base, translated, rtol=1e-4, atol=1e-5)
    # joint_angle dùng epsilon cố định trong mẫu số nên cho phép sai số xấp xỉ nhỏ.
    assert np.allclose(base, scaled, rtol=1e-3, atol=3e-3)
    assert np.all((base[5:10] >= 0.0) & (base[5:10] <= 1.0))
    print("test_geometric_features: PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
