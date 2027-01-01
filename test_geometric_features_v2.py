"""P12 V2 feature invariance, range and degenerate-geometry tests."""

from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np

from src.geometric_features_v2 import extract_geometric_features_v2


@dataclass
class Point:
    x: float
    y: float


def hand() -> list[Point]:
    values = [
        (0.50,0.90),(0.42,0.78),(0.35,0.66),(0.28,0.55),(0.20,0.45),
        (0.43,0.68),(0.42,0.52),(0.41,0.36),(0.40,0.20),
        (0.50,0.65),(0.50,0.47),(0.50,0.30),(0.50,0.13),
        (0.57,0.68),(0.58,0.52),(0.59,0.37),(0.60,0.23),
        (0.64,0.72),(0.66,0.58),(0.68,0.45),(0.70,0.33),
    ]
    return [Point(*value) for value in values]


def rotate(points: list[Point], degrees: float) -> list[Point]:
    origin = points[0]; angle = math.radians(degrees); cosine, sine = math.cos(angle), math.sin(angle)
    return [Point(origin.x+cosine*(p.x-origin.x)-sine*(p.y-origin.y),
                  origin.y+sine*(p.x-origin.x)+cosine*(p.y-origin.y)) for p in points]


def main() -> int:
    base = extract_geometric_features_v2(hand())
    assert base.shape == (15,) and base.dtype == np.float32 and np.isfinite(base).all()
    translated = extract_geometric_features_v2([Point(p.x+4.0,p.y-3.0) for p in hand()])
    scaled = extract_geometric_features_v2([Point(p.x*8.0,p.y*8.0) for p in hand()])
    rotated = extract_geometric_features_v2(rotate(hand(), 67.0))
    assert np.allclose(base, translated, atol=1e-5, rtol=1e-4)
    assert np.allclose(base, scaled, atol=3e-3, rtol=1e-3)
    assert np.allclose(base, rotated, atol=1e-5, rtol=1e-4)
    assert np.all((base[:5] >= 0.0) & (base[:5] <= 1.001))
    assert np.all((base[5:10] >= 0.0) & (base[5:10] <= 1.0))
    assert np.all((base[11:] >= 0.0) & (base[11:] <= 1.0))
    fallback = hand(); fallback[17] = Point(fallback[5].x, fallback[5].y)
    assert np.isfinite(extract_geometric_features_v2(fallback)).all()
    try:
        extract_geometric_features_v2([Point(0.0,0.0) for _ in range(21)])
    except ValueError as exc:
        assert "Palm width" in str(exc)
    else:
        raise AssertionError("Fully degenerate geometry must raise a clear ValueError.")
    print("translation invariance sanity: PASS")
    print("scale invariance sanity: PASS")
    print("rotation invariance sanity: PASS")
    print("test_geometric_features_v2: PASS")
    return 0


if __name__ == "__main__": raise SystemExit(main())
