"""P12: 15 optimized, scale/orientation-robust MediaPipe hand features."""

from __future__ import annotations

from collections.abc import Sequence
import math

import numpy as np


EPSILON = 1e-6

FEATURE_NAMES_V2 = [
    "thumb_extension_ratio",
    "index_extension_ratio",
    "middle_extension_ratio",
    "ring_extension_ratio",
    "pinky_extension_ratio",
    "thumb_flexion",
    "index_flexion",
    "middle_flexion",
    "ring_flexion",
    "pinky_flexion",
    "thumb_index_aperture",
    "index_middle_spread_angle",
    "middle_ring_spread_angle",
    "ring_pinky_spread_angle",
    "index_pinky_total_spread_angle",
]

CSV_FEATURE_NAMES_V2 = [f"f{index:02d}_{name}" for index, name in enumerate(FEATURE_NAMES_V2, start=1)]


def _as_xy(landmarks: object) -> np.ndarray:
    points = getattr(landmarks, "landmark", landmarks)
    if not isinstance(points, Sequence) and not hasattr(points, "__len__"):
        raise TypeError("landmarks phải là sequence hoặc MediaPipe landmark list.")
    if len(points) < 21:
        raise ValueError(f"Cần ít nhất 21 landmarks, nhận {len(points)}.")
    coordinates = []
    for index, point in enumerate(points[:21]):
        try:
            if hasattr(point, "x") and hasattr(point, "y"):
                x, y = float(point.x), float(point.y)
            else:
                x, y = float(point[0]), float(point[1])
        except (TypeError, ValueError, IndexError, AttributeError) as exc:
            raise ValueError(f"Landmark {index} không có x,y hợp lệ.") from exc
        coordinates.append((x, y))
    array = np.asarray(coordinates, dtype=np.float64)
    if array.shape != (21, 2) or not np.isfinite(array).all():
        raise ValueError("Landmarks phải có shape [21,2] và không chứa NaN/Inf.")
    return array


def distance_2d(a: np.ndarray, b: np.ndarray) -> float:
    delta = np.asarray(a, dtype=np.float64)-np.asarray(b, dtype=np.float64)
    return float(math.sqrt(float(np.dot(delta, delta))))


def joint_angle(a: np.ndarray, b: np.ndarray, c: np.ndarray, epsilon: float = EPSILON) -> float:
    """Return angle a-b-c in degrees (b is vertex), clipped to [0,180]."""
    vector1 = np.asarray(a, dtype=np.float64)-np.asarray(b, dtype=np.float64)
    vector2 = np.asarray(c, dtype=np.float64)-np.asarray(b, dtype=np.float64)
    denominator = float(np.linalg.norm(vector1)*np.linalg.norm(vector2))+epsilon
    cosine = float(np.dot(vector1, vector2))/denominator
    return float(np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0))))


def _extension_ratio(points: np.ndarray, indices: tuple[int, int, int, int]) -> float:
    base, joint1, joint2, tip = indices
    path = (
        distance_2d(points[base], points[joint1])
        + distance_2d(points[joint1], points[joint2])
        + distance_2d(points[joint2], points[tip])
    )
    return distance_2d(points[base], points[tip])/(path+EPSILON)


def _mean_joint_angle(points: np.ndarray, first: tuple[int, int, int], second: tuple[int, int, int]) -> float:
    return (joint_angle(points[first[0]], points[first[1]], points[first[2]])
            + joint_angle(points[second[0]], points[second[1]], points[second[2]]))/(2.0*180.0)


def extract_geometric_features_v2(landmarks: object) -> np.ndarray:
    """Return fixed-order optimized feature vector with shape (15,), dtype float32."""
    points = _as_xy(landmarks)
    extensions = [
        _extension_ratio(points, indices)
        for indices in ((1, 2, 3, 4), (5, 6, 7, 8), (9, 10, 11, 12),
                        (13, 14, 15, 16), (17, 18, 19, 20))
    ]
    flexions = [
        _mean_joint_angle(points, first, second)
        for first, second in (
            ((1, 2, 3), (2, 3, 4)),
            ((5, 6, 7), (6, 7, 8)),
            ((9, 10, 11), (10, 11, 12)),
            ((13, 14, 15), (14, 15, 16)),
            ((17, 18, 19), (18, 19, 20)),
        )
    ]
    palm_width = distance_2d(points[5], points[17])
    if not np.isfinite(palm_width) or palm_width <= EPSILON:
        palm_width = distance_2d(points[0], points[9])
    if not np.isfinite(palm_width) or palm_width <= EPSILON:
        raise ValueError("Palm width không hợp lệ sau primary (5,17) và fallback (0,9).")
    aperture = distance_2d(points[4], points[8])/palm_width
    spreads = [
        joint_angle(points[a], points[0], points[c])/180.0
        for a, c in ((8, 12), (12, 16), (16, 20), (8, 20))
    ]
    features = np.asarray([*extensions, *flexions, aperture, *spreads], dtype=np.float32)
    if features.shape != (15,) or not np.isfinite(features).all():
        raise ValueError(f"V2 features không hợp lệ: shape={features.shape}, finite={np.isfinite(features).all()}.")

    # Ý nghĩa hình học, không phải rule phân loại: A thường có extension/flexion
    # thấp và aperture/spread nhỏ; B có bốn ngón chính duỗi nhưng spread vừa;
    # C có curvature, thumb-index aperture và flexion trung gian đặc trưng; Five có
    # extension/flexion cao và spread lớn; Point chỉ index extension cao; V có index +
    # middle extension cao và index-middle spread lớn. Fusion head phải tự học từ
    # train data; tuyệt đối không hard-code các mô tả này thành classifier.
    return features

