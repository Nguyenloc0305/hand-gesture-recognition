"""Trích 15 đặc trưng hình học cố định từ 21 MediaPipe hand landmarks."""

from __future__ import annotations

from collections.abc import Sequence
import math

import numpy as np


EPSILON = 1e-6

FEATURE_NAMES = [
    "thumb_extension",
    "index_extension",
    "middle_extension",
    "ring_extension",
    "pinky_extension",
    "thumb_straightness",
    "index_straightness",
    "middle_straightness",
    "ring_straightness",
    "pinky_straightness",
    "thumb_index_distance",
    "index_middle_distance",
    "middle_ring_distance",
    "ring_pinky_distance",
    "index_pinky_spread",
]

CSV_FEATURE_NAMES = [f"f{index:02d}_{name}" for index, name in enumerate(FEATURE_NAMES, start=1)]


def _as_xy(landmarks: object) -> np.ndarray:
    points = getattr(landmarks, "landmark", landmarks)
    if not isinstance(points, Sequence) and not hasattr(points, "__len__"):
        raise TypeError("landmarks phải là sequence hoặc MediaPipe landmark list.")
    if len(points) < 21:
        raise ValueError(f"Cần ít nhất 21 landmarks, nhận {len(points)}.")
    coordinates: list[tuple[float, float]] = []
    for index, point in enumerate(points[:21]):
        try:
            if hasattr(point, "x") and hasattr(point, "y"):
                x, y = float(point.x), float(point.y)
            else:
                x, y = float(point[0]), float(point[1])
        except (TypeError, ValueError, IndexError, AttributeError) as exc:
            raise ValueError(f"Landmark {index} không có tọa độ x,y hợp lệ.") from exc
        coordinates.append((x, y))
    array = np.asarray(coordinates, dtype=np.float64)
    if array.shape != (21, 2) or not np.isfinite(array).all():
        raise ValueError("Landmarks phải có shape [21,2] và không chứa NaN/Inf.")
    return array


def distance_2d(a: np.ndarray, b: np.ndarray) -> float:
    """Khoảng cách Euclid 2D trên tọa độ landmark đã chuẩn hóa."""
    delta = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    return float(math.sqrt(float(np.dot(delta, delta))))


def joint_angle(a: np.ndarray, b: np.ndarray, c: np.ndarray, epsilon: float = EPSILON) -> float:
    """Góc a-b-c theo độ; b là đỉnh."""
    vector1 = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    vector2 = np.asarray(c, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    denominator = float(np.linalg.norm(vector1) * np.linalg.norm(vector2)) + epsilon
    cosine = float(np.dot(vector1, vector2)) / denominator
    return float(np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0))))


def extract_geometric_features(landmarks: object) -> np.ndarray:
    """Trả về vector ``float32`` shape ``(15,)`` bất biến theo tịnh tiến/tỉ lệ."""
    points = _as_xy(landmarks)
    palm_scale = distance_2d(points[0], points[9])
    if not np.isfinite(palm_scale) or palm_scale <= EPSILON:
        palm_scale = distance_2d(points[5], points[17])
    if not np.isfinite(palm_scale) or palm_scale <= EPSILON:
        raise ValueError("Palm scale không hợp lệ sau cả primary (0,9) và fallback (5,17).")

    extensions = [distance_2d(points[tip], points[0]) / palm_scale for tip in (4, 8, 12, 16, 20)]
    straightness = [
        joint_angle(points[a], points[b], points[c]) / 180.0
        for a, b, c in ((2, 3, 4), (5, 6, 8), (9, 10, 12), (13, 14, 16), (17, 18, 20))
    ]
    spacing = [
        distance_2d(points[a], points[b]) / palm_scale
        for a, b in ((4, 8), (8, 12), (12, 16), (16, 20), (8, 20))
    ]
    features = np.asarray(extensions + straightness + spacing, dtype=np.float32)
    if features.shape != (15,):
        raise RuntimeError(f"Feature shape nội bộ không hợp lệ: {features.shape}.")
    if not np.isfinite(features).all():
        raise ValueError("Geometric features chứa NaN/Inf.")

    # Ý nghĩa hình học (không phải rule classifier): A thường co nhiều ngón nên
    # extension thấp; B duỗi nhiều ngón nhưng spacing nhỏ hơn Five; C có
    # curvature/straightness trung gian; Five duỗi năm ngón và spacing lớn; Point
    # duỗi ngón trỏ trong khi ba ngón sau co; V duỗi trỏ + giữa và có spacing
    # trỏ-giữa lớn. Mô hình fusion sẽ học từ dữ liệu, không hard-code các rule này.
    return features

