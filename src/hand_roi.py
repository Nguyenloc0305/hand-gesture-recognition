"""MediaPipe Hands detection and reproducible padded hand-ROI geometry for P8."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from PIL import Image, UnidentifiedImageError


@dataclass(frozen=True)
class HandROIResult:
    detected: bool
    num_hands: int
    x_min: int | None = None
    y_min: int | None = None
    x_max: int | None = None
    y_max: int | None = None
    roi_width: int | None = None
    roi_height: int | None = None
    roi_area_ratio: float | None = None
    detection_confidence: float | None = None
    reason: str = ""

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def read_rgb_image(path: str | Path) -> Image.Image:
    image_path = Path(path)
    if not image_path.is_file():
        raise FileNotFoundError(f"Không tồn tại ảnh: {image_path}")
    try:
        with Image.open(image_path) as image:
            return image.convert("RGB").copy()
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise RuntimeError(f"Không đọc được ảnh '{image_path}': {exc}") from exc


def crop_hand_roi(image: Image.Image, result: HandROIResult) -> Image.Image:
    if not result.detected:
        raise ValueError(f"Không thể crop detection thất bại: {result.reason}")
    coordinates = (result.x_min, result.y_min, result.x_max, result.y_max)
    if any(value is None for value in coordinates):
        raise ValueError("Detection thành công nhưng thiếu bbox.")
    x_min, y_min, x_max, y_max = (int(value) for value in coordinates)
    width, height = image.size
    if not (0 <= x_min < x_max <= width and 0 <= y_min < y_max <= height):
        raise ValueError(f"BBox ngoài ảnh {width}x{height}: {(x_min, y_min, x_max, y_max)}")
    roi = image.crop((x_min, y_min, x_max, y_max))
    if roi.width <= 0 or roi.height <= 0:
        raise ValueError("ROI rỗng sau crop.")
    return roi


class MediaPipeHandDetector:
    """Static-image MediaPipe Hands wrapper; largest landmark bbox wins if multiple hands exist."""

    def __init__(
        self,
        min_detection_confidence: float = 0.5,
        padding_ratio: float = 0.20,
        max_num_hands: int = 1,
        static_image_mode: bool = True,
        min_tracking_confidence: float = 0.5,
    ) -> None:
        if not 0.0 <= min_detection_confidence <= 1.0:
            raise ValueError("min_detection_confidence phải trong [0, 1].")
        if padding_ratio < 0.0:
            raise ValueError("padding_ratio phải >= 0.")
        if max_num_hands <= 0:
            raise ValueError("max_num_hands phải > 0.")
        if not 0.0 <= min_tracking_confidence <= 1.0:
            raise ValueError("min_tracking_confidence phải trong [0, 1].")
        try:
            import mediapipe as mp
        except ImportError as exc:
            raise RuntimeError("Thiếu dependency mediapipe; cài requirements.txt trước.") from exc
        if not hasattr(mp, "solutions") or not hasattr(mp.solutions, "hands"):
            raise RuntimeError("MediaPipe hiện tại không expose solutions.hands tương thích.")
        self.padding_ratio = float(padding_ratio)
        self._hands = mp.solutions.hands.Hands(
            static_image_mode=bool(static_image_mode),
            max_num_hands=max_num_hands,
            min_detection_confidence=float(min_detection_confidence),
            min_tracking_confidence=float(min_tracking_confidence),
        )

    def close(self) -> None:
        self._hands.close()

    def __enter__(self) -> "MediaPipeHandDetector":
        return self

    def __exit__(self, *_args) -> None:
        self.close()

    def detect(self, image: Image.Image) -> HandROIResult:
        if not isinstance(image, Image.Image):
            raise TypeError("detect yêu cầu PIL.Image.")
        rgb = np.asarray(image.convert("RGB"))
        if rgb.ndim != 3 or rgb.shape[2] != 3:
            return HandROIResult(False, 0, reason="image_error")
        result = self._hands.process(rgb)
        hands = list(result.multi_hand_landmarks or [])
        if not hands:
            return HandROIResult(False, 0, reason="no_hand_detected")
        width, height = image.size
        candidates: list[tuple[float, int, int, int, int, int]] = []
        for index, landmarks in enumerate(hands):
            xs = [float(point.x) * width for point in landmarks.landmark]
            ys = [float(point.y) * height for point in landmarks.landmark]
            raw_x_min, raw_x_max = min(xs), max(xs)
            raw_y_min, raw_y_max = min(ys), max(ys)
            raw_width, raw_height = raw_x_max - raw_x_min, raw_y_max - raw_y_min
            pad_x, pad_y = raw_width * self.padding_ratio, raw_height * self.padding_ratio
            x_min = max(0, min(width, int(np.floor(raw_x_min - pad_x))))
            y_min = max(0, min(height, int(np.floor(raw_y_min - pad_y))))
            x_max = max(0, min(width, int(np.ceil(raw_x_max + pad_x))))
            y_max = max(0, min(height, int(np.ceil(raw_y_max + pad_y))))
            candidates.append((max(0.0, raw_width) * max(0.0, raw_height), index, x_min, y_min, x_max, y_max))
        _, selected_index, x_min, y_min, x_max, y_max = max(candidates, key=lambda item: item[0])
        roi_width, roi_height = x_max - x_min, y_max - y_min
        if roi_width <= 0 or roi_height <= 0:
            return HandROIResult(False, len(hands), reason="invalid_roi")
        confidence = None
        handedness = list(result.multi_handedness or [])
        if selected_index < len(handedness) and handedness[selected_index].classification:
            confidence = float(handedness[selected_index].classification[0].score)
        return HandROIResult(
            True,
            len(hands),
            x_min,
            y_min,
            x_max,
            y_max,
            roi_width,
            roi_height,
            float((roi_width * roi_height) / (width * height)),
            confidence,
            "",
        )
