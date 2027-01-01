"""Constants và utility tái lập dùng chung cho pipeline dữ liệu."""

from __future__ import annotations

import random
from collections import Counter
from typing import Iterable, Mapping

import numpy as np
import torch


CLASS_NAMES = ("A", "B", "C", "Five", "Point", "V")
CLASS_TO_IDX = {name: index for index, name in enumerate(CLASS_NAMES)}
IDX_TO_CLASS = {index: name for name, index in CLASS_TO_IDX.items()}

DEFAULT_IMAGE_SIZE = 224
DEFAULT_BATCH_SIZE = 32
DEFAULT_SEED = 42

EXPECTED_SPLIT_COUNTS = {"train": 3807, "val": 814, "test": 813}
EXPECTED_CLASS_COUNTS = {
    "train": {"A": 931, "B": 413, "C": 479, "Five": 552, "Point": 1060, "V": 372},
    "val": {"A": 199, "B": 88, "C": 103, "Five": 118, "Point": 227, "V": 79},
    "test": {"A": 199, "B": 88, "C": 102, "Five": 118, "Point": 227, "V": 79},
}


def set_random_seed(seed: int = DEFAULT_SEED) -> None:
    """Thiết lập seed cho Python, NumPy, PyTorch và CUDA nếu có."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def seed_worker(worker_id: int) -> None:
    """Seed riêng cho từng DataLoader worker, tương thích Windows spawn."""
    del worker_id
    worker_seed = torch.initial_seed() % (2**32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def compute_class_counts(labels: Iterable[int]) -> dict[str, int]:
    counts = Counter(int(label) for label in labels)
    return {name: counts[index] for index, name in enumerate(CLASS_NAMES)}


def compute_class_weights(class_counts: Mapping[str, int]) -> torch.Tensor:
    """weight_i = N / (C * n_i); chỉ báo cáo ở P3, chưa áp dụng sampler/loss."""
    missing = [name for name in CLASS_NAMES if int(class_counts.get(name, 0)) <= 0]
    if missing:
        raise ValueError(f"Không thể tính class weight; class thiếu/rỗng: {', '.join(missing)}")
    total = sum(int(class_counts[name]) for name in CLASS_NAMES)
    class_number = len(CLASS_NAMES)
    return torch.tensor(
        [total / (class_number * int(class_counts[name])) for name in CLASS_NAMES], dtype=torch.float32
    )
