"""Custom Dataset và DataLoader factory đọc frozen split từ P2."""

from __future__ import annotations

from pathlib import Path
from typing import Callable

import pandas as pd
import torch
from PIL import Image, UnidentifiedImageError
from torch.utils.data import DataLoader, Dataset

from .preprocessing import get_eval_transform, get_train_transform
from .utils import (
    CLASS_NAMES,
    CLASS_TO_IDX,
    DEFAULT_BATCH_SIZE,
    DEFAULT_IMAGE_SIZE,
    DEFAULT_SEED,
    EXPECTED_CLASS_COUNTS,
    EXPECTED_SPLIT_COUNTS,
    seed_worker,
    set_random_seed,
)


class HandGestureDataset(Dataset):
    def __init__(
        self,
        csv_path: str | Path = "data_split.csv",
        split: str = "train",
        transform: Callable | None = None,
        return_metadata: bool = False,
        validate_expected_counts: bool = True,
    ) -> None:
        self.csv_path = Path(csv_path)
        if not self.csv_path.is_file():
            raise FileNotFoundError(f"Không tồn tại data split CSV: {self.csv_path}")
        if split not in EXPECTED_SPLIT_COUNTS:
            raise ValueError(f"Split không hợp lệ '{split}'; chỉ chấp nhận train/val/test.")
        try:
            full_frame = pd.read_csv(self.csv_path)
        except (OSError, pd.errors.ParserError, UnicodeDecodeError) as exc:
            raise RuntimeError(f"Không đọc được CSV '{self.csv_path}': {exc}") from exc
        required = {"filepath", "class_name", "split"}
        missing = sorted(required - set(full_frame.columns))
        if missing:
            raise ValueError(f"CSV thiếu cột bắt buộc: {', '.join(missing)}")
        if full_frame[list(required)].isna().any().any():
            raise ValueError("CSV có missing value tại filepath/class_name/split.")
        unknown_splits = sorted(set(full_frame["split"].astype(str)) - set(EXPECTED_SPLIT_COUNTS))
        if unknown_splits:
            raise ValueError(f"CSV chứa split không hợp lệ: {', '.join(unknown_splits)}")
        unknown_classes = sorted(set(full_frame["class_name"].astype(str)) - set(CLASS_NAMES))
        if unknown_classes:
            raise ValueError(f"CSV chứa class không hợp lệ: {', '.join(unknown_classes)}")

        self.frame = full_frame[full_frame["split"] == split].copy().reset_index(drop=True)
        if self.frame.empty:
            raise ValueError(f"Dataset split '{split}' rỗng.")
        if validate_expected_counts:
            expected_total = EXPECTED_SPLIT_COUNTS[split]
            if len(self.frame) != expected_total:
                raise ValueError(f"Split {split} có {len(self.frame)} ảnh; kỳ vọng frozen split {expected_total}.")
            actual_counts = self.frame["class_name"].value_counts().to_dict()
            if actual_counts != EXPECTED_CLASS_COUNTS[split]:
                raise ValueError(
                    f"Phân bố class của split {split} khác P2: {actual_counts}; "
                    f"kỳ vọng {EXPECTED_CLASS_COUNTS[split]}."
                )
        self.split = split
        self.transform = transform
        self.return_metadata = return_metadata
        self.project_root = self.csv_path.resolve().parent
        self.targets = [CLASS_TO_IDX[name] for name in self.frame["class_name"].astype(str)]

    def __len__(self) -> int:
        return len(self.frame)

    def resolve_path(self, relative_or_absolute: str | Path) -> Path:
        path = Path(relative_or_absolute)
        return path if path.is_absolute() else self.project_root / path

    def __getitem__(self, index: int):
        row = self.frame.iloc[index]
        path = self.resolve_path(str(row["filepath"]))
        if not path.is_file():
            raise FileNotFoundError(f"Không tồn tại ảnh trong {self.split} split: {path}")
        try:
            with Image.open(path) as image:
                image = image.convert("RGB")
                output = self.transform(image) if self.transform else image.copy()
        except (UnidentifiedImageError, OSError, ValueError, TypeError, RuntimeError) as exc:
            raise RuntimeError(f"Lỗi đọc/transform ảnh '{path}': {exc}") from exc
        label = torch.tensor(CLASS_TO_IDX[str(row["class_name"])], dtype=torch.long)
        if not self.return_metadata:
            return output, label
        metadata = {
            "filepath": str(row["filepath"]),
            "class_name": str(row["class_name"]),
            "original_group": str(row.get("original_group", "unknown")),
            "split": self.split,
        }
        return output, label, metadata


def create_dataloaders(
    csv_path: str | Path = "data_split.csv",
    batch_size: int = DEFAULT_BATCH_SIZE,
    image_size: int = DEFAULT_IMAGE_SIZE,
    num_workers: int = 0,
    pin_memory: bool | None = None,
    seed: int = DEFAULT_SEED,
    enable_horizontal_flip: bool = False,
    horizontal_flip_prob: float = 0.0,
    return_metadata: bool = False,
) -> tuple[DataLoader, DataLoader, DataLoader]:
    if not isinstance(batch_size, int) or batch_size <= 0:
        raise ValueError("batch_size phải là số nguyên dương.")
    if not isinstance(image_size, int) or image_size <= 0:
        raise ValueError("image_size phải là số nguyên dương.")
    if not isinstance(num_workers, int) or num_workers < 0:
        raise ValueError("num_workers phải là số nguyên không âm.")
    set_random_seed(seed)
    if pin_memory is None:
        pin_memory = torch.cuda.is_available()

    train_dataset = HandGestureDataset(
        csv_path,
        "train",
        get_train_transform(image_size, enable_horizontal_flip, horizontal_flip_prob),
        return_metadata,
    )
    val_dataset = HandGestureDataset(csv_path, "val", get_eval_transform(image_size), return_metadata)
    test_dataset = HandGestureDataset(csv_path, "test", get_eval_transform(image_size), return_metadata)

    common = {
        "batch_size": batch_size,
        "num_workers": num_workers,
        "pin_memory": pin_memory,
        "worker_init_fn": seed_worker,
        "persistent_workers": num_workers > 0,
    }
    generators = [torch.Generator().manual_seed(seed + offset) for offset in range(3)]
    train_loader = DataLoader(train_dataset, shuffle=True, generator=generators[0], **common)
    val_loader = DataLoader(val_dataset, shuffle=False, generator=generators[1], **common)
    test_loader = DataLoader(test_dataset, shuffle=False, generator=generators[2], **common)
    return train_loader, val_loader, test_loader
