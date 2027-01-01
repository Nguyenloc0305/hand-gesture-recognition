"""Detected-only ROI dataset backed by the P8 bbox manifest; test is deliberately unsupported."""

from __future__ import annotations

from pathlib import Path
from typing import Callable

import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

from .hand_roi import crop_hand_roi, read_rgb_image
from .preprocessing import get_eval_transform, get_train_transform
from .utils import CLASS_NAMES, CLASS_TO_IDX, DEFAULT_IMAGE_SIZE, DEFAULT_SEED, seed_worker, set_random_seed


REQUIRED_ROI_COLUMNS = {
    "filepath", "class_name", "split", "original_group", "detected", "num_hands",
    "x_min", "y_min", "x_max", "y_max", "roi_width", "roi_height", "roi_area_ratio",
    "detection_confidence", "image_width", "image_height",
}


def read_and_validate_roi_manifest(
    manifest_path: str | Path = "outputs/p8/roi_manifest.csv",
    split_csv_path: str | Path = "data_split.csv",
) -> pd.DataFrame:
    manifest_path, split_csv_path = Path(manifest_path), Path(split_csv_path)
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Thiếu ROI manifest: {manifest_path}")
    manifest = pd.read_csv(manifest_path)
    missing = sorted(REQUIRED_ROI_COLUMNS - set(manifest.columns))
    if missing:
        raise ValueError(f"ROI manifest thiếu cột: {missing}")
    if len(manifest) != 4621:
        raise ValueError(f"ROI manifest có {len(manifest)} rows; kỳ vọng train+val=4621.")
    if manifest["filepath"].duplicated().any():
        raise ValueError("ROI manifest có duplicate filepath.")
    if set(manifest["split"].astype(str)) != {"train", "val"}:
        raise ValueError("ROI manifest chỉ được chứa train và val.")
    if set(manifest["class_name"].astype(str)) != set(CLASS_NAMES):
        raise ValueError("ROI manifest sai class mapping hoặc thiếu class.")
    frozen = pd.read_csv(split_csv_path)
    frozen = frozen[frozen["split"].isin(["train", "val"])][["filepath", "class_name", "split"]].copy()
    joined = frozen.merge(
        manifest[["filepath", "class_name", "split"]],
        on=["filepath", "class_name", "split"], how="outer", indicator=True,
    )
    if not (joined["_merge"] == "both").all():
        raise ValueError("ROI manifest không khớp frozen train+val split.")
    detected = manifest[manifest["detected"].astype(bool)].copy()
    if detected.empty:
        raise ValueError("ROI manifest không có detection thành công.")
    numeric = ["x_min", "y_min", "x_max", "y_max", "roi_width", "roi_height", "image_width", "image_height"]
    if detected[numeric].isna().any().any():
        raise ValueError("Detected row thiếu bbox/dimension.")
    valid = (
        (detected["x_min"] >= 0) & (detected["y_min"] >= 0)
        & (detected["x_max"] <= detected["image_width"])
        & (detected["y_max"] <= detected["image_height"])
        & (detected["x_max"] > detected["x_min"]) & (detected["y_max"] > detected["y_min"])
        & (detected["roi_width"] > 0) & (detected["roi_height"] > 0)
    )
    if not valid.all():
        raise ValueError(f"Có {int((~valid).sum())} detected bbox không hợp lệ.")
    for split in ("train", "val"):
        counts = detected[detected["split"] == split]["class_name"].value_counts()
        missing_classes = [name for name in CLASS_NAMES if int(counts.get(name, 0)) == 0]
        if missing_classes:
            raise ValueError(f"Split {split} có class zero-detection: {missing_classes}")
    return manifest


class HandGestureROIDataset(Dataset):
    def __init__(
        self,
        manifest_path: str | Path = "outputs/p8/roi_manifest.csv",
        split: str = "train",
        transform: Callable | None = None,
        return_metadata: bool = False,
    ) -> None:
        if split not in {"train", "val"}:
            raise ValueError("P8 ROI dataset chỉ chấp nhận train/val; test bị cấm.")
        manifest_path = Path(manifest_path)
        manifest = read_and_validate_roi_manifest(manifest_path)
        self.frame = manifest[(manifest["split"] == split) & manifest["detected"].astype(bool)].copy().reset_index(drop=True)
        self.project_root = manifest_path.resolve().parents[2]
        self.split, self.transform, self.return_metadata = split, transform, return_metadata
        self.targets = [CLASS_TO_IDX[name] for name in self.frame["class_name"].astype(str)]

    def __len__(self) -> int:
        return len(self.frame)

    def __getitem__(self, index: int):
        row = self.frame.iloc[index]
        path = Path(str(row["filepath"]))
        path = path if path.is_absolute() else self.project_root / path
        image = read_rgb_image(path)
        from .hand_roi import HandROIResult
        detection = HandROIResult(
            True, int(row["num_hands"]), int(row["x_min"]), int(row["y_min"]), int(row["x_max"]),
            int(row["y_max"]), int(row["roi_width"]), int(row["roi_height"]),
            float(row["roi_area_ratio"]),
            None if pd.isna(row["detection_confidence"]) else float(row["detection_confidence"]), "",
        )
        roi = crop_hand_roi(image, detection)
        output = self.transform(roi) if self.transform else roi
        label = torch.tensor(CLASS_TO_IDX[str(row["class_name"])], dtype=torch.long)
        if not self.return_metadata:
            return output, label
        return output, label, {
            "filepath": str(row["filepath"]), "class_name": str(row["class_name"]),
            "original_group": str(row["original_group"]), "split": self.split,
        }


def create_roi_dataloaders(
    manifest_path: str | Path = "outputs/p8/roi_manifest.csv",
    batch_size: int = 32,
    image_size: int = DEFAULT_IMAGE_SIZE,
    num_workers: int = 0,
    seed: int = DEFAULT_SEED,
    return_metadata: bool = False,
) -> tuple[DataLoader, DataLoader]:
    if batch_size <= 0 or num_workers < 0:
        raise ValueError("batch_size phải >0 và num_workers phải >=0.")
    set_random_seed(seed)
    train = HandGestureROIDataset(manifest_path, "train", get_train_transform(image_size), return_metadata)
    val = HandGestureROIDataset(manifest_path, "val", get_eval_transform(image_size), return_metadata)
    common = dict(batch_size=batch_size, num_workers=num_workers, pin_memory=torch.cuda.is_available(),
                  worker_init_fn=seed_worker, persistent_workers=num_workers > 0)
    train_loader = DataLoader(train, shuffle=True, generator=torch.Generator().manual_seed(seed), **common)
    val_loader = DataLoader(val, shuffle=False, generator=torch.Generator().manual_seed(seed + 1), **common)
    return train_loader, val_loader
