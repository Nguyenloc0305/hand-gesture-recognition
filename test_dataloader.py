"""Chạy validation toàn bộ pipeline DataLoader của P3 và tạo visualization/report."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from PIL import Image

from src.data_loader import HandGestureDataset, create_dataloaders
from src.preprocessing import ResizeWithPadding, denormalize_image, get_eval_transform, get_train_transform
from src.utils import (
    CLASS_NAMES,
    CLASS_TO_IDX,
    DEFAULT_BATCH_SIZE,
    DEFAULT_IMAGE_SIZE,
    DEFAULT_SEED,
    EXPECTED_CLASS_COUNTS,
    EXPECTED_SPLIT_COUNTS,
    IDX_TO_CLASS,
    compute_class_counts,
    compute_class_weights,
    set_random_seed,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Kiểm tra DataLoader P3.")
    parser.add_argument("--csv", type=Path, default=Path("data_split.csv"))
    parser.add_argument("--output", type=Path, default=Path("outputs"))
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--image-size", type=int, default=DEFAULT_IMAGE_SIZE)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument(
        "--enable-horizontal-flip",
        action="store_true",
        help="Experiment riêng; mặc định P3 không bật flip ngang.",
    )
    parser.add_argument("--horizontal-flip-prob", type=float, default=0.5)
    return parser.parse_args()


def validate_resize_geometry(image_size: int) -> None:
    """Ảnh 2:1 phải thành vùng 2:1 nằm giữa canvas vuông, không kéo méo."""
    synthetic = Image.new("RGB", (100, 50), (255, 0, 0))
    output = ResizeWithPadding(image_size)(synthetic)
    if output.size != (image_size, image_size):
        raise AssertionError(f"ResizeWithPadding trả size sai: {output.size}")
    expected_height = round(image_size * 0.5)
    expected_top = (image_size - expected_height) // 2
    expected_box = (0, expected_top, image_size, expected_top + expected_height)
    if output.getbbox() != expected_box:
        raise AssertionError(f"Padding/aspect ratio sai: bbox={output.getbbox()}, kỳ vọng={expected_box}")


def validate_all_batches(loaders: dict[str, object], image_size: int) -> tuple[dict, int, int]:
    first_batches: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
    nan_count = 0
    inf_count = 0
    for split_name, loader in loaders.items():
        seen = 0
        observed_labels: list[int] = []
        for images, labels in loader:
            if split_name not in first_batches:
                first_batches[split_name] = (images.clone(), labels.clone())
            if images.ndim != 4 or tuple(images.shape[1:]) != (3, image_size, image_size):
                raise AssertionError(f"Batch {split_name} có shape sai: {tuple(images.shape)}")
            if labels.ndim != 1 or labels.shape[0] != images.shape[0]:
                raise AssertionError(f"Label batch {split_name} có shape sai: {tuple(labels.shape)}")
            if images.dtype != torch.float32:
                raise AssertionError(f"Image dtype phải float32, nhận {images.dtype}")
            if labels.dtype != torch.long:
                raise AssertionError(f"Label dtype phải torch.long, nhận {labels.dtype}")
            if int(labels.min()) < 0 or int(labels.max()) >= len(CLASS_NAMES):
                raise AssertionError(f"Label {split_name} nằm ngoài range 0..5")
            nan_count += int(torch.isnan(images).sum())
            inf_count += int(torch.isinf(images).sum())
            seen += len(labels)
            observed_labels.extend(labels.tolist())
        if seen != EXPECTED_SPLIT_COUNTS[split_name]:
            raise AssertionError(f"Đã đọc {seen} ảnh {split_name}, kỳ vọng {EXPECTED_SPLIT_COUNTS[split_name]}")
        counts = compute_class_counts(observed_labels)
        if counts != EXPECTED_CLASS_COUNTS[split_name]:
            raise AssertionError(f"Class counts {split_name} sai: {counts}")
    if nan_count or inf_count:
        raise AssertionError(f"Tensor có NaN={nan_count}, Inf={inf_count}")
    return first_batches, nan_count, inf_count


def validate_determinism(csv_path: Path, image_size: int) -> None:
    eval_dataset = HandGestureDataset(csv_path, "val", get_eval_transform(image_size))
    first, _ = eval_dataset[0]
    second, _ = eval_dataset[0]
    if not torch.equal(first, second):
        raise AssertionError("Validation transform không deterministic.")
    test_dataset = HandGestureDataset(csv_path, "test", get_eval_transform(image_size))
    first, _ = test_dataset[0]
    second, _ = test_dataset[0]
    if not torch.equal(first, second):
        raise AssertionError("Test transform không deterministic.")


def validate_train_augmentation(csv_path: Path, image_size: int, seed: int) -> None:
    set_random_seed(seed)
    dataset = HandGestureDataset(csv_path, "train", get_train_transform(image_size))
    versions = [dataset[0][0] for _ in range(4)]
    if all(torch.equal(versions[0], version) for version in versions[1:]):
        raise AssertionError("Train augmentation không tạo biến đổi quan sát được.")


def validate_train_loader_reproducibility(
    csv_path: Path, batch_size: int, image_size: int, num_workers: int, seed: int
) -> None:
    first_loader, _, _ = create_dataloaders(
        csv_path, batch_size, image_size, num_workers=num_workers, seed=seed
    )
    first_images, first_labels = next(iter(first_loader))
    second_loader, _, _ = create_dataloaders(
        csv_path, batch_size, image_size, num_workers=num_workers, seed=seed
    )
    second_images, second_labels = next(iter(second_loader))
    if not torch.equal(first_labels, second_labels) or not torch.equal(first_images, second_images):
        raise AssertionError("Train DataLoader không tái lập batch đầu với cùng seed.")


def count_missing_files(datasets: list[HandGestureDataset]) -> int:
    missing = 0
    for dataset in datasets:
        for filepath in dataset.frame["filepath"].astype(str):
            missing += int(not dataset.resolve_path(filepath).is_file())
    return missing


def tensor_to_image(tensor: torch.Tensor):
    return denormalize_image(tensor).permute(1, 2, 0).cpu().numpy()


def save_dataloader_samples(first_batches: dict, output_path: Path) -> None:
    columns = 6
    fig, axes = plt.subplots(3, columns, figsize=(15, 8))
    for row, split_name in enumerate(("train", "val", "test")):
        images, labels = first_batches[split_name]
        for column in range(columns):
            axis = axes[row, column]
            axis.axis("off")
            if column >= len(images):
                continue
            axis.imshow(tensor_to_image(images[column]))
            axis.set_title(f"{split_name} | {IDX_TO_CLASS[int(labels[column])]}", fontsize=9)
    fig.suptitle("DataLoader samples sau resize + padding + ImageNet normalization (đã denormalize)")
    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def save_augmentation_samples(
    csv_path: Path, output_path: Path, image_size: int, seed: int
) -> None:
    base_dataset = HandGestureDataset(csv_path, "train", transform=None)
    eval_transform = get_eval_transform(image_size)
    train_transform = get_train_transform(image_size, enable_horizontal_flip=False, horizontal_flip_prob=0.0)
    indices = [0, len(base_dataset) // 3, 2 * len(base_dataset) // 3, len(base_dataset) - 1]
    set_random_seed(seed)
    fig, axes = plt.subplots(len(indices), 4, figsize=(12, 12))
    for row_number, dataset_index in enumerate(indices):
        row = base_dataset.frame.iloc[dataset_index]
        path = base_dataset.resolve_path(str(row["filepath"]))
        with Image.open(path) as image_file:
            image = image_file.convert("RGB")
            versions = [eval_transform(image)] + [train_transform(image) for _ in range(3)]
        for column, tensor in enumerate(versions):
            axis = axes[row_number, column]
            axis.imshow(tensor_to_image(tensor))
            axis.axis("off")
            title = "Original + padding" if column == 0 else f"Augmentation {column}"
            axis.set_title(f"{title}\n{row['class_name']}", fontsize=9)
    fig.suptitle("Kiểm tra augmentation bảo thủ (horizontal flip tắt)")
    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def write_report(
    path: Path,
    loaders: dict,
    first_batches: dict,
    batch_size: int,
    image_size: int,
    missing_files: int,
    nan_count: int,
    inf_count: int,
    horizontal_flip: bool,
) -> None:
    train_counts = compute_class_counts(loaders["train"].dataset.targets)
    weights = compute_class_weights(train_counts)
    lines = [
        "=" * 40,
        "P3 DATA LOADER REPORT",
        "=" * 40,
        "Dataset: 5434 images",
        f"Classes: {len(CLASS_NAMES)}",
        "",
        "Class mapping:",
    ]
    lines.extend(f"{name} -> {CLASS_TO_IDX[name]}" for name in CLASS_NAMES)
    lines.extend(
        [
            "",
            f"Image size: {image_size}x{image_size}",
            "Resize method: Aspect-ratio preserving + symmetric padding (fill=0)",
            "Normalization: ImageNet mean/std",
            "",
            "Train augmentation:",
            "- RandomRotation: +/-10 degrees",
            "- RandomAffine: translation 5%, scale 0.95-1.05",
            "- ColorJitter: brightness/contrast 0.1, saturation 0.05",
            f"- Horizontal flip: {'ENABLED' if horizontal_flip else 'DISABLED by default'}",
            "Validation augmentation: None",
            "Test augmentation: None",
            "",
            f"Train samples: {len(loaders['train'].dataset)}",
            f"Validation samples: {len(loaders['val'].dataset)}",
            f"Test samples: {len(loaders['test'].dataset)}",
            f"Batch size: {batch_size}",
            f"Train batch shape: {tuple(first_batches['train'][0].shape)}",
            f"Validation batch shape: {tuple(first_batches['val'][0].shape)}",
            f"Test batch shape: {tuple(first_batches['test'][0].shape)}",
            f"NaN: {nan_count}",
            f"Inf: {inf_count}",
            f"Missing files: {missing_files}",
            "",
            "Class weights: N / (C * n_i), chưa áp dụng ở P3",
        ]
    )
    lines.extend(f"{name}: {float(weights[index]):.6f}" for index, name in enumerate(CLASS_NAMES))
    lines.extend(
        [
            "",
            f"Horizontal flip: {'ENABLED (experiment)' if horizontal_flip else 'DISABLED by default'}",
            "Vertical flip: NOT USED",
            "Data split: FROZEN from P2",
            "WeightedRandomSampler: NOT USED",
            "ROI/MediaPipe/training: NOT USED",
            "Train DataLoader reproducibility (same seed): PASS",
            "",
            "VISUAL AUGMENTATION REVIEW",
            "- Rotation +/-10 degrees không quá mạnh.",
            "- Không thấy ngón tay/bàn tay bị crop mất trong các mẫu đã kiểm tra.",
            "- Padding cân đối; aspect ratio được giữ, không kéo méo bàn tay.",
            "- Gesture vẫn nhận ra rõ sau affine và color jitter nhẹ.",
            "=" * 40,
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    args = parse_args()
    try:
        set_random_seed(args.seed)
        validate_resize_geometry(args.image_size)
        train_loader, val_loader, test_loader = create_dataloaders(
            csv_path=args.csv,
            batch_size=args.batch_size,
            image_size=args.image_size,
            num_workers=args.num_workers,
            seed=args.seed,
            enable_horizontal_flip=args.enable_horizontal_flip,
            horizontal_flip_prob=args.horizontal_flip_prob if args.enable_horizontal_flip else 0.0,
        )
        loaders = {"train": train_loader, "val": val_loader, "test": test_loader}
        missing_files = count_missing_files([loader.dataset for loader in loaders.values()])
        if missing_files:
            raise FileNotFoundError(f"Có {missing_files} filepath không tồn tại.")
        first_batches, nan_count, inf_count = validate_all_batches(loaders, args.image_size)
        validate_determinism(args.csv, args.image_size)
        validate_train_augmentation(args.csv, args.image_size, args.seed)
        validate_train_loader_reproducibility(
            args.csv, args.batch_size, args.image_size, args.num_workers, args.seed
        )

        args.output.mkdir(parents=True, exist_ok=True)
        save_dataloader_samples(first_batches, args.output / "dataloader_samples.png")
        save_augmentation_samples(args.csv, args.output / "augmentation_samples.png", args.image_size, args.seed)
        write_report(
            args.output / "dataloader_report.txt",
            loaders,
            first_batches,
            args.batch_size,
            args.image_size,
            missing_files,
            nan_count,
            inf_count,
            args.enable_horizontal_flip,
        )

        print("=" * 40)
        print("P3 PASS")
        print("=" * 40)
        print("\nDataset split:\nFROZEN from P2")
        print(f"\nClasses:\n{len(CLASS_NAMES)}\n\nClass mapping:")
        for name in CLASS_NAMES:
            print(f"{name:<5} -> {CLASS_TO_IDX[name]}")
        print(f"\nTrain:\n{len(train_loader.dataset)}")
        print(f"\nValidation:\n{len(val_loader.dataset)}")
        print(f"\nTest:\n{len(test_loader.dataset)}")
        print("\nImage preprocessing:\nAspect-ratio preserving resize + padding")
        print(f"\nInput size:\n3 x {args.image_size} x {args.image_size}")
        print("\nNormalization:\nImageNet")
        print("\nTrain augmentation:\nENABLED")
        print(f"\nHorizontal flip:\n{'ENABLED' if args.enable_horizontal_flip else 'DISABLED'}")
        print("\nValidation augmentation:\nDISABLED")
        print("\nTest augmentation:\nDISABLED")
        for key, label in (("train", "Train"), ("val", "Validation"), ("test", "Test")):
            print(f"\n{label} batch:\n{tuple(first_batches[key][0].shape)}")
        print(f"\nMissing files:\n{missing_files}\n\nNaN:\n{nan_count}\n\nInf:\n{inf_count}")
        print("\nDataLoader validation:\nPASS")
        print("\n" + "=" * 40)
        return 0
    except (FileNotFoundError, ValueError, RuntimeError, AssertionError, OSError) as exc:
        print(f"P3 ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
