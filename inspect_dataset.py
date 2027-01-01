"""P1 - Khảo sát cấu trúc và chất lượng dataset ảnh cử chỉ tay.

Script chỉ đọc dataset gốc và ghi kết quả vào thư mục outputs/.
"""

from __future__ import annotations

import argparse
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image, ImageOps, UnidentifiedImageError


SUPPORTED_EXTENSIONS = {".bmp", ".png", ".jpg", ".jpeg", ".tif", ".tiff", ".webp"}
GROUP_PATTERN = re.compile(r"-(train|complex|uniform)(?:\d|\b)", re.IGNORECASE)
GROUPS = ("train", "complex", "uniform", "unknown")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Kiểm tra dataset ảnh cử chỉ tay.")
    parser.add_argument("--dataset", type=Path, default=Path("dataset"), help="Thư mục dataset")
    parser.add_argument("--output", type=Path, default=Path("outputs"), help="Thư mục kết quả")
    parser.add_argument("--seed", type=int, default=42, help="Seed chọn ảnh mẫu")
    parser.add_argument("--samples-per-class", type=int, default=4, help="Số ảnh mẫu mỗi lớp")
    return parser.parse_args()


def image_files(folder: Path) -> list[Path]:
    return sorted(
        (path for path in folder.iterdir() if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS),
        key=lambda path: path.name.lower(),
    )


def class_folders(folder: Path) -> list[Path]:
    """Chỉ xem thư mục con có ảnh trực tiếp là class folder."""
    return sorted(
        (child for child in folder.iterdir() if child.is_dir() and image_files(child)),
        key=lambda path: path.name.lower(),
    )


def resolve_dataset_root(requested_root: Path) -> tuple[Path, list[str]]:
    """Chấp nhận một lớp wrapper như dataset/dataset mà không sửa dữ liệu gốc."""
    if not requested_root.exists():
        raise FileNotFoundError(f"Không tồn tại thư mục dataset: {requested_root}")
    if not requested_root.is_dir():
        raise NotADirectoryError(f"Đường dẫn dataset không phải thư mục: {requested_root}")

    current = requested_root
    warnings: list[str] = []
    for _ in range(3):
        if class_folders(current):
            return current, warnings
        children = sorted((item for item in current.iterdir() if item.is_dir()), key=lambda p: p.name.lower())
        if len(children) == 1:
            warnings.append(
                f"Không thấy class trực tiếp trong '{current}'; tự chuyển vào wrapper duy nhất '{children[0]}'."
            )
            current = children[0]
            continue
        break
    raise RuntimeError(
        f"Không tìm thấy class folder có ảnh trong '{requested_root}'. "
        "Mỗi class cần là một thư mục con chứa ảnh trực tiếp."
    )


def filename_group(filename: str) -> str:
    match = GROUP_PATTERN.search(filename)
    return match.group(1).lower() if match else "unknown"


def channel_count(mode: str) -> int:
    try:
        return int(Image.getmodebands(mode))
    except (KeyError, TypeError):
        return 0


def inspect_image(path: Path) -> dict[str, object]:
    """verify phát hiện file hỏng; lần mở thứ hai đọc metadata và pixel thật."""
    try:
        with Image.open(path) as image:
            image.verify()
        with Image.open(path) as image:
            image.load()
            width, height = image.size
            return {
                "valid": True,
                "error": "",
                "format": (image.format or path.suffix.lstrip(".")).lower(),
                "width": width,
                "height": height,
                "mode": image.mode,
                "channels": channel_count(image.mode),
            }
    except (UnidentifiedImageError, OSError, ValueError, SyntaxError) as exc:
        return {
            "valid": False,
            "error": f"{type(exc).__name__}: {exc}",
            "format": path.suffix.lstrip(".").lower() or "unknown",
            "width": None,
            "height": None,
            "mode": "unknown",
            "channels": None,
        }


def compact_counter(counter: Counter, limit: int = 5) -> str:
    if not counter:
        return ""
    return "; ".join(f"{key}:{count}" for key, count in counter.most_common(limit))


def build_statistics(records: list[dict[str, object]], classes: list[str]) -> pd.DataFrame:
    total = len(records)
    rows: list[dict[str, object]] = []
    for class_name in classes:
        subset = [row for row in records if row["class"] == class_name]
        valid = [row for row in subset if row["valid"]]
        widths = [int(row["width"]) for row in valid]
        heights = [int(row["height"]) for row in valid]
        sizes = Counter(f"{row['width']}x{row['height']}" for row in valid)
        rows.append(
            {
                "class": class_name,
                "total_images": len(subset),
                "percentage": round(100 * len(subset) / total, 2) if total else 0.0,
                "valid_images": len(valid),
                "corrupt_images": len(subset) - len(valid),
                "formats": compact_counter(Counter(str(row["format"]) for row in subset)),
                "modes": compact_counter(Counter(str(row["mode"]) for row in valid)),
                "channels": compact_counter(Counter(str(row["channels"]) for row in valid)),
                "min_width": min(widths, default=""),
                "max_width": max(widths, default=""),
                "min_height": min(heights, default=""),
                "max_height": max(heights, default=""),
                "common_sizes": compact_counter(sizes),
            }
        )
    valid_all = [row for row in records if row["valid"]]
    rows.append(
        {
            "class": "TOTAL",
            "total_images": total,
            "percentage": 100.0 if total else 0.0,
            "valid_images": len(valid_all),
            "corrupt_images": total - len(valid_all),
            "formats": compact_counter(Counter(str(row["format"]) for row in records)),
            "modes": compact_counter(Counter(str(row["mode"]) for row in valid_all)),
            "channels": compact_counter(Counter(str(row["channels"]) for row in valid_all)),
            "min_width": min((int(row["width"]) for row in valid_all), default=""),
            "max_width": max((int(row["width"]) for row in valid_all), default=""),
            "min_height": min((int(row["height"]) for row in valid_all), default=""),
            "max_height": max((int(row["height"]) for row in valid_all), default=""),
            "common_sizes": compact_counter(
                Counter(f"{row['width']}x{row['height']}" for row in valid_all)
            ),
        }
    )
    return pd.DataFrame(rows)


def save_distribution(records: list[dict[str, object]], classes: list[str], output_path: Path) -> None:
    counts = [sum(row["class"] == name for row in records) for name in classes]
    fig, ax = plt.subplots(figsize=(9, 5))
    bars = ax.bar(classes, counts, color="#4C78A8")
    ax.bar_label(bars, padding=3)
    ax.set(title="Phân bố số ảnh theo lớp", xlabel="Lớp", ylabel="Số ảnh")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def save_samples(
    records: list[dict[str, object]], classes: list[str], output_path: Path, seed: int, samples_per_class: int
) -> None:
    rng = random.Random(seed)
    chosen: dict[str, list[dict[str, object]]] = {}
    for class_name in classes:
        candidates = [row for row in records if row["class"] == class_name and row["valid"]]
        chosen[class_name] = rng.sample(candidates, min(samples_per_class, len(candidates)))

    columns = max((len(items) for items in chosen.values()), default=1)
    fig, axes = plt.subplots(len(classes), columns, figsize=(3 * columns, 2.7 * len(classes)), squeeze=False)
    for row_index, class_name in enumerate(classes):
        for column_index in range(columns):
            ax = axes[row_index][column_index]
            ax.axis("off")
            if column_index >= len(chosen[class_name]):
                continue
            record = chosen[class_name][column_index]
            try:
                with Image.open(Path(str(record["filepath"]))) as image:
                    shown = ImageOps.exif_transpose(image).convert("RGB")
                    ax.imshow(shown)
                ax.set_title(f"{class_name}\n{Path(str(record['filepath'])).name}", fontsize=8)
            except OSError as exc:
                ax.text(0.5, 0.5, f"Lỗi đọc ảnh\n{exc}", ha="center", va="center")
    fig.suptitle("Mẫu ngẫu nhiên theo lớp (seed cố định)", fontsize=14)
    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def format_group_table(group_counts: dict[str, Counter], classes: list[str]) -> str:
    header = f"{'class':<10}{'train':>10}{'complex':>10}{'uniform':>10}{'unknown':>10}"
    lines = [header, "-" * len(header)]
    for name in classes:
        lines.append(name.ljust(10) + "".join(f"{group_counts[name][group]:>10}" for group in GROUPS))
    return "\n".join(lines)


def write_report(
    output_path: Path,
    requested_root: Path,
    actual_root: Path,
    warnings: list[str],
    records: list[dict[str, object]],
    classes: list[str],
    group_counts: dict[str, Counter],
) -> None:
    valid = [row for row in records if row["valid"]]
    corrupt = [row for row in records if not row["valid"]]
    formats = Counter(str(row["format"]) for row in records)
    modes = Counter(str(row["mode"]) for row in valid)
    channels = Counter(str(row["channels"]) for row in valid)
    sizes = Counter(f"{row['width']}x{row['height']}" for row in valid)
    counts = Counter(str(row["class"]) for row in records)
    imbalance_ratio = max(counts.values()) / min(counts.values()) if counts and min(counts.values()) else float("inf")

    lines = [
        "BÁO CÁO DATASET AUDIT (P1)",
        "=" * 32,
        f"Dataset được yêu cầu: {requested_root}",
        f"Dataset root thực tế đã quét: {actual_root}",
        f"Số class: {len(classes)} ({', '.join(classes)})",
        f"Tổng số ảnh: {len(records)}",
        f"Ảnh hợp lệ: {len(valid)}",
        f"Ảnh corrupt/lỗi: {len(corrupt)}",
        f"Định dạng: {compact_counter(formats)}",
        f"Image mode: {compact_counter(modes)}",
        f"Số channel: {compact_counter(channels)}",
        f"Kích thước phổ biến: {compact_counter(sizes, 10)}",
        f"Min/max width: {min((int(r['width']) for r in valid), default='N/A')}/"
        f"{max((int(r['width']) for r in valid), default='N/A')}",
        f"Min/max height: {min((int(r['height']) for r in valid), default='N/A')}/"
        f"{max((int(r['height']) for r in valid), default='N/A')}",
        f"Tỷ lệ lớp lớn nhất/nhỏ nhất: {imbalance_ratio:.2f}x",
        "",
        "PHÂN BỐ CLASS",
    ]
    for name in classes:
        lines.append(f"- {name}: {counts[name]} ({100 * counts[name] / len(records):.2f}%)")
    lines.extend(["", "PHÂN TÍCH FILENAME", format_group_table(group_counts, classes)])
    lines.extend(
        [
            "",
            "Lưu ý: train/complex/uniform chỉ là metadata lấy từ filename; P1 không coi chúng là split.",
            "",
            "NHẬN XÉT THỊ GIÁC (xem outputs/dataset_samples.png để đối chiếu)",
            "- Tất cả file được mã hóa RGB 3 kênh, độ phân giải thấp; một số mẫu có nội dung gần grayscale.",
            "- Bàn tay/cẳng tay xuất hiện trong khung nhưng nhìn chung chưa được crop sát quanh bàn tay.",
            "- Ảnh chưa segmentation: nền và các vật thể/cảnh phía sau vẫn còn rõ.",
            "- Nền có cả cảnh trong nhà/ngoài trời và mức độ phức tạp khác nhau.",
            "- Hướng, vị trí và tỷ lệ bàn tay thay đổi; cần giữ ROI webcam tương thích với kiểu ảnh này.",
            "- Có dấu hiệu khác nhau về tay/người và điều kiện chụp, nhưng không thể xác minh danh tính người chỉ từ ảnh.",
            "- Nhóm complex và uniform có khác biệt nền có chủ đích; A không có hai nhóm này.",
            "  Đây mới là metadata/quan sát, không phải bằng chứng để tự động dùng làm validation hoặc test.",
            "",
            "CẢNH BÁO",
        ]
    )
    if warnings:
        lines.extend(f"- {warning}" for warning in warnings)
    else:
        lines.append("- Không có cảnh báo cấu trúc dataset.")
    empty_classes = [name for name in classes if counts[name] == 0]
    if empty_classes:
        lines.append(f"- Class rỗng: {', '.join(empty_classes)}")
    if corrupt:
        lines.append("- Danh sách ảnh lỗi:")
        lines.extend(f"  {row['filepath']}: {row['error']}" for row in corrupt)
    else:
        lines.append("- Không phát hiện ảnh corrupt.")
    lines.append("- Kiểm tra duplicate/hash và data leakage thuộc P2, chưa thực hiện trong P1.")
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    args = parse_args()
    try:
        actual_root, warnings = resolve_dataset_root(args.dataset)
        # Khi đã xác định dataset root, mọi thư mục con trực tiếp đều là class;
        # giữ cả thư mục rỗng để cảnh báo thay vì âm thầm bỏ qua.
        folders = sorted((item for item in actual_root.iterdir() if item.is_dir()), key=lambda p: p.name.lower())
        if not folders:
            raise RuntimeError("Không tìm thấy class folder nào có ảnh.")

        args.output.mkdir(parents=True, exist_ok=True)
        records: list[dict[str, object]] = []
        group_counts: dict[str, Counter] = defaultdict(Counter)
        for folder in folders:
            files = image_files(folder)
            if not files:
                warnings.append(f"Class folder rỗng: {folder}")
            print(f"Đang kiểm tra class {folder.name}: {len(files)} ảnh")
            for path in files:
                group = filename_group(path.name)
                result = inspect_image(path)
                records.append(
                    {"filepath": str(path), "class": folder.name, "original_group": group, **result}
                )
                group_counts[folder.name][group] += 1

        if not records:
            raise RuntimeError(f"Không tìm thấy ảnh hỗ trợ trong dataset root: {actual_root}")

        classes = [folder.name for folder in folders]
        statistics = build_statistics(records, classes)
        statistics.to_csv(args.output / "dataset_statistics.csv", index=False, encoding="utf-8-sig")
        save_distribution(records, classes, args.output / "class_distribution.png")
        save_samples(records, classes, args.output / "dataset_samples.png", args.seed, args.samples_per_class)
        write_report(
            args.output / "dataset_report.txt",
            args.dataset,
            actual_root,
            warnings,
            records,
            classes,
            group_counts,
        )

        print("\n" + format_group_table(group_counts, classes))
        print("\n" + statistics.to_string(index=False))
        print(f"\nĐã lưu kết quả vào: {args.output.resolve()}")
        print("P1 PASS" if statistics.iloc[-1]["corrupt_images"] == 0 else "P1 HOÀN TẤT CÓ CẢNH BÁO")
        return 0
    except (FileNotFoundError, NotADirectoryError, RuntimeError, PermissionError) as exc:
        print(f"LỖI: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
