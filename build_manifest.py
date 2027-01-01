"""P2 - Tạo manifest và báo cáo exact/near duplicate cho dataset."""

from __future__ import annotations

import argparse
import hashlib
import itertools
import logging
import re
import sys
from collections import defaultdict
from pathlib import Path

import imagehash
import pandas as pd
from PIL import Image, UnidentifiedImageError


EXPECTED_CLASSES = ["A", "B", "C", "Five", "Point", "V"]
EXPECTED_TOTAL = 5434
SUPPORTED_EXTENSIONS = {".bmp", ".png", ".jpg", ".jpeg", ".tif", ".tiff", ".webp"}
# Hai pHash 64-bit cách nhau tối đa 4 bit được xem là near-duplicate candidate.
NEAR_DUPLICATE_THRESHOLD = 4
NAME_PATTERN = re.compile(r"-(train|complex|uniform)(\d+)", re.IGNORECASE)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Tạo manifest và kiểm tra duplicate.")
    parser.add_argument("--dataset", type=Path, default=Path("dataset"))
    parser.add_argument("--output", type=Path, default=Path("outputs"))
    return parser.parse_args()


def validate_dataset_root(root: Path) -> list[Path]:
    if not root.exists():
        raise FileNotFoundError(f"Không tồn tại dataset root: {root}")
    if not root.is_dir():
        raise NotADirectoryError(f"Dataset root không phải thư mục: {root}")
    missing = [name for name in EXPECTED_CLASSES if not (root / name).is_dir()]
    if missing:
        raise RuntimeError(f"Thiếu class folder: {', '.join(missing)}")
    folders = [root / name for name in EXPECTED_CLASSES]
    empty = [folder.name for folder in folders if not any(p.is_file() for p in folder.iterdir())]
    if empty:
        raise RuntimeError(f"Class folder rỗng: {', '.join(empty)}")
    extra = sorted(p.name for p in root.iterdir() if p.is_dir() and p.name not in EXPECTED_CLASSES)
    if extra:
        logging.warning("Bỏ qua thư mục không thuộc 6 class: %s", ", ".join(extra))
    return folders


def relative_path(path: Path) -> str:
    try:
        return path.resolve().relative_to(Path.cwd().resolve()).as_posix()
    except ValueError:
        return path.as_posix()


def hash_file(path: Path) -> tuple[str, str]:
    md5 = hashlib.md5()  # MD5 chỉ dùng đối chiếu, SHA256 dùng xác định exact duplicate.
    sha256 = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            md5.update(block)
            sha256.update(block)
    return md5.hexdigest(), sha256.hexdigest()


def parse_filename(filename: str) -> tuple[str, int | None]:
    match = NAME_PATTERN.search(filename)
    if not match:
        return "unknown", None
    return match.group(1).lower(), int(match.group(2))


def inspect_one(path: Path, class_name: str) -> dict[str, object]:
    try:
        md5, sha256 = hash_file(path)
        with Image.open(path) as image:
            image.load()
            width, height = image.size
            channels = int(Image.getmodebands(image.mode))
            phash = str(imagehash.phash(image))
    except (OSError, ValueError, SyntaxError, UnidentifiedImageError) as exc:
        raise RuntimeError(f"Không thể đọc/hash ảnh '{path}': {exc}") from exc
    original_group, numeric_index = parse_filename(path.name)
    return {
        "filepath": relative_path(path),
        "class_name": class_name,
        "filename": path.name,
        "original_group": original_group,
        "numeric_index": numeric_index,
        "width": width,
        "height": height,
        "channels": channels,
        "file_size": path.stat().st_size,
        "md5": md5,
        "sha256": sha256,
        "phash": phash,
    }


class BKTree:
    """BK-tree cho Hamming distance, tìm candidate pHash mà không quét mọi cặp."""

    def __init__(self) -> None:
        self.root: dict | None = None

    @staticmethod
    def distance(left: int, right: int) -> int:
        return (left ^ right).bit_count()

    def add(self, value: int) -> None:
        if self.root is None:
            self.root = {"value": value, "children": {}}
            return
        node = self.root
        while True:
            distance = self.distance(value, node["value"])
            if distance == 0:
                return
            child = node["children"].get(distance)
            if child is None:
                node["children"][distance] = {"value": value, "children": {}}
                return
            node = child

    def query(self, value: int, threshold: int) -> list[tuple[int, int]]:
        if self.root is None:
            return []
        result: list[tuple[int, int]] = []
        stack = [self.root]
        while stack:
            node = stack.pop()
            distance = self.distance(value, node["value"])
            if distance <= threshold:
                result.append((node["value"], distance))
            lower, upper = distance - threshold, distance + threshold
            stack.extend(child for edge, child in node["children"].items() if lower <= edge <= upper)
        return result


def exact_duplicate_rows(manifest: pd.DataFrame) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for sha256, group in manifest.groupby("sha256", sort=True):
        if len(group) < 2:
            continue
        records = group.to_dict("records")
        for left, right in itertools.combinations(records, 2):
            same_class = left["class_name"] == right["class_name"]
            rows.append(
                {
                    "hash": sha256,
                    "image1": left["filepath"],
                    "image2": right["filepath"],
                    "class1": left["class_name"],
                    "class2": right["class_name"],
                    "duplicate_type": "same_class" if same_class else "cross_class",
                    "severity": "WARNING" if same_class else "CRITICAL",
                }
            )
    return rows


def near_duplicate_rows(manifest: pd.DataFrame) -> list[dict[str, object]]:
    tree = BKTree()
    hash_to_indices: dict[int, list[int]] = defaultdict(list)
    rows: list[dict[str, object]] = []
    records = manifest.to_dict("records")
    for index, record in enumerate(records):
        value = int(str(record["phash"]), 16)
        for candidate_hash, distance in tree.query(value, NEAR_DUPLICATE_THRESHOLD):
            for other_index in hash_to_indices[candidate_hash]:
                other = records[other_index]
                # Exact byte duplicates đã có báo cáo riêng.
                if record["sha256"] == other["sha256"]:
                    continue
                rows.append(
                    {
                        "image1": other["filepath"],
                        "image2": record["filepath"],
                        "class1": other["class_name"],
                        "class2": record["class_name"],
                        "hash_distance": distance,
                    }
                )
        if not hash_to_indices[value]:
            tree.add(value)
        hash_to_indices[value].append(index)
    return rows


def add_possible_sequences(manifest: pd.DataFrame) -> pd.DataFrame:
    """Nhóm index liên tiếp; đây chỉ là dấu hiệu tương quan thời gian, không phải video ID."""
    result = manifest[["filepath", "class_name", "original_group", "numeric_index"]].copy()
    result["sequence_group"] = ""
    result["possible_temporal_correlation"] = False
    sequence_number = 0
    for (class_name, original_group), group in result.dropna(subset=["numeric_index"]).groupby(
        ["class_name", "original_group"], sort=False
    ):
        ordered = group.sort_values(["numeric_index", "filepath"])
        block: list[int] = []
        previous: int | None = None
        for row_index, row in ordered.iterrows():
            current = int(row["numeric_index"])
            if previous is not None and current - previous > 1:
                sequence_number = _mark_sequence(result, block, class_name, original_group, sequence_number)
                block = []
            block.append(row_index)
            previous = current
        sequence_number = _mark_sequence(result, block, class_name, original_group, sequence_number)
    return result


def _mark_sequence(
    frame: pd.DataFrame, indices: list[int], class_name: str, original_group: str, number: int
) -> int:
    if not indices:
        return number
    number += 1
    label = f"possible_seq_{number:04d}_{class_name}_{original_group}"
    frame.loc[indices, "sequence_group"] = label
    frame.loc[indices, "possible_temporal_correlation"] = len(indices) >= 2
    return number


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    args = parse_args()
    try:
        folders = validate_dataset_root(args.dataset)
        args.output.mkdir(parents=True, exist_ok=True)
        rows: list[dict[str, object]] = []
        for folder in folders:
            files = sorted(
                (p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS),
                key=lambda p: p.name.lower(),
            )
            if not files:
                raise RuntimeError(f"Không có ảnh hỗ trợ trong class: {folder.name}")
            logging.info("Hash class %s: %d ảnh", folder.name, len(files))
            rows.extend(inspect_one(path, folder.name) for path in files)

        manifest = pd.DataFrame(rows)
        if len(manifest) != EXPECTED_TOTAL:
            logging.warning("Manifest có %d row, khác số kỳ vọng %d.", len(manifest), EXPECTED_TOTAL)
        manifest.to_csv(args.output / "dataset_manifest.csv", index=False, encoding="utf-8-sig")

        exact_columns = ["hash", "image1", "image2", "class1", "class2", "duplicate_type", "severity"]
        exact = pd.DataFrame(exact_duplicate_rows(manifest), columns=exact_columns)
        exact.to_csv(args.output / "exact_duplicates.csv", index=False, encoding="utf-8-sig")

        logging.info("Tìm near-duplicate bằng BK-tree (threshold=%d)...", NEAR_DUPLICATE_THRESHOLD)
        near_columns = ["image1", "image2", "class1", "class2", "hash_distance"]
        near = pd.DataFrame(near_duplicate_rows(manifest), columns=near_columns)
        near.to_csv(args.output / "near_duplicates.csv", index=False, encoding="utf-8-sig")

        sequence = add_possible_sequences(manifest)
        sequence.to_csv(args.output / "sequence_analysis.csv", index=False, encoding="utf-8-sig")

        cross = int((exact["duplicate_type"] == "cross_class").sum()) if not exact.empty else 0
        print(f"Manifest: {len(manifest)} ảnh, {manifest['class_name'].nunique()} class")
        print(f"Exact duplicate pairs: {len(exact)} (cross-class: {cross})")
        print(f"Near-duplicate pairs: {len(near)} (pHash distance <= {NEAR_DUPLICATE_THRESHOLD})")
        if cross:
            print("CRITICAL: Có exact duplicate khác class; không tự sửa label.")
        print("BUILD MANIFEST PASS")
        return 0
    except (FileNotFoundError, NotADirectoryError, RuntimeError, PermissionError) as exc:
        logging.error("%s", exc)
        return 1


if __name__ == "__main__":
    sys.exit(main())
