"""P2 - Kiểm tra độc lập tính đúng đắn, leakage và reproducibility của split."""

from __future__ import annotations

import argparse
import logging
import sys
from collections import Counter
from pathlib import Path

import pandas as pd

from build_manifest import EXPECTED_CLASSES, EXPECTED_TOTAL
from prepare_dataset import (
    RATIOS,
    SEED,
    SPLITS,
    create_split_mapping,
    load_inputs,
    mapping_digest,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Validate data_split.csv của P2.")
    parser.add_argument("--split-file", type=Path, default=Path("data_split.csv"))
    parser.add_argument("--manifest", type=Path, default=Path("outputs/dataset_manifest.csv"))
    parser.add_argument("--exact", type=Path, default=Path("outputs/exact_duplicates.csv"))
    parser.add_argument("--near", type=Path, default=Path("outputs/near_duplicates.csv"))
    parser.add_argument("--sequence", type=Path, default=Path("outputs/sequence_analysis.csv"))
    parser.add_argument("--seed", type=int, default=SEED)
    return parser.parse_args()


def fail_if(condition: bool, message: str, errors: list[str]) -> None:
    if condition:
        errors.append(message)


def count_crossings(pairs: pd.DataFrame, mapping: dict[str, str]) -> tuple[int, Counter]:
    counts: Counter = Counter()
    total = 0
    for row in pairs.itertuples(index=False):
        left, right = mapping[str(row.image1)], mapping[str(row.image2)]
        if left == right:
            continue
        total += 1
        counts["-".join(sorted((left, right)))] += 1
    return total, counts


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    args = parse_args()
    errors: list[str] = []
    try:
        manifest, exact, near, _ = load_inputs(args.manifest, args.exact, args.near, args.sequence)
        if not args.split_file.exists():
            raise FileNotFoundError(f"Không tồn tại split file: {args.split_file}")
        try:
            split = pd.read_csv(args.split_file)
        except (OSError, pd.errors.ParserError, UnicodeDecodeError) as exc:
            raise RuntimeError(f"Không đọc được '{args.split_file}': {exc}") from exc

        required = {
            "filepath", "class_name", "original_group", "width", "height", "sha256", "phash",
            "sequence_group", "duplicate_group", "split",
        }
        missing_columns = sorted(required - set(split.columns))
        if missing_columns:
            raise RuntimeError(f"data_split.csv thiếu cột: {', '.join(missing_columns)}")

        fail_if(len(split) != EXPECTED_TOTAL, f"Tổng sample={len(split)}, kỳ vọng {EXPECTED_TOTAL}.", errors)
        fail_if(split["filepath"].duplicated().any(), "Có filepath trùng trong data_split.csv.", errors)
        fail_if(split[list(required - {"sequence_group"})].isna().any().any(), "Có missing value quan trọng.", errors)
        fail_if(set(split["split"].astype(str)) != set(SPLITS), "Split value phải đúng train/val/test.", errors)
        fail_if(set(split["class_name"].astype(str)) != set(EXPECTED_CLASSES), "Danh sách class không đúng.", errors)

        manifest_paths = set(manifest["filepath"].astype(str))
        split_paths = set(split["filepath"].astype(str))
        fail_if(split_paths != manifest_paths, "Tập filepath trong split khác manifest.", errors)
        for row in split.itertuples(index=False):
            path = Path(str(row.filepath))
            if not path.is_file():
                errors.append(f"File không tồn tại: {path}")
            elif path.parent.name != str(row.class_name):
                errors.append(f"Class không khớp folder: {path} != {row.class_name}")

        # Đối chiếu hash/class với manifest để phát hiện CSV bị sửa sai.
        reference = manifest.set_index("filepath")[["class_name", "sha256", "phash"]].astype(str)
        current = split.set_index("filepath")[["class_name", "sha256", "phash"]].astype(str)
        if set(reference.index) == set(current.index):
            fail_if(not reference.sort_index().equals(current.sort_index()), "Class/hash khác dataset manifest.", errors)

        table = pd.crosstab(split["class_name"], split["split"]).reindex(
            index=EXPECTED_CLASSES, columns=SPLITS, fill_value=0
        )
        for class_name in EXPECTED_CLASSES:
            for split_name in SPLITS:
                fail_if(table.loc[class_name, split_name] == 0, f"Class {class_name} thiếu ở {split_name}.", errors)
        for split_name in SPLITS:
            actual_ratio = float((split["split"] == split_name).mean())
            fail_if(
                abs(actual_ratio - RATIOS[split_name]) > 0.03,
                f"Tỷ lệ {split_name}={actual_ratio:.2%} lệch quá 3 điểm %.",
                errors,
            )

        mapping = dict(zip(split["filepath"].astype(str), split["split"].astype(str)))
        exact_crossings, exact_by_pair = count_crossings(exact, mapping)
        near_crossings, near_by_pair = count_crossings(near, mapping)
        fail_if(exact_crossings > 0, f"Có {exact_crossings} exact duplicate crossing split.", errors)
        # Group-aware P2 phải giữ cả near-duplicate component cùng split.
        fail_if(near_crossings > 0, f"Có {near_crossings} near-duplicate crossing split.", errors)
        cross_class_exact = int((exact["duplicate_type"] == "cross_class").sum()) if not exact.empty else 0
        fail_if(cross_class_exact > 0, f"CRITICAL: {cross_class_exact} exact duplicate khác class.", errors)

        expected_mapping, _, _ = create_split_mapping(manifest, exact, near, args.seed)
        reproducible = mapping == expected_mapping
        fail_if(not reproducible, "Mapping không tái lập được với seed=42.", errors)

        totals = split["split"].value_counts()
        class_totals = split["class_name"].value_counts()
        if errors:
            print("VALIDATION FAIL")
            for error in errors[:30]:
                print(f"- {error}")
            if len(errors) > 30:
                print(f"- ... và {len(errors) - 30} lỗi khác")
            return 1

        print("=" * 40)
        print("P2 PASS")
        print("=" * 40)
        print(f"\nDataset:\n{len(split)} images\n\nClasses:\n{len(EXPECTED_CLASSES)}")
        for name in EXPECTED_CLASSES:
            print(f"\n{name}:\n{class_totals[name]}")
        print("\nSplit strategy:\nGroup-aware exact + pHash near-duplicate components")
        for key, label in (("train", "Train"), ("val", "Validation"), ("test", "Test")):
            print(f"\n{label}:\n{totals[key]} ({100 * totals[key] / len(split):.2f}%)")
        print(f"\nExact duplicates:\n{len(exact)}")
        print(f"\nCross-class exact duplicates:\n{cross_class_exact}")
        print(f"\nExact duplicate leakage:\n{exact_crossings}")
        print(f"\nNear duplicates:\n{len(near)}")
        print(f"\nNear-duplicate crossing split:\n{near_crossings}")
        print(
            "\nNear crossing breakdown:\n"
            f"train-val={near_by_pair['train-val']}, train-test={near_by_pair['test-train']}, "
            f"val-test={near_by_pair['test-val']}"
        )
        print("\nSequence correlation:\nPossible từ numeric index; không có subject/video ID, không dùng làm split group.")
        print("\nValidation:\nPASS")
        print(f"\nReproducibility:\nPASS ({mapping_digest(mapping)})")
        print("\n" + "=" * 40)
        return 0
    except (FileNotFoundError, RuntimeError, PermissionError, KeyError, ValueError) as exc:
        logging.error("%s", exc)
        return 1


if __name__ == "__main__":
    sys.exit(main())
