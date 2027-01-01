"""P2 - Tạo split group-aware 70/15/15 từ dataset manifest."""

from __future__ import annotations

import argparse
import hashlib
import logging
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from build_manifest import EXPECTED_CLASSES, EXPECTED_TOTAL, NEAR_DUPLICATE_THRESHOLD


SPLITS = ("train", "val", "test")
RATIOS = {"train": 0.70, "val": 0.15, "test": 0.15}
SEED = 42


class DisjointSet:
    def __init__(self, values: list[str]) -> None:
        self.parent = {value: value for value in values}
        self.rank = {value: 0 for value in values}

    def find(self, value: str) -> str:
        parent = self.parent[value]
        if parent != value:
            self.parent[value] = self.find(parent)
        return self.parent[value]

    def union(self, left: str, right: str) -> None:
        root_left, root_right = self.find(left), self.find(right)
        if root_left == root_right:
            return
        if self.rank[root_left] < self.rank[root_right]:
            root_left, root_right = root_right, root_left
        self.parent[root_right] = root_left
        if self.rank[root_left] == self.rank[root_right]:
            self.rank[root_left] += 1


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Tạo train/val/test split group-aware.")
    parser.add_argument("--manifest", type=Path, default=Path("outputs/dataset_manifest.csv"))
    parser.add_argument("--exact", type=Path, default=Path("outputs/exact_duplicates.csv"))
    parser.add_argument("--near", type=Path, default=Path("outputs/near_duplicates.csv"))
    parser.add_argument("--sequence", type=Path, default=Path("outputs/sequence_analysis.csv"))
    parser.add_argument("--output", type=Path, default=Path("data_split.csv"))
    parser.add_argument("--report-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--seed", type=int, default=SEED)
    return parser.parse_args()


def read_csv_required(path: Path, columns: set[str]) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Không tồn tại file bắt buộc: {path}")
    try:
        frame = pd.read_csv(path)
    except (OSError, pd.errors.ParserError, UnicodeDecodeError) as exc:
        raise RuntimeError(f"Không đọc được CSV '{path}': {exc}") from exc
    missing = sorted(columns - set(frame.columns))
    if missing:
        raise RuntimeError(f"CSV '{path}' thiếu cột: {', '.join(missing)}")
    return frame


def load_inputs(
    manifest_path: Path, exact_path: Path, near_path: Path, sequence_path: Path
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    manifest = read_csv_required(
        manifest_path,
        {"filepath", "class_name", "original_group", "width", "height", "sha256", "phash"},
    )
    exact = read_csv_required(
        exact_path, {"image1", "image2", "class1", "class2", "duplicate_type"}
    )
    near = read_csv_required(near_path, {"image1", "image2", "class1", "class2", "hash_distance"})
    sequence = read_csv_required(sequence_path, {"filepath", "sequence_group"})
    if len(manifest) != EXPECTED_TOTAL:
        raise RuntimeError(f"Manifest có {len(manifest)} ảnh; kỳ vọng {EXPECTED_TOTAL}.")
    classes = set(manifest["class_name"].astype(str))
    if classes != set(EXPECTED_CLASSES):
        raise RuntimeError(f"Class trong manifest không đúng: {sorted(classes)}")
    if manifest["filepath"].duplicated().any():
        raise RuntimeError("Manifest có filepath trùng lặp.")
    if manifest[list({"filepath", "class_name", "sha256", "phash"})].isna().any().any():
        raise RuntimeError("Manifest có missing value ở cột quan trọng.")
    return manifest, exact, near, sequence


def build_components(
    manifest: pd.DataFrame, exact: pd.DataFrame, near: pd.DataFrame
) -> tuple[dict[str, str], list[dict[str, object]]]:
    paths = manifest["filepath"].astype(str).tolist()
    known = set(paths)
    dsu = DisjointSet(paths)
    for frame, label in ((exact, "exact"), (near, "near")):
        for row in frame.itertuples(index=False):
            left, right = str(row.image1), str(row.image2)
            if left not in known or right not in known:
                raise RuntimeError(f"{label} duplicate tham chiếu filepath không có trong manifest: {left}, {right}")
            dsu.union(left, right)

    root_members: dict[str, list[str]] = defaultdict(list)
    for path in paths:
        root_members[dsu.find(path)].append(path)
    ordered_roots = sorted(root_members, key=lambda root: min(root_members[root]))
    root_to_id = {root: f"dup_group_{index:05d}" for index, root in enumerate(ordered_roots, 1)}
    path_to_group = {path: root_to_id[dsu.find(path)] for path in paths}

    class_lookup = manifest.set_index("filepath")["class_name"].astype(str).to_dict()
    components: list[dict[str, object]] = []
    for root in ordered_roots:
        members = sorted(root_members[root])
        components.append(
            {
                "group_id": root_to_id[root],
                "members": members,
                "size": len(members),
                "class_counts": Counter(class_lookup[path] for path in members),
            }
        )
    return path_to_group, components


def _allocation_score(
    counts: dict[str, Counter], totals: Counter, class_totals: Counter
) -> float:
    score = 0.0
    for split in SPLITS:
        for class_name in EXPECTED_CLASSES:
            target = RATIOS[split] * class_totals[class_name]
            difference = counts[split][class_name] - target
            score += (difference / max(target, 1.0)) ** 2
            if difference > 0:
                score += 2.0 * (difference / max(target, 1.0)) ** 2
        total_target = RATIOS[split] * sum(class_totals.values())
        score += ((totals[split] - total_target) / total_target) ** 2
    return score


def create_split_mapping(
    manifest: pd.DataFrame, exact: pd.DataFrame, near: pd.DataFrame, seed: int = SEED
) -> tuple[dict[str, str], dict[str, str], list[dict[str, object]]]:
    """Nhóm mọi exact/near edge trước; randomized greedy vẫn deterministic theo seed."""
    path_to_group, components = build_components(manifest, exact, near)
    class_totals = Counter(manifest["class_name"].astype(str))
    best_score = float("inf")
    best_assignment: dict[str, str] = {}

    # Nhiều restart giúp tỷ lệ class sát target dù component có kích thước khác nhau.
    for restart in range(80):
        rng = random.Random(seed + restart)
        ordered = components.copy()
        rng.shuffle(ordered)
        ordered.sort(key=lambda item: -int(item["size"]))
        counts = {split: Counter() for split in SPLITS}
        totals: Counter = Counter()
        assignment: dict[str, str] = {}
        for component in ordered:
            candidates = list(SPLITS)
            rng.shuffle(candidates)
            candidate_scores: list[tuple[float, str]] = []
            for split in candidates:
                counts[split].update(component["class_counts"])
                totals[split] += int(component["size"])
                candidate_scores.append((_allocation_score(counts, totals, class_totals), split))
                counts[split].subtract(component["class_counts"])
                totals[split] -= int(component["size"])
            _, chosen = min(candidate_scores, key=lambda item: item[0])
            assignment[str(component["group_id"])] = chosen
            counts[chosen].update(component["class_counts"])
            totals[chosen] += int(component["size"])
        score = _allocation_score(counts, totals, class_totals)
        if score < best_score:
            best_score, best_assignment = score, assignment

    mapping = {path: best_assignment[group_id] for path, group_id in path_to_group.items()}
    return mapping, path_to_group, components


def mapping_digest(mapping: dict[str, str]) -> str:
    content = "\n".join(f"{path},{mapping[path]}" for path in sorted(mapping))
    return hashlib.sha256(content.encode("utf-8")).hexdigest()


def crossing_pairs(frame: pd.DataFrame, mapping: dict[str, str]) -> pd.DataFrame:
    if frame.empty:
        return frame.copy()
    mask = frame.apply(lambda row: mapping[str(row["image1"])] != mapping[str(row["image2"])], axis=1)
    return frame[mask]


def save_plot(split_frame: pd.DataFrame, output_path: Path) -> None:
    table = pd.crosstab(split_frame["class_name"], split_frame["split"]).reindex(
        index=EXPECTED_CLASSES, columns=SPLITS, fill_value=0
    )
    axis = table.rename(columns={"train": "Train", "val": "Validation", "test": "Test"}).plot(
        kind="bar", figsize=(10, 6), color=["#4C78A8", "#F58518", "#54A24B"]
    )
    axis.set_title("Phân bố class theo train/validation/test")
    axis.set_xlabel("Class")
    axis.set_ylabel("Số ảnh")
    axis.legend(title="Split")
    axis.grid(axis="y", alpha=0.25)
    axis.figure.tight_layout()
    axis.figure.savefig(output_path, dpi=160)
    plt.close(axis.figure)


def write_report(
    path: Path,
    split_frame: pd.DataFrame,
    exact: pd.DataFrame,
    near: pd.DataFrame,
    components: list[dict[str, object]],
    reproducible: bool,
) -> None:
    counts = pd.crosstab(split_frame["class_name"], split_frame["split"]).reindex(
        index=EXPECTED_CLASSES, columns=SPLITS, fill_value=0
    )
    totals = split_frame["split"].value_counts()
    exact_cross = int((exact["duplicate_type"] == "cross_class").sum()) if not exact.empty else 0
    exact_same = len(exact) - exact_cross
    exact_leak = len(crossing_pairs(exact, dict(zip(split_frame.filepath, split_frame.split))))
    near_leak = len(crossing_pairs(near, dict(zip(split_frame.filepath, split_frame.split))))
    near_cross_class = int((near["class1"] != near["class2"]).sum()) if not near.empty else 0
    non_singletons = sum(int(component["size"]) > 1 for component in components)
    largest = max((int(component["size"]) for component in components), default=0)

    lines = [
        "DATASET SUMMARY",
        "=" * 40,
        "Dataset root: dataset/",
        f"Total images: {len(split_frame)}",
        f"Classes: {', '.join(EXPECTED_CLASSES)}",
    ]
    lines.extend(f"{name}: {(split_frame['class_name'] == name).sum()}" for name in EXPECTED_CLASSES)
    lines.extend(
        [
            "",
            "DUPLICATE ANALYSIS",
            "=" * 40,
            f"Exact duplicate pairs: {len(exact)}",
            f"Same-class exact duplicate pairs: {exact_same}",
            f"Cross-class exact duplicate pairs: {exact_cross}",
            f"Near-duplicate pairs: {len(near)}",
            f"Cross-class near-duplicate pairs: {near_cross_class}",
            f"Near-duplicate threshold: pHash Hamming distance <= {NEAR_DUPLICATE_THRESHOLD}",
            "",
            "SEQUENCE ANALYSIS",
            "=" * 40,
            "Possible temporal correlation: Có; filename có các numeric index liên tiếp.",
            "Method: nhóm mô tả các index liên tiếp theo class + original_group.",
            "Limitation: index không chứng minh cùng video/người, nên sequence_group suy luận không dùng để split.",
            "",
            "SPLIT STRATEGY",
            "=" * 40,
            "Group-aware split.",
            "Mọi connected component tạo bởi exact duplicate và pHash near-duplicate được giữ cùng split.",
            f"Có {len(components)} component; {non_singletons} component nhiều ảnh; lớn nhất {largest} ảnh.",
            "Phân bổ greedy nhiều lần với seed=42, tối ưu tỷ lệ class và tổng 70/15/15.",
            "",
            "SPLIT SIZE",
            "=" * 40,
        ]
    )
    for split, label in (("train", "Train"), ("val", "Validation"), ("test", "Test")):
        value = int(totals.get(split, 0))
        lines.append(f"{label}: {value} ({100 * value / len(split_frame):.2f}%)")
    lines.extend(["", "PER-CLASS DISTRIBUTION", "=" * 40])
    for name in EXPECTED_CLASSES:
        lines.append(
            f"{name}: train={counts.loc[name, 'train']}, val={counts.loc[name, 'val']}, "
            f"test={counts.loc[name, 'test']}"
        )
    lines.extend(
        [
            "",
            "DATA LEAKAGE CHECK",
            "=" * 40,
            f"Filepath leakage: {int(split_frame['filepath'].duplicated().sum())}",
            f"Exact duplicate leakage: {exact_leak}",
            f"Near-duplicate crossing split: {near_leak}",
            "",
            "WARNINGS",
            "=" * 40,
            f"- Có {near_cross_class} near-duplicate pair khác class; pHash similarity không tự động có nghĩa sai nhãn.",
            "- original_group train/complex/uniform chỉ là metadata, không dùng làm split.",
            "",
            "LIMITATIONS",
            "=" * 40,
            "- Dataset không có subject ID hoặc video ID.",
            "- Không thể đảm bảo subject-independent evaluation.",
            "- Sequence chỉ suy luận từ filename/pHash; không giả tạo subject ID.",
            f"- Reproducibility seed=42: {'PASS' if reproducible else 'FAIL'}.",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    args = parse_args()
    try:
        manifest, exact, near, sequence = load_inputs(args.manifest, args.exact, args.near, args.sequence)
        cross_exact = int((exact["duplicate_type"] == "cross_class").sum()) if not exact.empty else 0
        if cross_exact:
            raise RuntimeError(
                f"CRITICAL: Có {cross_exact} exact duplicate khác class. Đã báo trong exact_duplicates.csv; "
                "không tạo split cho đến khi người dùng xem xét label."
            )

        mapping, path_to_group, components = create_split_mapping(manifest, exact, near, args.seed)
        mapping_again, _, _ = create_split_mapping(manifest, exact, near, args.seed)
        reproducible = mapping == mapping_again and mapping_digest(mapping) == mapping_digest(mapping_again)
        if not reproducible:
            raise RuntimeError("Split không reproducible với cùng seed.")

        sequence_lookup = sequence.set_index("filepath")["sequence_group"].fillna("").astype(str).to_dict()
        output = manifest[
            ["filepath", "class_name", "original_group", "width", "height", "sha256", "phash"]
        ].copy()
        output["sequence_group"] = output["filepath"].map(sequence_lookup).fillna("")
        output["duplicate_group"] = output["filepath"].map(path_to_group)
        output["split"] = output["filepath"].map(mapping)
        if output["split"].isna().any():
            raise RuntimeError("Có ảnh chưa được gán split.")
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.report_dir.mkdir(parents=True, exist_ok=True)
        output.to_csv(args.output, index=False, encoding="utf-8-sig")
        save_plot(output, args.report_dir / "split_distribution.png")
        write_report(args.report_dir / "split_report.txt", output, exact, near, components, reproducible)

        table = pd.crosstab(output["class_name"], output["split"]).reindex(
            index=EXPECTED_CLASSES, columns=SPLITS, fill_value=0
        )
        table["total"] = table.sum(axis=1)
        print(table.to_string())
        totals = output["split"].value_counts()
        print(f"\nStrategy: group-aware exact + pHash components")
        for split in SPLITS:
            print(f"{split}: {totals[split]} ({100 * totals[split] / len(output):.2f}%)")
        print(f"Mapping SHA256: {mapping_digest(mapping)}")
        print("Reproducibility: PASS")
        print("PREPARE DATASET PASS")
        return 0
    except (FileNotFoundError, RuntimeError, PermissionError, KeyError, ValueError) as exc:
        logging.error("%s", exc)
        return 1


if __name__ == "__main__":
    sys.exit(main())
