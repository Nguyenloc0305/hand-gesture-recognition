"""Freeze temporal calibration split and precompute frozen-P8/P14 inputs."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
import torch

from src.calibration_utils import SPLIT, TARGETS, ensure_structure, load_manifest, temporal_split
from src.geometric_features_pool import FEATURE_POOL_NAMES
from src.inference import _build_model, _load_checkpoint
from src.model import forward_logits, get_device
from src.preprocessing import get_eval_transform
from src.utils import CLASS_NAMES, CLASS_TO_IDX, DEFAULT_IMAGE_SIZE


OUT = Path("outputs/p15")


def main() -> int:
    ensure_structure(); manifest = load_manifest()
    audit_path = OUT / "calibration_sample_audit.csv"
    if not audit_path.is_file(): raise RuntimeError("Run audit_live_calibration.py before preparation.")
    audit = pd.read_csv(audit_path)
    audit_valid = audit.valid if pd.api.types.is_bool_dtype(audit.valid) else audit.valid.astype(str).str.lower().eq("true")
    if set(audit.sample_id.astype(str)) != set(manifest.sample_id.astype(str)) or not audit_valid.all():
        raise RuntimeError("Calibration audit is stale or contains invalid samples.")
    counts = manifest.class_name.value_counts().reindex(CLASS_NAMES, fill_value=0)
    short = {name: int(TARGETS[name]-counts[name]) for name in CLASS_NAMES if counts[name] < TARGETS[name]}
    if short: raise RuntimeError(f"Calibration targets incomplete: {short}")
    if SPLIT.is_file():
        split = pd.read_csv(SPLIT)
        if set(split.sample_id.astype(str)) != set(manifest.sample_id.astype(str)):
            raise RuntimeError("Frozen split exists but sample IDs changed; refusing to resplit.")
        print("Reuse frozen temporal/group split.")
    else:
        split = temporal_split(manifest, chunk_size=15, seed=42); split.to_csv(SPLIT, index=False, encoding="utf-8-sig")
    if set(split.cal_split) != {"train", "val"} or split.groupby("group_id").cal_split.nunique().max() != 1:
        raise RuntimeError("Temporal group leakage detected.")
    selected = json.loads(Path("outputs/p14/selected_features_15.json").read_text(encoding="utf-8"))
    scaler = json.loads(Path("outputs/p14/feature_pool_scaler_30.json").read_text(encoding="utf-8"))
    indices = selected["selected_indices_in_pool30"]
    if len(indices) != 15 or scaler["fit_split"] != "train": raise RuntimeError("Frozen P14 feature policy mismatch.")
    merged = manifest.merge(split, on=["sample_id", "class_name"], validate="one_to_one")
    device = get_device(); roi_meta = _load_checkpoint(Path("models/p8/best_roi_model.pth"), device)
    if roi_meta.get("class_to_idx") != CLASS_TO_IDX or not roi_meta.get("roi_enabled"): raise RuntimeError("P8 checkpoint mismatch.")
    model = _build_model(roi_meta, device); model.eval()
    for parameter in model.parameters(): parameter.requires_grad = False
    transform = get_eval_transform(DEFAULT_IMAGE_SIZE); mean, std = np.asarray(scaler["mean"], np.float32), np.asarray(scaler["std"], np.float32)
    for split_name in ("train", "val"):
        rows = merged[merged.cal_split.eq(split_name)].reset_index(drop=True); logits = []
        for start in range(0, len(rows), 64):
            tensors = []
            for path in rows.iloc[start:start+64].roi_path:
                with Image.open(path) as image: tensors.append(transform(image.convert("RGB")))
            with torch.inference_mode(): logits.append(forward_logits(model, torch.stack(tensors).to(device)).cpu().numpy())
        pool = rows[FEATURE_POOL_NAMES].to_numpy(np.float32); geometry = ((pool-mean)/(std+float(scaler["epsilon"])))[:, indices]
        labels = rows.class_name.map(CLASS_TO_IDX).to_numpy(np.int64)
        payload = {"cnn_logits": np.concatenate(logits).astype(np.float32), "geometry": geometry.astype(np.float32),
                   "labels": labels, "filepaths": np.asarray(rows.roi_path.astype(str).tolist(), dtype=np.str_),
                   "sample_ids": np.asarray(rows.sample_id.astype(str).tolist(), dtype=np.str_),
                   "domain": np.full(len(rows), "calibration", dtype="<U11")}
        if payload["geometry"].shape != (len(rows), 15) or not np.isfinite(payload["cnn_logits"]).all() or not np.isfinite(payload["geometry"]).all():
            raise RuntimeError(f"Invalid calibration {split_name} inputs.")
        np.savez_compressed(OUT / f"calibration_{split_name}_inputs.npz", **payload)
    summary = split.groupby(["class_name", "cal_split"]).size().unstack(fill_value=0).reindex(CLASS_NAMES, fill_value=0)
    summary.to_csv(OUT / "calibration_split_counts.csv", encoding="utf-8-sig")
    report_path = OUT / "calibration_audit_report.txt"
    if report_path.is_file():
        report = report_path.read_text(encoding="utf-8").rstrip()
        report += "\n\nTEMPORAL SPLIT\nChunk size: 15\nSeed: 42\nGroup leakage: 0\n"
        for name in CLASS_NAMES:
            report += f"{name}: train={int(summary.loc[name, 'train'])}, val={int(summary.loc[name, 'val'])}\n"
        report += f"Total train: {int((split.cal_split == 'train').sum())}\nTotal val: {int((split.cal_split == 'val').sum())}\n"
        report_path.write_text(report, encoding="utf-8")
    print(summary); print("Temporal/group split frozen; P8 CNN frozen; P14 scaler/indices reused.")
    return 0


if __name__ == "__main__": raise SystemExit(main())
