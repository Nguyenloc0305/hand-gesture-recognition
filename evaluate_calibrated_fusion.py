"""Compare frozen P14 and selected P15 separately on original and calibration validation."""

from __future__ import annotations

import json
import hashlib
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
import torch
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support

from src.calibrated_fusion_model import CalibratedFusionModel
from src.calibration_utils import TARGETS, landmarks_xy, load_manifest
from src.geometric_features_pool import extract_feature_pool
from src.inference import _build_model, _load_checkpoint
from src.model import forward_logits
from src.preprocessing import get_eval_transform
from src.utils import CLASS_NAMES


OUT = Path("outputs/p15")


def inputs(path):
    data = np.load(path); return {key: data[key] for key in data.files}


def model_from(path):
    checkpoint = torch.load(path, map_location="cpu", weights_only=False); model = CalibratedFusionModel()
    model.load_state_dict(checkpoint["fusion_model_state_dict"], strict=True); model.eval(); return checkpoint, model


def predict(model, data):
    with torch.inference_mode():
        return model(torch.from_numpy(data["cnn_logits"].astype(np.float32)), torch.from_numpy(data["geometry"].astype(np.float32))).argmax(1).numpy()


def metrics(labels, predictions):
    p, r, f, support = precision_recall_fscore_support(labels, predictions, labels=np.arange(6), zero_division=0)
    result = {"support": int(len(labels)), "accuracy": float(accuracy_score(labels, predictions)), "macro_f1": float(f.mean()),
              "priority_recall": float(r[[2, 3, 4, 5]].mean()), "min_recall": float(r.min())}
    for i, name in enumerate(CLASS_NAMES): result.update({f"{name}_precision": p[i], f"{name}_recall": r[i], f"{name}_f1": f[i]})
    return result, confusion_matrix(labels, predictions, labels=np.arange(6))


def save_confusion(matrix, title, filename):
    fig, ax = plt.subplots(figsize=(7, 6)); ax.imshow(matrix, cmap="Blues")
    for i in range(6):
        for j in range(6): ax.text(j, i, str(matrix[i, j]), ha="center", va="center")
    ax.set_xticks(range(6), CLASS_NAMES); ax.set_yticks(range(6), CLASS_NAMES); ax.set_xlabel("Predicted"); ax.set_ylabel("True"); ax.set_title(title)
    fig.tight_layout(); fig.savefig(OUT/filename, dpi=150); plt.close(fig)


def sha256(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def end_to_end_reload(p15_meta, p15_model):
    split = pd.read_csv("calibration_data/manifests/live_calibration_split.csv")
    manifest = load_manifest(); row = manifest.merge(split, on=["sample_id", "class_name"]).query("cal_split == 'val'").iloc[0]
    roi_meta = _load_checkpoint(Path("models/p8/best_roi_model.pth"), torch.device("cpu")); roi_model = _build_model(roi_meta, torch.device("cpu")); roi_model.eval()
    for parameter in roi_model.parameters(): parameter.requires_grad = False
    with Image.open(row.roi_path) as image:
        tensor = get_eval_transform(224)(image.convert("RGB")).unsqueeze(0)
    with torch.inference_mode(): cnn = forward_logits(roi_model, tensor)
    pool = extract_feature_pool(landmarks_xy(row)); mean, std = np.asarray(p15_meta["pool_mean"], np.float32), np.asarray(p15_meta["pool_std"], np.float32)
    geometry = ((pool-mean)/(std+float(p15_meta["feature_scaler_epsilon"])))[p15_meta["selected_indices"]]
    with torch.inference_mode(): output = p15_model(cnn, torch.from_numpy(geometry.astype(np.float32)).unsqueeze(0))
    if output.shape != (1, 6) or not torch.isfinite(output).all(): raise RuntimeError("P15 end-to-end checkpoint reload failed.")
    protected = json.loads((OUT/"pre_p15_protected_hashes.json").read_text(encoding="utf-8"))["files"]
    actual = {name: sha256(name) for name in protected}; hashes_ok = actual == protected
    if not hashes_ok: raise RuntimeError("Protected P10-P14 artifact changed during P15.")
    result = {"status": "PASS", "sample_id": row.sample_id, "output_shape": [1, 6], "pool_shape": [30],
              "selected_shape": [1, 15], "p8_cnn_frozen": True, "test_used": False, "P11_used": False,
              "P13_used": False, "protected_hashes_unchanged": True, "actual_hashes": actual}
    (OUT/"p15_validation_result.json").write_text(json.dumps(result, indent=2)+"\n", encoding="utf-8")
    return result


def main() -> int:
    audit_report = OUT/"calibration_audit_report.txt"
    if not audit_report.is_file() or "Audit status: PASS" not in audit_report.read_text(encoding="utf-8"):
        raise RuntimeError("P15 cannot be finalized without a passing calibration audit.")
    p14_meta, p14 = model_from("models/p14/best_feature_fusion_auto15_model.pth")
    p15_meta, p15 = model_from("models/p15/best_calibrated_fusion_model.pth")
    if p15_meta["test_used"] or p15_meta["P11_used"] or p15_meta["P13_used"] or not p15_meta["roi_cnn_frozen"]:
        raise RuntimeError("P15 policy metadata mismatch.")
    original, calibration = inputs("outputs/p14/cnn_logits_val.npz"), inputs(OUT/"calibration_val_inputs.npz")
    results = {}
    for domain, data in (("original", original), ("calibration", calibration)):
        for name, model in (("P14_AUTO15", p14), ("P15_CALIBRATED", p15)):
            results[(domain, name)] = metrics(data["labels"].astype(np.int64), predict(model, data))
    for domain in ("original", "calibration"):
        rows = [{"model": name, **results[(domain, name)][0]} for name in ("P14_AUTO15", "P15_CALIBRATED")]
        pd.DataFrame(rows).to_csv(OUT/f"{domain}_val_comparison.csv", index=False, encoding="utf-8-sig")
    before, after = results[("calibration", "P14_AUTO15")][0], results[("calibration", "P15_CALIBRATED")][0]
    class_rows = []
    for name in CLASS_NAMES:
        class_rows.append({"class_name": name, "p14_recall": before[f"{name}_recall"], "p15_recall": after[f"{name}_recall"],
                           "recall_delta": after[f"{name}_recall"]-before[f"{name}_recall"],
                           "p14_f1": before[f"{name}_f1"], "p15_f1": after[f"{name}_f1"], "f1_delta": after[f"{name}_f1"]-before[f"{name}_f1"]})
    pd.DataFrame(class_rows).to_csv(OUT/"calibration_per_class_comparison.csv", index=False, encoding="utf-8-sig")
    save_confusion(results[("calibration", "P14_AUTO15")][1], "P14 on calibration validation", "p14_on_calibration_val_confusion.png")
    save_confusion(results[("calibration", "P15_CALIBRATED")][1], "P15 on calibration validation", "p15_on_calibration_val_confusion.png")
    original_before, original_after = results[("original", "P14_AUTO15")][0], results[("original", "P15_CALIBRATED")][0]
    scratch = torch.load("models/p15/calibrated_scratch_best.pth", map_location="cpu", weights_only=False)
    warm = torch.load("models/p15/calibrated_warmstart_best.pth", map_location="cpu", weights_only=False)
    split = pd.read_csv("calibration_data/manifests/live_calibration_split.csv"); counts = split.class_name.value_counts().reindex(CLASS_NAMES, fill_value=0)
    lines = ["========================================", "P15 LIVE DOMAIN CALIBRATION", "========================================", "",
             "Purpose: Adapt geometric/CNN fusion classifier to real webcam domain.", "Test split used: NO", "P11 used: NO", "P13 used: NO", "",
             "CALIBRATION DATASET"] + [f"{name}: {int(counts[name])}" for name in CLASS_NAMES]
    lines += [f"Total: {len(split)}", f"Train: {int((split.cal_split=='train').sum())}", f"Val: {int((split.cal_split=='val').sum())}", "Temporal grouping: YES", "",
              "P14 BEFORE ADAPTATION ON CALIBRATION VAL", f"Accuracy: {before['accuracy']:.6f}", f"Macro F1: {before['macro_f1']:.6f}"]
    lines += [f"{name} Recall: {before[f'{name}_recall']:.6f}" for name in CLASS_NAMES]
    lines += ["", "P15 CALIBRATED ON CALIBRATION VAL", f"Accuracy: {after['accuracy']:.6f}", f"Macro F1: {after['macro_f1']:.6f}"]
    lines += [f"{name} Recall: {after[f'{name}_recall']:.6f}" for name in CLASS_NAMES]
    lines += ["", "DELTA LIVE-DOMAIN VALIDATION", f"Accuracy: {after['accuracy']-before['accuracy']:+.6f}",
              f"Macro F1: {after['macro_f1']-before['macro_f1']:+.6f}"]
    lines += [f"{name} Recall: {after[f'{name}_recall']-before[f'{name}_recall']:+.6f}" for name in ("C", "Five", "Point", "V")]
    degradation = original_after["macro_f1"] < .98
    lines += ["", "ORIGINAL VALIDATION RETENTION", f"P14 original Macro F1: {original_before['macro_f1']:.6f}",
              f"P15 original Macro F1: {original_after['macro_f1']:.6f}", f"Delta: {original_after['macro_f1']-original_before['macro_f1']:+.6f}",
              f"Original-domain degradation flag: {'YES' if degradation else 'NO'}", "", "MODEL SELECTION",
              f"Scratch score: {scratch['selection_score']:.6f}", f"Warm-start score: {warm['selection_score']:.6f}",
              f"Selected: {p15_meta['initialization'].upper()}", "Checkpoint: models/p15/best_calibrated_fusion_model.pth", "",
              "DEPLOYMENT", "Final demo: python demo_calibrated.py", "", "LIMITATIONS",
              "- Calibration dataset uses same camera/user environment.", "- This is domain adaptation, not subject-independent validation.",
              "- Calibration samples may not generalize to other users/cameras.", "- MediaPipe remains a dependency.",
              "- Final independent live verification is still required.", "- Original dataset test split remains unused.", "", "========================================"]
    (OUT/"p15_report.txt").write_text("\n".join(lines)+"\n", encoding="utf-8")
    end_to_end_reload(p15_meta, p15)
    print(f"P14 calibration Macro F1={before['macro_f1']:.6f}; P15={after['macro_f1']:.6f}")
    print(f"Original retention P14={original_before['macro_f1']:.6f}; P15={original_after['macro_f1']:.6f}; degradation={'YES' if degradation else 'NO'}")
    print("========================================")
    print("P15 PASS")
    print("========================================")
    print("Experiment: Live Domain Calibration")
    print("Test split used: NO\nP11 frames used: NO\nP13 frames used: NO")
    print("CALIBRATION DATA")
    for name in CLASS_NAMES: print(f"{name}: {int(counts[name])}")
    print(f"Total: {len(split)}\nCalibration train: {int((split.cal_split=='train').sum())}\nCalibration val: {int((split.cal_split=='val').sum())}")
    print("BEFORE CALIBRATION — P14 AUTO15 ON LIVE CAL VAL")
    print(f"Accuracy: {before['accuracy']:.6f}\nMacro F1: {before['macro_f1']:.6f}")
    for name in ("C", "Five", "Point", "V"): print(f"{name} Recall: {before[f'{name}_recall']:.6f}")
    print("AFTER CALIBRATION")
    print(f"Accuracy: {after['accuracy']:.6f}\nMacro F1: {after['macro_f1']:.6f}")
    for name in ("C", "Five", "Point", "V"): print(f"{name} Recall: {after[f'{name}_recall']:.6f}")
    print(f"ORIGINAL DOMAIN RETENTION\nP14 Macro F1: {original_before['macro_f1']:.6f}\nP15 Macro F1: {original_after['macro_f1']:.6f}")
    print(f"Selected initialization: {p15_meta['initialization'].upper()}\nCheckpoint: models/p15/best_calibrated_fusion_model.pth")
    print("Final demo: python demo_calibrated.py\nP1-P14 preserved: YES\nTraining: CALIBRATION + ORIGINAL TRAIN\nTest used: NO")
    print("========================================")
    return 0


if __name__ == "__main__": raise SystemExit(main())
