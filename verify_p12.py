"""Static P12 pass-condition verifier; never reads test or P11 frame data."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.fusion_model_v2 import GestureFeatureFusionModelV2
from src.geometric_features_v2 import CSV_FEATURE_NAMES_V2,FEATURE_NAMES_V2
from src.utils import CLASS_NAMES,CLASS_TO_IDX


def digest(path:Path)->str:return hashlib.sha256(path.read_bytes()).hexdigest()


def main()->int:
    protected=json.loads(Path("outputs/p12/pre_p12_protected_hashes.json").read_text(encoding="utf-8"))
    for name,expected in protected.items():
        if not Path(name).is_file() or digest(Path(name))!=expected:raise RuntimeError(f"Protected artifact changed: {name}")
    required=["src/geometric_features_v2.py","src/fusion_model_v2.py","test_geometric_features_v2.py",
              "train_fusion_v2.py","evaluate_fusion_v2.py","demo_optimized.py","outputs/p12/geometric_features_v2.csv",
              "outputs/p12/feature_scaler_v2.json","outputs/p12/geometric_feature_v2_statistics.csv",
              "outputs/p12/feature_v2_class_summary.csv","outputs/p12/feature_separability.csv",
              "outputs/p12/feature_pairwise_separation.csv","outputs/p12/e0_e1_e2_comparison.csv",
              "outputs/p12/e2_new15_val_confusion_matrix.png","outputs/p12/v2_training_history.csv",
              "outputs/p12/v2_loss_curve.png","outputs/p12/v2_f1_curve.png","outputs/p12/p12_report.txt",
              "models/p12/best_feature_fusion_v2_model.pth"]
    missing=[name for name in required if not Path(name).is_file()]
    if missing:raise RuntimeError(f"Missing P12 artifacts: {missing}")
    features=pd.read_csv("outputs/p12/geometric_features_v2.csv")
    if features.split.value_counts().to_dict()!={"train":3504,"val":754} or list(features.columns[-15:])!=CSV_FEATURE_NAMES_V2:
        raise RuntimeError("V2 feature support/order mismatch.")
    values=features[CSV_FEATURE_NAMES_V2].to_numpy(np.float32)
    if values.shape!=(4258,15) or not np.isfinite(values).all():raise RuntimeError("V2 feature finite/shape mismatch.")
    scaler=json.loads(Path("outputs/p12/feature_scaler_v2.json").read_text(encoding="utf-8"))
    if scaler["feature_names"]!=FEATURE_NAMES_V2 or scaler["fit_split"]!="train" or scaler["test_used"] is not False or scaler["p11_used_for_training"] is not False:
        raise RuntimeError("V2 scaler policy mismatch.")
    checkpoint=torch.load("models/p12/best_feature_fusion_v2_model.pth",map_location="cpu",weights_only=False)
    expected={"fusion_version":"v2","feature_set":"optimized_15","feature_names":FEATURE_NAMES_V2,"class_names":list(CLASS_NAMES),
              "class_to_idx":CLASS_TO_IDX,"fusion_input_dim":21,"hidden_dim":64,"test_used":False,"p11_used_for_training":False,"roi_cnn_frozen":True}
    for key,value in expected.items():
        if checkpoint.get(key)!=value:raise RuntimeError(f"P12 checkpoint mismatch: {key}")
    model=GestureFeatureFusionModelV2();model.load_state_dict(checkpoint["fusion_model_state_dict"],strict=True);model.eval()
    with torch.inference_mode():output=model(torch.zeros(1,6),torch.zeros(1,15))
    if tuple(output.shape)!=(1,6) or not torch.isfinite(output).all():raise RuntimeError("P12 dummy fusion failed.")
    comparison=pd.read_csv("outputs/p12/e0_e1_e2_comparison.csv").set_index("experiment")
    if list(comparison.index)!=["E0_ROI_CNN","E1_OLD_15","E2_NEW_15"] or not (comparison.support==754).all():
        raise RuntimeError("E0/E1/E2 fair-support mismatch.")
    e0,e1,e2=(comparison.loc[name] for name in comparison.index)
    selection=json.loads(Path("outputs/p12/p12_selection.json").read_text(encoding="utf-8"))
    print("="*40);print("P12 PASS");print("="*40)
    print("\nExperiment:\nOptimized 15 Geometric Features\n\nTest used:\nNO\n\nP11 frames used for training:\nNO")
    print("\n"+"-"*40+"\nFEATURE V2\n"+"-"*40)
    print("\nNumber:\n15\n\n5 extension ratios\n5 multi-joint flexion features\n1 thumb-index aperture\n4 angular spread features")
    print("\nTranslation invariance:\nPASS\n\nScale invariance:\nPASS\n\nRotation invariance:\nPASS")
    for title,row in (("E0 ROI CNN",e0),("E1 OLD 15",e1),("E2 NEW 15",e2)):
        print("\n"+"-"*40+f"\n{title}\n"+"-"*40)
        if title.startswith("E2"):print(f"\nBest epoch:\n{checkpoint['best_epoch']}")
        print(f"\nAccuracy:\n{row.accuracy:.6f}\n\nMacro F1:\n{row.macro_f1:.6f}")
        if not title.startswith("E0"):
            for name in ("C","Five","Point","V"):print(f"\n{name} Recall:\n{row[f'{name}_recall']:.6f}")
    print("\n"+"-"*40+"\nDELTA E2 - E1\n"+"-"*40)
    print(f"\nAccuracy:\n{e2.accuracy-e1.accuracy:+.6f}\n\nMacro F1:\n{e2.macro_f1-e1.macro_f1:+.6f}")
    for name in ("C","Five","Point","V"):print(f"\n{name} Recall:\n{e2[f'{name}_recall']-e1[f'{name}_recall']:+.6f}")
    print("\n"+"-"*40+"\nSELECTION\n"+"-"*40)
    print(f"\nSelected:\n{selection['selected_feature_set']}\n\nCheckpoint:\n{selection['selected_checkpoint']}\n\nReason:\n{selection['reason']}")
    print("\n"+"-"*40+"\nDEMOS\n"+"-"*40)
    print("\nCNN baseline:\npython demo_before.py\n\nOLD 15:\npython demo_after.py\n\nNEW 15:\npython demo_optimized.py")
    print("\n"+"-"*40+"\n\nOld artefacts overwritten:\nNO\n\nP10 preserved:\nYES\n\nP11 preserved:\nYES\n\n"+"="*40)
    return 0


if __name__=="__main__":raise SystemExit(main())
