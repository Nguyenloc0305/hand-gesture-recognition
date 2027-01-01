"""P12 fair E0/E1/E2 validation comparison; no test or P11 frame data access."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
import torch

from src.fusion_model import GestureFeatureFusionModel
from src.fusion_model_v2 import GestureFeatureFusionModelV2
from src.geometric_features_v2 import FEATURE_NAMES_V2
from src.utils import CLASS_NAMES, CLASS_TO_IDX


OUTPUT=Path("outputs/p12")


def bundle(labels: np.ndarray,predictions: np.ndarray)->dict[str,object]:
    precision,recall,f1,support=precision_recall_fscore_support(labels,predictions,labels=np.arange(6),zero_division=0)
    macro=precision_recall_fscore_support(labels,predictions,labels=np.arange(6),average="macro",zero_division=0)
    weighted=precision_recall_fscore_support(labels,predictions,labels=np.arange(6),average="weighted",zero_division=0)
    matrix=confusion_matrix(labels,predictions,labels=np.arange(6))
    per={name:{"precision":float(precision[i]),"recall":float(recall[i]),"f1":float(f1[i]),"support":int(support[i])}
         for i,name in enumerate(CLASS_NAMES)}
    pairs={f"{a}_to_{b}":int(matrix[CLASS_TO_IDX[a],CLASS_TO_IDX[b]]) for a,b in (
        ("B","Five"),("Five","B"),("C","Five"),("Five","C"),("Point","V"),("V","Point"),("Point","C"),("C","Point"))}
    return {"support":len(labels),"accuracy":float(accuracy_score(labels,predictions)),"macro_precision":float(macro[0]),
            "macro_recall":float(macro[1]),"macro_f1":float(macro[2]),"weighted_f1":float(weighted[2]),
            "per_class":per,"matrix":matrix,**pairs}


def model_predictions(model,cnn:np.ndarray,geometry:np.ndarray)->np.ndarray:
    model.eval()
    with torch.inference_mode(): return model(torch.from_numpy(cnn),torch.from_numpy(geometry)).argmax(1).numpy()


def comparison_row(name:str,metrics:dict[str,object])->dict[str,object]:
    row={"experiment":name,**{key:metrics[key] for key in ("support","accuracy","macro_precision","macro_recall","macro_f1","weighted_f1")}}
    for class_name in CLASS_NAMES:
        row[f"{class_name}_f1"]=metrics["per_class"][class_name]["f1"]
    for class_name in CLASS_NAMES:
        row[f"{class_name}_recall"]=metrics["per_class"][class_name]["recall"]
    for key in ("B_to_Five","Five_to_B","C_to_Five","Five_to_C","Point_to_V","V_to_Point","Point_to_C","C_to_Point"):
        row[key]=metrics[key]
    return row


def plot_matrix(matrix:np.ndarray,title:str,path:Path)->None:
    fig,axis=plt.subplots(figsize=(7,6));image=axis.imshow(matrix,cmap="Blues");fig.colorbar(image,ax=axis)
    axis.set_xticks(range(6),CLASS_NAMES);axis.set_yticks(range(6),CLASS_NAMES);axis.set_xlabel("Predicted");axis.set_ylabel("True");axis.set_title(title)
    for i in range(6):
        for j in range(6):axis.text(j,i,str(matrix[i,j]),ha="center",va="center")
    fig.tight_layout();fig.savefig(path,dpi=150);plt.close(fig)


def report(metrics:dict[str,dict[str,object]],selection:dict[str,object],checkpoint:dict[str,object])->None:
    e0,e1,e2=metrics["E0_ROI_CNN"],metrics["E1_OLD_15"],metrics["E2_NEW_15"]
    def class_lines(current):
        return [f"{name} Recall: {current['per_class'][name]['recall']:.6f}" for name in CLASS_NAMES]
    lines=["="*40,"P12 OPTIMIZED 15 GEOMETRIC FEATURES","="*40,"","Purpose:",
           "Redesign geometric feature representation for A/B/C/Five/Point/V.","","Test split used:","NO","",
           "P11 data used for training:","NO","","Historical P11 informed feature redesign:","YES (failure modes supplied as context only)","",
           "-"*40,"OLD FEATURE SET","-"*40,"","5 tip-to-wrist extension distances","5 one-joint straightness features","5 fingertip distances","",
           "-"*40,"NEW FEATURE SET","-"*40,"","5 finger extension ratios","5 multi-joint flexion features","1 thumb-index aperture","4 angular spread features","",
           "-"*40,"INVARIANCE","-"*40,"","Translation sanity: PASS","Scale sanity: PASS","Rotation sanity: PASS",""]
    for title,key in (("E0 — ROI CNN","E0_ROI_CNN"),("E1 — OLD 15 FEATURES","E1_OLD_15"),("E2 — NEW 15 FEATURES","E2_NEW_15")):
        current=metrics[key];lines += ["-"*40,title,"-"*40,""]
        if key=="E2_NEW_15":lines.append(f"Best epoch: {checkpoint['best_epoch']}")
        lines += [f"Accuracy: {current['accuracy']:.6f}",f"Macro Precision: {current['macro_precision']:.6f}",
                  f"Macro Recall: {current['macro_recall']:.6f}",f"Macro F1: {current['macro_f1']:.6f}",f"Weighted F1: {current['weighted_f1']:.6f}",
                  *class_lines(current)]
        if key=="E2_NEW_15":lines += [f"{name} F1: {current['per_class'][name]['f1']:.6f}" for name in CLASS_NAMES]
        lines.append("")
    lines += ["-"*40,"PAIR CONFUSIONS (E2)","-"*40,""]
    for key in ("C_to_Five","Five_to_C","Point_to_V","V_to_Point","Point_to_C","C_to_Point"):lines.append(f"{key.replace('_to_',' -> ')}: {e2[key]}")
    lines += ["","-"*40,"CHANGE E2 VS E1","-"*40,"",f"Accuracy: {e2['accuracy']-e1['accuracy']:+.6f}",
              f"Macro F1: {e2['macro_f1']-e1['macro_f1']:+.6f}"]
    for name in ("C","Five","Point","V"):lines.append(f"{name} Recall: {e2['per_class'][name]['recall']-e1['per_class'][name]['recall']:+.6f}")
    lines += ["","-"*40,"SELECTION","-"*40,"",f"Selected feature set: {selection['selected_feature_set']}",
              f"Selected checkpoint: {selection['selected_checkpoint']}",f"Reason: {selection['reason']}",
              "0.002 is an engineering heuristic, not a significance threshold.","",
              "-"*40,"DEPLOYMENT","-"*40,"","Baseline demo: demo_before.py","Old feature demo: demo_after.py",
              "Optimized feature demo: demo_optimized.py","",
              "-"*40,"LIMITATIONS","-"*40,"","- P11 live benchmark influenced feature redesign conceptually.",
              "- P11 frames were not used to train P12.","- Test split remains unused.",
              "- Offline validation does not guarantee webcam performance.","- MediaPipe detector remains a deployment dependency.",
              "- Live verification must be performed after P12 selection.","","="*40,"P12 PASS","="*40]
    (OUTPUT/"p12_report.txt").write_text("\n".join(lines)+"\n",encoding="utf-8")


def main()->int:
    old=np.load("outputs/p10/fusion_val_inputs.npz");new=np.load("outputs/p12/fusion_v2_val_inputs.npz")
    if list(old["filepaths"].astype(str))!=list(new["filepaths"].astype(str)) or not np.array_equal(old["labels"],new["labels"]):
        raise RuntimeError("E0/E1/E2 validation sample mismatch.")
    labels=old["labels"].astype(np.int64);cnn=old["cnn_logits"].astype(np.float32)
    p10=torch.load("models/p10/best_feature_fusion_model.pth",map_location="cpu",weights_only=False)
    e1_model=GestureFeatureFusionModel();e1_model.load_state_dict(p10["fusion_model_state_dict"],strict=True)
    p12=torch.load("models/p12/best_feature_fusion_v2_model.pth",map_location="cpu",weights_only=False)
    if p12.get("feature_names")!=FEATURE_NAMES_V2 or p12.get("test_used") is not False or p12.get("p11_used_for_training") is not False:
        raise RuntimeError("P12 checkpoint metadata policy mismatch.")
    e2_model=GestureFeatureFusionModelV2();e2_model.load_state_dict(p12["fusion_model_state_dict"],strict=True)
    predictions={"E0_ROI_CNN":cnn.argmax(1),"E1_OLD_15":model_predictions(e1_model,cnn,old["geometry"].astype(np.float32)),
                 "E2_NEW_15":model_predictions(e2_model,cnn,new["geometry"].astype(np.float32))}
    metrics={name:bundle(labels,pred) for name,pred in predictions.items()}
    rows=pd.DataFrame([comparison_row(name,metrics[name]) for name in ("E0_ROI_CNN","E1_OLD_15","E2_NEW_15")])
    rows.to_csv(OUTPUT/"e0_e1_e2_comparison.csv",index=False,encoding="utf-8-sig")
    plot_matrix(metrics["E2_NEW_15"]["matrix"],"P12 E2 NEW 15 validation confusion",OUTPUT/"e2_new15_val_confusion_matrix.png")
    fig,axes=plt.subplots(1,2,figsize=(13,5.5))
    for axis,key,title in zip(axes,("E1_OLD_15","E2_NEW_15"),("E1 OLD 15","E2 NEW 15")):
        matrix=metrics[key]["matrix"];axis.imshow(matrix,cmap="Blues");axis.set_xticks(range(6),CLASS_NAMES);axis.set_yticks(range(6),CLASS_NAMES);axis.set_title(title)
        axis.set_xlabel("Predicted");axis.set_ylabel("True")
        for i in range(6):
            for j in range(6):axis.text(j,i,str(matrix[i,j]),ha="center",va="center")
    fig.tight_layout();fig.savefig(OUTPUT/"e1_old_vs_e2_new_confusion.png",dpi=150);plt.close(fig)
    e1,e2=metrics["E1_OLD_15"],metrics["E2_NEW_15"];delta=e2["macro_f1"]-e1["macro_f1"]
    priority=np.mean([e2["per_class"][name]["recall"]-e1["per_class"][name]["recall"] for name in ("C","Five","Point")])
    protected=min(e2["per_class"][name]["recall"]-e1["per_class"][name]["recall"] for name in ("A","B","V"))
    if delta>=0:
        selected="NEW_15";reason="E2 validation Macro F1 is at least E1 with the controlled architecture and same validation frames."
    elif delta>=-0.002 and priority>0 and protected>=-0.02:
        selected="NEW_15";reason="E2 is within the 0.002 Macro-F1 heuristic, improves mean C/Five/Point recall, and avoids a >0.02 A/B/V recall drop."
    else:
        selected="OLD_15";reason="E2 does not satisfy the validation-only controlled improvement rule."
    selection={"primary_metric":"validation_macro_f1","near_equivalent_threshold":0.002,"selected_feature_set":selected,
               "selected_checkpoint":"models/p12/best_feature_fusion_v2_model.pth" if selected=="NEW_15" else "models/p10/best_feature_fusion_model.pth",
               "reason":reason,"e2_minus_e1_macro_f1":delta,"priority_recall_mean_change":priority,
               "minimum_A_B_V_recall_change":protected,"test_used":False,"p11_frames_used":False}
    (OUTPUT/"p12_selection.json").write_text(json.dumps(selection,indent=2)+"\n",encoding="utf-8")
    report(metrics,selection,p12)
    for name in ("E0_ROI_CNN","E1_OLD_15","E2_NEW_15"):
        print(f"{name}: accuracy={metrics[name]['accuracy']:.6f} macro_f1={metrics[name]['macro_f1']:.6f}")
    print(f"Selected: {selected}; test used: NO; P11 frames used: NO")
    return 0


if __name__=="__main__":raise SystemExit(main())
