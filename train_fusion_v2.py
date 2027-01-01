"""P12 train-only V2 extraction and E2 fusion-head training; test/P11 data are never loaded."""

from __future__ import annotations

import copy
import hashlib
import json
import math
from pathlib import Path
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mediapipe as mp
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.fusion_model_v2 import GestureFeatureFusionModelV2
from src.geometric_features_v2 import CSV_FEATURE_NAMES_V2, FEATURE_NAMES_V2, extract_geometric_features_v2
from src.inference import _load_checkpoint
from src.model import get_device
from src.utils import CLASS_NAMES, CLASS_TO_IDX, set_random_seed


OUTPUT = Path("outputs/p12")
MODEL_OUTPUT = Path("models/p12")
ROI_MANIFEST = Path("outputs/p8/roi_manifest.csv")
ROI_CHECKPOINT = Path("models/p8/best_roi_model.pth")
FEATURE_CSV = OUTPUT/"geometric_features_v2.csv"
CHECKPOINT = MODEL_OUTPUT/"best_feature_fusion_v2_model.pth"
EPSILON = 1e-6
SEED = 42


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024*1024), b""): digest.update(chunk)
    return digest.hexdigest()


def detected_manifest() -> pd.DataFrame:
    frame = pd.read_csv(ROI_MANIFEST)
    if set(frame.split.astype(str)) != {"train", "val"}:
        raise RuntimeError("P12 ROI manifest must contain train+val only.")
    detected = frame[frame.detected.astype(bool)].copy().reset_index(drop=True)
    if detected.split.value_counts().to_dict() != {"train": 3504, "val": 754}:
        raise RuntimeError("P8 detected support mismatch.")
    return detected


def extract_features(detected: pd.DataFrame) -> pd.DataFrame:
    columns = ["filepath", "class_name", "split", "original_group", "detected", *CSV_FEATURE_NAMES_V2]
    if FEATURE_CSV.is_file():
        cached = pd.read_csv(FEATURE_CSV)
        if list(cached.columns) == columns and list(cached.filepath) == list(detected.filepath):
            values = cached[CSV_FEATURE_NAMES_V2].to_numpy(dtype=np.float32)
            if values.shape == (4258,15) and np.isfinite(values).all():
                print("Reuse validated V2 feature cache.", flush=True); return cached
        raise RuntimeError("Existing V2 feature CSV differs from frozen subset; refusing overwrite.")
    rows, failures = [], []
    start = time.perf_counter()
    with mp.solutions.hands.Hands(static_image_mode=True, max_num_hands=1, min_detection_confidence=0.50) as hands:
        for index, record in enumerate(detected.itertuples(index=False), start=1):
            try:
                with Image.open(Path(str(record.filepath))) as image: rgb = np.asarray(image.convert("RGB"))
                result = hands.process(rgb); hand_lists = list(result.multi_hand_landmarks or [])
                if not hand_lists: raise RuntimeError("landmark replay no-hand")
                values = extract_geometric_features_v2(hand_lists[0])
                row = {"filepath":str(record.filepath), "class_name":str(record.class_name),
                       "split":str(record.split), "original_group":str(record.original_group), "detected":True}
                row.update(dict(zip(CSV_FEATURE_NAMES_V2,map(float,values)))); rows.append(row)
            except Exception as exc:
                failures.append({"filepath":str(record.filepath),"error":f"{type(exc).__name__}: {exc}"})
            if index % 250 == 0: print(f"V2 landmarks {index}/4258; failures={len(failures)}", flush=True)
    if failures:
        pd.DataFrame(failures).to_csv(OUTPUT/"geometric_feature_v2_failures.csv",index=False)
        raise RuntimeError(f"V2 replay failed for {len(failures)} samples; fair subset not preserved.")
    result = pd.DataFrame(rows,columns=columns)
    if len(result)!=4258 or not np.isfinite(result[CSV_FEATURE_NAMES_V2].to_numpy()).all():
        raise RuntimeError("V2 extraction invariant failed.")
    result.to_csv(FEATURE_CSV,index=False,encoding="utf-8-sig")
    print(f"V2 extraction complete in {time.perf_counter()-start:.1f}s",flush=True)
    return result


def scaler_and_diagnostics(features: pd.DataFrame) -> tuple[np.ndarray,np.ndarray]:
    train = features[features.split.eq("train")].copy()
    values = train[CSV_FEATURE_NAMES_V2].to_numpy(dtype=np.float64)
    mean,std = values.mean(0),values.std(0,ddof=0)
    scaler={"feature_names":FEATURE_NAMES_V2,"mean":mean.tolist(),"std":std.tolist(),"epsilon":EPSILON,
            "fit_split":"train","fit_support":len(train),"test_used":False,"p11_used_for_training":False}
    (OUTPUT/"feature_scaler_v2.json").write_text(json.dumps(scaler,indent=2)+"\n",encoding="utf-8")
    pd.DataFrame({"feature_name":FEATURE_NAMES_V2,"mean":mean,"std":std,"min":values.min(0),
                  "max":values.max(0),"median":np.median(values,axis=0),"fit_split":"train"}).to_csv(
        OUTPUT/"geometric_feature_v2_statistics.csv",index=False,encoding="utf-8-sig")
    summary=train.groupby("class_name")[CSV_FEATURE_NAMES_V2].mean().reindex(CLASS_NAMES); summary.index.name="class_name"
    summary.to_csv(OUTPUT/"feature_v2_class_summary.csv",encoding="utf-8-sig")
    labels=train.class_name.astype(str).to_numpy(); separation=[]
    for column,name in zip(CSV_FEATURE_NAMES_V2,FEATURE_NAMES_V2):
        class_arrays=[train.loc[train.class_name.eq(c),column].to_numpy(float) for c in CLASS_NAMES]
        class_means=np.asarray([array.mean() for array in class_arrays])
        between=float(np.var(class_means,ddof=0)); within=float(np.mean([np.var(array,ddof=0) for array in class_arrays]))
        separation.append({"feature_name":name,"between_class_variance":between,"within_class_variance":within,
                           "fisher_style_score":between/(within+EPSILON),"diagnostic_only":True})
    pd.DataFrame(separation).to_csv(OUTPUT/"feature_separability.csv",index=False,encoding="utf-8-sig")
    pair_rows=[]
    for first,second in (("B","Five"),("C","Five"),("Point","V"),("A","C"),("Point","C")):
        for column,name in zip(CSV_FEATURE_NAMES_V2,FEATURE_NAMES_V2):
            a=train.loc[train.class_name.eq(first),column].to_numpy(float); b=train.loc[train.class_name.eq(second),column].to_numpy(float)
            score=float((a.mean()-b.mean())**2/(a.var(ddof=0)+b.var(ddof=0)+EPSILON))
            pair_rows.append({"class_pair":f"{first}_vs_{second}","feature_name":name,"separation_score":score,
                              "diagnostic_only":True})
    pd.DataFrame(pair_rows).to_csv(OUTPUT/"feature_pairwise_separation.csv",index=False,encoding="utf-8-sig")
    return mean.astype(np.float32),std.astype(np.float32)


def aligned_inputs(split: str, features: pd.DataFrame, mean: np.ndarray, std: np.ndarray) -> dict[str,np.ndarray]:
    old=np.load(Path("outputs/p10")/f"fusion_{split}_inputs.npz")
    rows=features[features.split.eq(split)].reset_index(drop=True)
    old_paths=old["filepaths"].astype(str)
    if list(old_paths)!=list(rows.filepath.astype(str)):
        raise RuntimeError(f"P10 CNN logits and P12 {split} filepath alignment mismatch.")
    geometry=(rows[CSV_FEATURE_NAMES_V2].to_numpy(np.float32)-mean)/(std+EPSILON)
    data={"cnn_logits":old["cnn_logits"].astype(np.float32),"geometry":geometry.astype(np.float32),
          "labels":old["labels"].astype(np.int64),"filepaths":old_paths}
    if not np.isfinite(data["cnn_logits"]).all() or not np.isfinite(data["geometry"]).all():
        raise RuntimeError(f"Non-finite aligned {split} inputs.")
    np.savez_compressed(OUTPUT/f"fusion_v2_{split}_inputs.npz",**data)
    return data


def metrics(labels: np.ndarray,predictions: np.ndarray) -> dict[str,float]:
    macro=precision_recall_fscore_support(labels,predictions,labels=np.arange(6),average="macro",zero_division=0)
    weighted=precision_recall_fscore_support(labels,predictions,labels=np.arange(6),average="weighted",zero_division=0)
    return {"accuracy":float(accuracy_score(labels,predictions)),"macro_precision":float(macro[0]),
            "macro_recall":float(macro[1]),"macro_f1":float(macro[2]),"weighted_f1":float(weighted[2])}


def evaluate(model: nn.Module,data: dict[str,np.ndarray],criterion: nn.Module,device: torch.device):
    cnn=torch.from_numpy(data["cnn_logits"]).to(device); geometry=torch.from_numpy(data["geometry"]).to(device)
    labels=torch.from_numpy(data["labels"]).to(device); model.eval()
    with torch.inference_mode(): logits=model(cnn,geometry); loss=float(criterion(logits,labels)); predictions=logits.argmax(1).cpu().numpy()
    return loss,metrics(data["labels"],predictions)


def train(train_data: dict[str,np.ndarray],val_data: dict[str,np.ndarray],mean: np.ndarray,std: np.ndarray,device: torch.device):
    counts=np.bincount(train_data["labels"],minlength=6); weights_np=len(train_data["labels"])/(6*counts)
    weights=torch.tensor(weights_np,dtype=torch.float32,device=device); criterion=nn.CrossEntropyLoss(weight=weights)
    model=GestureFeatureFusionModelV2().to(device); optimizer=torch.optim.AdamW(model.parameters(),lr=1e-3,weight_decay=1e-4)
    scheduler=torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer,mode="max",factor=0.5,patience=2)
    dataset=TensorDataset(torch.from_numpy(train_data["cnn_logits"]),torch.from_numpy(train_data["geometry"]),torch.from_numpy(train_data["labels"]))
    loader=DataLoader(dataset,batch_size=64,shuffle=True,generator=torch.Generator().manual_seed(SEED))
    best_f1=-math.inf; best_epoch=0; stale=0; best_state=None; best_metrics=None; history=[]; start=time.perf_counter()
    for epoch in range(1,31):
        model.train(); total=0.0; truths=[]; predictions=[]
        for cnn,geometry,labels in loader:
            cnn,geometry,labels=cnn.to(device),geometry.to(device),labels.to(device); optimizer.zero_grad(set_to_none=True)
            logits=model(cnn,geometry); loss=criterion(logits,labels); loss.backward(); optimizer.step()
            total+=float(loss)*len(labels); truths.append(labels.cpu().numpy()); predictions.append(logits.argmax(1).detach().cpu().numpy())
        train_metrics=metrics(np.concatenate(truths),np.concatenate(predictions)); val_loss,val_metrics=evaluate(model,val_data,criterion,device)
        scheduler.step(val_metrics["macro_f1"])
        history.append({"epoch":epoch,"train_loss":total/len(dataset),"train_accuracy":train_metrics["accuracy"],
                        "train_macro_f1":train_metrics["macro_f1"],"val_loss":val_loss,**{f"val_{k}":v for k,v in val_metrics.items()},
                        "learning_rate":optimizer.param_groups[0]["lr"]})
        print(f"Epoch {epoch:02d}: train_f1={train_metrics['macro_f1']:.6f} val_f1={val_metrics['macro_f1']:.6f} val_acc={val_metrics['accuracy']:.6f}",flush=True)
        if val_metrics["macro_f1"]>best_f1:
            best_f1=val_metrics["macro_f1"];best_epoch=epoch;stale=0;best_state=copy.deepcopy(model.state_dict());best_metrics=copy.deepcopy(val_metrics)
        else:
            stale+=1
            if stale>=5: print(f"Early stopping at epoch {epoch}",flush=True);break
    seconds=time.perf_counter()-start
    if best_state is None: raise RuntimeError("No V2 best state.")
    payload={"fusion_version":"v2","feature_set":"optimized_15","fusion_model_state_dict":best_state,
             "feature_names":FEATURE_NAMES_V2,"feature_mean":mean.tolist(),"feature_std":std.tolist(),"feature_scaler_epsilon":EPSILON,
             "roi_checkpoint":str(ROI_CHECKPOINT).replace("\\","/"),"roi_checkpoint_sha256":sha256(ROI_CHECKPOINT),
             "class_names":list(CLASS_NAMES),"class_to_idx":CLASS_TO_IDX,"fusion_input_dim":21,"hidden_dim":64,
             "fusion_hidden_dim":64,"num_geometric_features":15,"best_epoch":best_epoch,
             "best_val_accuracy":best_metrics["accuracy"],"best_val_macro_f1":best_metrics["macro_f1"],
             "best_validation_metrics":best_metrics,"class_weights":dict(zip(CLASS_NAMES,map(float,weights_np))),
             "seed":SEED,"test_used":False,"p11_used_for_training":False,"roi_cnn_frozen":True,"training_time_seconds":seconds}
    torch.save(payload,CHECKPOINT)
    history_frame=pd.DataFrame(history);history_frame.to_csv(OUTPUT/"v2_training_history.csv",index=False,encoding="utf-8-sig")
    for val_col,train_col,filename,label in (("val_loss","train_loss","v2_loss_curve.png","Loss"),("val_macro_f1","train_macro_f1","v2_f1_curve.png","Macro F1")):
        fig,axis=plt.subplots(figsize=(8,5));axis.plot(history_frame.epoch,history_frame[train_col],label="Train",marker=".")
        axis.plot(history_frame.epoch,history_frame[val_col],label="Validation",marker="o");axis.set_xlabel("Epoch");axis.set_ylabel(label);axis.grid(alpha=.3);axis.legend();fig.tight_layout();fig.savefig(OUTPUT/filename,dpi=150);plt.close(fig)
    return payload


def main() -> int:
    OUTPUT.mkdir(parents=True,exist_ok=True);MODEL_OUTPUT.mkdir(parents=True,exist_ok=True);set_random_seed(SEED);device=get_device()
    roi_meta=_load_checkpoint(ROI_CHECKPOINT,device)
    if roi_meta.get("class_names")!=list(CLASS_NAMES) or roi_meta.get("class_to_idx")!=CLASS_TO_IDX:
        raise RuntimeError("P8 checkpoint mapping mismatch.")
    detected=detected_manifest();features=extract_features(detected);mean,std=scaler_and_diagnostics(features)
    train_data=aligned_inputs("train",features,mean,std);val_data=aligned_inputs("val",features,mean,std)
    payload=train(train_data,val_data,mean,std,device)
    print(f"P12 E2 training complete: best_epoch={payload['best_epoch']} val_macro_f1={payload['best_val_macro_f1']:.6f}")
    print("P8 CNN frozen: YES (precomputed shared logits); test used: NO; P11 frames used: NO")
    return 0


if __name__=="__main__":raise SystemExit(main())
