"""P13 same-frame OLD-15 vs NEW-15 live evaluator with shared detector/ROI/P8 logits."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import time

import cv2
import mediapipe as mp
import numpy as np
from PIL import Image
import torch

from .fusion_model import GestureFeatureFusionModel
from .fusion_model_v2 import GestureFeatureFusionModelV2
from .geometric_features import FEATURE_NAMES,extract_geometric_features
from .geometric_features_v2 import FEATURE_NAMES_V2,extract_geometric_features_v2
from .hand_roi import HandROIResult,crop_hand_roi
from .inference import FALLBACK_SOURCE,PredictionSmoother,_build_model,_load_checkpoint
from .model import forward_logits,get_device
from .preprocessing import get_eval_transform
from .utils import CLASS_NAMES,CLASS_TO_IDX,DEFAULT_IMAGE_SIZE


OLD_SOURCE="OLD_15";NEW_SOURCE="NEW_15"


def sha256(path:Path)->str:return hashlib.sha256(path.read_bytes()).hexdigest()


@dataclass(frozen=True)
class FeatureBranchPrediction:
    source:str;raw_pred:str;raw_confidence:float;final_pred:str;final_confidence:float
    feature_ms:float;fusion_ms:float;logical_inference_ms:float;feature_error:str|None


@dataclass(frozen=True)
class P13FramePrediction:
    hand_detected:bool;bbox:tuple[int,int,int,int]|None;cnn_pred:str;cnn_confidence:float
    old:FeatureBranchPrediction;new:FeatureBranchPrediction;fallback_used:bool
    mediapipe_ms:float;roi_cnn_ms:float;fallback_cnn_ms:float;combined_loop_ms:float


class _State:
    def __init__(self,window:int=7,stable_frames:int=5,hand_grace:int=5)->None:
        self.smoother=PredictionSmoother(window);self.stable_frames=stable_frames;self.hand_grace=hand_grace
        self.frames_since_hand=hand_grace+1;self.stable_label=None;self.stable_count=0;self.source=None
    def reset(self):
        self.smoother.reset();self.frames_since_hand=self.hand_grace+1;self.stable_label=None;self.stable_count=0;self.source=None
    def update(self,probabilities:np.ndarray,source:str,threshold:float,hand_detected:bool):
        if self.source is not None and self.source!=source:self.stable_label=None;self.stable_count=0
        self.source=source;self.frames_since_hand=0 if hand_detected else self.frames_since_hand+1
        gesture,confidence,_=self.smoother.update(probabilities,source,threshold)
        visible=gesture if hand_detected or self.frames_since_hand<=self.hand_grace else "No hand"
        if visible==self.stable_label:self.stable_count+=1
        else:self.stable_label,self.stable_count=visible,1
        return visible,confidence


class P13SameFrameEvaluator:
    def __init__(self,roi_checkpoint="models/p8/best_roi_model.pth",fallback_checkpoint="models/p7/best_weighted_model.pth",
                 old_checkpoint="models/p10/best_feature_fusion_model.pth",new_checkpoint="models/p12/best_feature_fusion_v2_model.pth",
                 old_scaler="outputs/p10/feature_scaler.json",new_scaler="outputs/p12/feature_scaler_v2.json",
                 primary_threshold=.80,fallback_threshold=.85,smoothing_window=7,stable_frames=5,hand_grace=5,
                 roi_padding=.20,detection_confidence=.50,tracking_confidence=.50,device=None)->None:
        self.device=device or get_device();self.primary_threshold=float(primary_threshold);self.fallback_threshold=float(fallback_threshold)
        self.roi_padding=float(roi_padding);self.detection_confidence=float(detection_confidence);self.tracking_confidence=float(tracking_confidence)
        roi_path=Path(roi_checkpoint);roi_meta=_load_checkpoint(roi_path,self.device);fallback_meta=_load_checkpoint(Path(fallback_checkpoint),self.device)
        if not roi_meta.get("roi_enabled") or roi_meta["class_names"]!=list(CLASS_NAMES) or fallback_meta["class_to_idx"]!=CLASS_TO_IDX:
            raise RuntimeError("P7/P8 checkpoint mapping/ROI metadata mismatch.")
        self.roi_model=_build_model(roi_meta,self.device);self.fallback_model=_build_model(fallback_meta,self.device)
        for model in (self.roi_model,self.fallback_model):
            model.eval()
            for parameter in model.parameters():parameter.requires_grad=False
        old=torch.load(old_checkpoint,map_location=self.device,weights_only=False);new=torch.load(new_checkpoint,map_location=self.device,weights_only=False)
        for meta,name,features in ((old,"P10",FEATURE_NAMES),(new,"P12",FEATURE_NAMES_V2)):
            if meta.get("class_names")!=list(CLASS_NAMES) or meta.get("class_to_idx")!=CLASS_TO_IDX or meta.get("feature_names")!=features:
                raise RuntimeError(f"{name} checkpoint class/feature metadata mismatch.")
            if meta.get("roi_checkpoint_sha256")!=sha256(roi_path):raise RuntimeError(f"{name}/P8 SHA256 mismatch.")
            if meta.get("test_used") is not False:raise RuntimeError(f"{name} checkpoint test policy mismatch.")
        if new.get("p11_used_for_training") is not False:raise RuntimeError("P12 P11-data policy mismatch.")
        self.old_model=GestureFeatureFusionModel().to(self.device);self.old_model.load_state_dict(old["fusion_model_state_dict"],strict=True);self.old_model.eval()
        self.new_model=GestureFeatureFusionModelV2().to(self.device);self.new_model.load_state_dict(new["fusion_model_state_dict"],strict=True);self.new_model.eval()
        old_scaler_data=json.loads(Path(old_scaler).read_text(encoding="utf-8"));new_scaler_data=json.loads(Path(new_scaler).read_text(encoding="utf-8"))
        if old_scaler_data.get("feature_names")!=FEATURE_NAMES or new_scaler_data.get("feature_names")!=FEATURE_NAMES_V2:
            raise RuntimeError("OLD/NEW scaler feature-name mismatch.")
        if old_scaler_data.get("fit_split")!="train" or new_scaler_data.get("fit_split")!="train":raise RuntimeError("Scaler is not train-only.")
        self.old_mean=np.asarray(old["feature_mean"],np.float32);self.old_std=np.asarray(old["feature_std"],np.float32);self.old_eps=float(old.get("feature_scaler_epsilon",1e-6))
        self.new_mean=np.asarray(new["feature_mean"],np.float32);self.new_std=np.asarray(new["feature_std"],np.float32);self.new_eps=float(new.get("feature_scaler_epsilon",1e-6))
        if any(array.shape!=(15,) for array in (self.old_mean,self.old_std,self.new_mean,self.new_std)):raise RuntimeError("OLD/NEW scaler length !=15.")
        if not np.allclose(self.old_mean,np.asarray(old_scaler_data["mean"],np.float32)) or not np.allclose(self.new_mean,np.asarray(new_scaler_data["mean"],np.float32)):
            raise RuntimeError("Checkpoint/scaler values mismatch.")
        self.transform=get_eval_transform(DEFAULT_IMAGE_SIZE);self.old_state=_State(smoothing_window,stable_frames,hand_grace);self.new_state=_State(smoothing_window,stable_frames,hand_grace)
        self.hands=mp.solutions.hands.Hands(static_image_mode=False,max_num_hands=1,min_detection_confidence=detection_confidence,min_tracking_confidence=tracking_confidence)
        self._dummy_sanity()

    def _dummy_sanity(self):
        image=torch.zeros(1,3,224,224,device=self.device);geometry=torch.zeros(1,15,device=self.device)
        with torch.inference_mode():cnn=forward_logits(self.roi_model,image);fallback=forward_logits(self.fallback_model,image);old=self.old_model(cnn,geometry);new=self.new_model(cnn,geometry)
        for name,value in (("P8",cnn),("P7",fallback),("P10",old),("P12",new)):
            if tuple(value.shape)!=(1,6) or not torch.isfinite(value).all():raise RuntimeError(f"{name} dummy forward failed.")
        synthetic=np.asarray([[i*.03,(i%5)*.04] for i in range(21)],dtype=np.float64);synthetic[9]=(.4,.7);synthetic[17]=(.8,.6)
        if extract_geometric_features(synthetic).shape!=(15,) or extract_geometric_features_v2(synthetic).shape!=(15,):raise RuntimeError("Feature shape sanity failed.")

    def close(self):self.hands.close()
    def reset_states(self):self.old_state.reset();self.new_state.reset()
    def _detect(self,rgb):
        result=self.hands.process(rgb);hands=list(result.multi_hand_landmarks or [])
        if not hands:return HandROIResult(False,0,reason="no_hand_detected"),None
        landmarks=hands[0];height,width=rgb.shape[:2];xs=np.asarray([p.x*width for p in landmarks.landmark]);ys=np.asarray([p.y*height for p in landmarks.landmark])
        rw,rh=float(xs.max()-xs.min()),float(ys.max()-ys.min());x1=max(0,min(width,int(np.floor(xs.min()-rw*self.roi_padding))));x2=max(0,min(width,int(np.ceil(xs.max()+rw*self.roi_padding))))
        y1=max(0,min(height,int(np.floor(ys.min()-rh*self.roi_padding))));y2=max(0,min(height,int(np.ceil(ys.max()+rh*self.roi_padding))))
        if x2<=x1 or y2<=y1:return HandROIResult(False,1,reason="invalid_roi"),None
        return HandROIResult(True,1,x1,y1,x2,y2,x2-x1,y2-y1,float((x2-x1)*(y2-y1)/(width*height)),None,""),landmarks
    def _logits(self,image,model):
        tensor=self.transform(image).unsqueeze(0).to(self.device)
        with torch.inference_mode():return forward_logits(model,tensor)
    @staticmethod
    def _probabilities(logits):return torch.softmax(logits,1)[0].cpu().numpy()
    @staticmethod
    def _raw(probabilities):index=int(probabilities.argmax());return CLASS_NAMES[index],float(probabilities[index])

    def infer(self,frame_bgr:np.ndarray)->P13FramePrediction:
        loop_start=time.perf_counter();rgb=cv2.cvtColor(frame_bgr,cv2.COLOR_BGR2RGB);image=Image.fromarray(rgb,mode="RGB")
        start=time.perf_counter();detection,landmarks=self._detect(rgb);mediapipe_ms=1000*(time.perf_counter()-start)
        bbox=None;roi_cnn_ms=0.0;fallback_cnn_ms=0.0;fallback_logits=None
        old_feature_ms=new_feature_ms=old_fusion_ms=new_fusion_ms=0.0;old_error=new_error=None
        if detection.detected and landmarks is not None:
            bbox=(int(detection.x_min),int(detection.y_min),int(detection.x_max),int(detection.y_max));start=time.perf_counter();cnn_logits=self._logits(crop_hand_roi(image,detection),self.roi_model);roi_cnn_ms=1000*(time.perf_counter()-start)
            cnn_prob=self._probabilities(cnn_logits);cnn_pred,cnn_conf=self._raw(cnn_prob)
            try:
                start=time.perf_counter();old_raw=extract_geometric_features(landmarks);old_geometry=(old_raw-self.old_mean)/(self.old_std+self.old_eps);old_feature_ms=1000*(time.perf_counter()-start)
                if old_geometry.shape!=(15,) or not np.isfinite(old_geometry).all():raise ValueError("OLD standardized features invalid")
                start=time.perf_counter()
                with torch.inference_mode():old_logits=self.old_model(cnn_logits,torch.from_numpy(old_geometry).unsqueeze(0).to(self.device))
                old_fusion_ms=1000*(time.perf_counter()-start);old_prob=self._probabilities(old_logits);old_source=OLD_SOURCE
            except Exception as exc:old_error=f"{type(exc).__name__}: {exc}";old_prob=None;old_source=FALLBACK_SOURCE
            try:
                start=time.perf_counter();new_raw=extract_geometric_features_v2(landmarks);new_geometry=(new_raw-self.new_mean)/(self.new_std+self.new_eps);new_feature_ms=1000*(time.perf_counter()-start)
                if new_geometry.shape!=(15,) or not np.isfinite(new_geometry).all():raise ValueError("NEW standardized features invalid")
                start=time.perf_counter()
                with torch.inference_mode():new_logits=self.new_model(cnn_logits,torch.from_numpy(new_geometry).unsqueeze(0).to(self.device))
                new_fusion_ms=1000*(time.perf_counter()-start);new_prob=self._probabilities(new_logits);new_source=NEW_SOURCE
            except Exception as exc:new_error=f"{type(exc).__name__}: {exc}";new_prob=None;new_source=FALLBACK_SOURCE
            if old_prob is None or new_prob is None:
                start=time.perf_counter();fallback_logits=self._logits(image,self.fallback_model);fallback_cnn_ms=1000*(time.perf_counter()-start);fallback_prob=self._probabilities(fallback_logits)
                if old_prob is None:old_prob=fallback_prob
                if new_prob is None:new_prob=fallback_prob
            old_threshold=self.primary_threshold if old_source==OLD_SOURCE else self.fallback_threshold
            new_threshold=self.primary_threshold if new_source==NEW_SOURCE else self.fallback_threshold
        else:
            start=time.perf_counter();fallback_logits=self._logits(image,self.fallback_model);fallback_cnn_ms=1000*(time.perf_counter()-start)
            old_prob=new_prob=self._probabilities(fallback_logits);cnn_pred,cnn_conf=self._raw(old_prob);old_source=new_source=FALLBACK_SOURCE
            old_threshold=new_threshold=self.fallback_threshold
        old_raw_pred,old_raw_conf=self._raw(old_prob);new_raw_pred,new_raw_conf=self._raw(new_prob)
        old_final,old_final_conf=self.old_state.update(old_prob,old_source,old_threshold,bool(detection.detected))
        new_final,new_final_conf=self.new_state.update(new_prob,new_source,new_threshold,bool(detection.detected))
        shared_model_ms=roi_cnn_ms if detection.detected else fallback_cnn_ms
        old_logical=mediapipe_ms+shared_model_ms+old_feature_ms+old_fusion_ms+(fallback_cnn_ms if detection.detected and old_error else 0)
        new_logical=mediapipe_ms+shared_model_ms+new_feature_ms+new_fusion_ms+(fallback_cnn_ms if detection.detected and new_error else 0)
        combined=1000*(time.perf_counter()-loop_start)
        return P13FramePrediction(bool(detection.detected),bbox,cnn_pred,cnn_conf,
            FeatureBranchPrediction(old_source,old_raw_pred,old_raw_conf,old_final,old_final_conf,old_feature_ms,old_fusion_ms,old_logical,old_error),
            FeatureBranchPrediction(new_source,new_raw_pred,new_raw_conf,new_final,new_final_conf,new_feature_ms,new_fusion_ms,new_logical,new_error),
            not detection.detected or old_error is not None or new_error is not None,mediapipe_ms,roi_cnn_ms,fallback_cnn_ms,combined)
