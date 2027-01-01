"""P13 controlled OLD-15 vs NEW-15 same-frame webcam evaluation."""

from __future__ import annotations

import argparse
import csv
from datetime import datetime,timezone
import json
import math
from pathlib import Path
import time

import cv2
import pandas as pd

from src.p13_live_evaluation import P13SameFrameEvaluator
from src.p13_live_metrics import finalize_p13,print_console
from src.utils import CLASS_NAMES


OUTPUT=Path("outputs/p13");FRAME_CSV=OUTPUT/"p13_frame_predictions.csv";CONFIG=OUTPUT/"p13_session_config.json";LOG=OUTPUT/"p13_session_log.txt"
PREPARE_SECONDS=3.0;TEST_SECONDS=10.0
COLUMNS=["frame_id","timestamp","ground_truth","class_elapsed_sec","hand_detected","bbox_available","cnn_pred","cnn_confidence",
         "old_source","old_raw_pred","old_raw_confidence","old_final_pred","old_final_confidence","old_correct","old_raw_correct",
         "new_source","new_raw_pred","new_raw_confidence","new_final_pred","new_final_confidence","new_correct","new_raw_correct",
         "old_feature_error","new_feature_error","fallback_used","mediapipe_ms","roi_cnn_ms","fallback_cnn_ms","old_feature_ms","new_feature_ms",
         "old_fusion_ms","new_fusion_ms","old_inference_ms","new_inference_ms","combined_loop_ms"]


def build_parser():
    parser=argparse.ArgumentParser(description="P13 OLD 15 vs NEW 15 same-frame controlled live test.")
    parser.add_argument("--camera",type=int,default=0);parser.add_argument("--prepare-seconds",type=float,default=PREPARE_SECONDS);parser.add_argument("--test-seconds",type=float,default=TEST_SECONDS)
    parser.add_argument("--width",type=int,default=0);parser.add_argument("--height",type=int,default=0);parser.add_argument("--debug",action="store_true");parser.add_argument("--smoke-test",action="store_true")
    return parser


def now():return datetime.now(timezone.utc).astimezone().isoformat(timespec="milliseconds")
def log(message):
    line=f"{now()} | {message}";print(line,flush=True)
    with LOG.open("a",encoding="utf-8") as stream:stream.write(line+"\n")
def put(frame,text,position,scale=.65,color=(255,255,255),thickness=2):cv2.putText(frame,text,position,cv2.FONT_HERSHEY_SIMPLEX,scale,color,thickness,cv2.LINE_AA)
def color(pred,truth):return (30,220,30) if pred==truth else (0,190,255) if pred in {"Unknown","No hand"} else (30,30,230)


def ready(frame):
    h,w=frame.shape[:2];put(frame,"P13 OLD 15 vs NEW 15 LIVE TEST",(20,55),.9,(30,240,240),3);put(frame,"Press SPACE to start",(20,h//2),.85);put(frame,"Press Q to quit",(20,h//2+45),.75);put(frame,"One MediaPipe + one ROI CNN forward per frame",(20,h-35),.55,(180,230,180),1)


def overlay(frame,result,truth,phase,elapsed,duration,frame_id,debug):
    h,w=frame.shape[:2]
    if result.bbox is not None:
        x1,y1,x2,y2=result.bbox;cv2.rectangle(frame,(x1,y1),(x2,y2),(0,255,0),2)
    cv2.rectangle(frame,(0,0),(w,105),(0,0,0),-1);put(frame,"P13 OLD 15 vs NEW 15",(15,28),.68,(30,240,240),2)
    if phase=="prepare":put(frame,f"PREPARE: {truth}",(15,72),1.1,(0,220,255),3);put(frame,str(max(1,math.ceil(duration-elapsed))),(w-85,75),1.4,(0,220,255),3)
    else:put(frame,f"GROUND TRUTH: {truth}",(15,68),1.0,(255,255,255),3);put(frame,f"RECORDING {elapsed:.1f}/{duration:.1f}s",(w-315,65),.62,(30,30,240),2)
    mid=w//2;cv2.line(frame,(mid,112),(mid,h-48),(200,200,200),1);put(frame,"OLD 15",(20,145),.8,(255,220,100),2);put(frame,f"Pred: {result.old.final_pred}",(20,184),.75,color(result.old.final_pred,truth),2);put(frame,f"Conf: {100*result.old.final_confidence:.1f}%",(20,216),.58);put(frame,f"Source: {result.old.source}",(20,246),.48)
    put(frame,"NEW 15",(mid+20,145),.8,(100,220,255),2);put(frame,f"Pred: {result.new.final_pred}",(mid+20,184),.75,color(result.new.final_pred,truth),2);put(frame,f"Conf: {100*result.new.final_confidence:.1f}%",(mid+20,216),.58);put(frame,f"Source: {result.new.source}",(mid+20,246),.48)
    put(frame,f"Hand: {'DETECTED' if result.hand_detected else 'NOT DETECTED'}",(20,280),.55,(50,240,50) if result.hand_detected else (0,190,255),1)
    if debug:put(frame,f"OLD raw {result.old.raw_pred}:{result.old.raw_confidence:.2f} | NEW raw {result.new.raw_pred}:{result.new.raw_confidence:.2f}",(20,310),.48,(220,220,220),1)
    fps=1000/max(result.combined_loop_ms,1e-9);cv2.rectangle(frame,(0,h-44),(w,h),(0,0,0),-1);put(frame,f"Frame {frame_id} | FPS {fps:.1f} | Q abort | S screenshot",(15,h-16),.52,(255,255,255),1)


def save_config(config):CONFIG.write_text(json.dumps(config,indent=2)+"\n",encoding="utf-8")
def empty_report():
    (OUTPUT/"p13_report.txt").write_text("="*40+"\nP13 OLD 15 VS NEW 15 LIVE TEST\n"+"="*40+"\n\nSession completed: NO\nFrames: 0\nTraining: NO\nTest split used: NO\n\nP13 INCOMPLETE\n",encoding="utf-8")


def main():
    args=build_parser().parse_args()
    if args.camera<0 or args.prepare_seconds<=0 or args.test_seconds<=0 or args.width<0 or args.height<0:raise ValueError("Invalid camera/time/resolution arguments.")
    OUTPUT.mkdir(parents=True,exist_ok=True);evaluator=P13SameFrameEvaluator()
    print("Static validation: P8/P10/P12/mapping/scalers/dummy/features PASS");print("Shared MediaPipe/ROI/P8 logits: ENABLED; training/actions: DISABLED")
    if args.smoke_test:evaluator.close();LOG.write_text(f"{now()} | P13 static smoke PASS; camera not opened.\n",encoding="utf-8");print("P13 static smoke: PASS (no live result claimed)");return 0
    config={"datetime_started":now(),"datetime_finished":None,"camera_index":args.camera,"resolution":None,"class_order":list(CLASS_NAMES),
            "prepare_seconds":args.prepare_seconds,"test_seconds":args.test_seconds,"p8_checkpoint":"models/p8/best_roi_model.pth",
            "p10_checkpoint":"models/p10/best_feature_fusion_model.pth","p12_checkpoint":"models/p12/best_feature_fusion_v2_model.pth",
            "old_feature_version":"P10 OLD 15","new_feature_version":"P12 optimized V2 15","old_scaler_source":"P10 checkpoint + outputs/p10/feature_scaler.json",
            "new_scaler_source":"P12 checkpoint + outputs/p12/feature_scaler_v2.json","mediapipe_static_image_mode":False,"mediapipe_detection_threshold":.50,
            "mediapipe_tracking_threshold":.50,"roi_padding":.20,"primary_threshold":.80,"fallback_threshold":.85,"smoothing_window":7,
            "stable_frames":5,"hand_grace":5,"cooldown_seconds":1.5,"device":str(evaluator.device),"same_frame":True,"shared_mediapipe":True,
            "shared_roi":True,"shared_roi_cnn":True,"training":False,"test_split_used":False,"p13_frames_training_policy":"evaluation_only",
            "session_completed":False,"completed_classes":[]}
    LOG.write_text("",encoding="utf-8");save_config(config);capture=cv2.VideoCapture(args.camera)
    if args.width>0:capture.set(cv2.CAP_PROP_FRAME_WIDTH,args.width)
    if args.height>0:capture.set(cv2.CAP_PROP_FRAME_HEIGHT,args.height)
    frame_id=0;completed_classes=[];aborted=False;started=False;session_error=None;screenshot_dir=OUTPUT/"screenshots"
    with FRAME_CSV.open("w",newline="",encoding="utf-8-sig") as stream:
        writer=csv.DictWriter(stream,fieldnames=COLUMNS);writer.writeheader();stream.flush()
        try:
            if not capture.isOpened():raise RuntimeError(f"Cannot open camera {args.camera}.")
            warmup=0;first=None
            for _ in range(25):
                ok,candidate=capture.read()
                if ok and candidate is not None:warmup+=1;first=candidate
            if warmup==0 or first is None:raise RuntimeError("Camera opened but warmup failed.")
            h,w=first.shape[:2];config["resolution"]={"width":w,"height":h};save_config(config);log(f"Camera opened once; warmup={warmup}/25; {w}x{h}")
            while not started:
                ok,frame=capture.read()
                if not ok or frame is None:raise RuntimeError("Camera read failed before start.")
                ready(frame);cv2.imshow("P13 OLD vs NEW Same-Frame",frame);key=cv2.waitKey(1)&0xFF
                if key==ord("q"):aborted=True;break
                if key==32:started=True;log("SPACE pressed; P13 session started")
            for truth in list(CLASS_NAMES) if started and not aborted else []:
                phase_start=time.perf_counter()
                while time.perf_counter()-phase_start<args.prepare_seconds:
                    ok,frame=capture.read()
                    if not ok or frame is None:raise RuntimeError(f"Camera failure during {truth} prepare.")
                    result=evaluator.infer(frame);elapsed=time.perf_counter()-phase_start;overlay(frame,result,truth,"prepare",elapsed,args.prepare_seconds,frame_id,args.debug);cv2.imshow("P13 OLD vs NEW Same-Frame",frame);key=cv2.waitKey(1)&0xFF
                    if key==ord("q"):aborted=True;break
                    if key==ord("s"):screenshot_dir.mkdir(parents=True,exist_ok=True);cv2.imwrite(str(screenshot_dir/f"{truth}_prepare_{int(time.time()*1000)}.png"),frame)
                if aborted:break
                evaluator.reset_states();log(f"TEST start {truth}; OLD/NEW state reset");test_start=time.perf_counter();class_frames=0
                while time.perf_counter()-test_start<args.test_seconds:
                    ok,frame=capture.read()
                    if not ok or frame is None:raise RuntimeError(f"Camera failure during {truth} test.")
                    result=evaluator.infer(frame);elapsed=time.perf_counter()-test_start;frame_id+=1;class_frames+=1;detected=result.hand_detected
                    row={"frame_id":frame_id,"timestamp":now(),"ground_truth":truth,"class_elapsed_sec":f"{elapsed:.6f}","hand_detected":detected,"bbox_available":result.bbox is not None,
                         "cnn_pred":result.cnn_pred,"cnn_confidence":f"{result.cnn_confidence:.8f}","old_source":result.old.source,"old_raw_pred":result.old.raw_pred,"old_raw_confidence":f"{result.old.raw_confidence:.8f}",
                         "old_final_pred":result.old.final_pred,"old_final_confidence":f"{result.old.final_confidence:.8f}","old_correct":result.old.final_pred==truth,"old_raw_correct":detected and result.old.raw_pred==truth,
                         "new_source":result.new.source,"new_raw_pred":result.new.raw_pred,"new_raw_confidence":f"{result.new.raw_confidence:.8f}","new_final_pred":result.new.final_pred,"new_final_confidence":f"{result.new.final_confidence:.8f}",
                         "new_correct":result.new.final_pred==truth,"new_raw_correct":detected and result.new.raw_pred==truth,"old_feature_error":result.old.feature_error or "","new_feature_error":result.new.feature_error or "","fallback_used":result.fallback_used,
                         "mediapipe_ms":f"{result.mediapipe_ms:.6f}","roi_cnn_ms":f"{result.roi_cnn_ms:.6f}","fallback_cnn_ms":f"{result.fallback_cnn_ms:.6f}","old_feature_ms":f"{result.old.feature_ms:.6f}","new_feature_ms":f"{result.new.feature_ms:.6f}",
                         "old_fusion_ms":f"{result.old.fusion_ms:.6f}","new_fusion_ms":f"{result.new.fusion_ms:.6f}","old_inference_ms":f"{result.old.logical_inference_ms:.6f}","new_inference_ms":f"{result.new.logical_inference_ms:.6f}","combined_loop_ms":f"{result.combined_loop_ms:.6f}"}
                    writer.writerow(row);stream.flush()
                    if result.old.feature_error or result.new.feature_error:log(f"Frame {frame_id} feature error OLD={result.old.feature_error} NEW={result.new.feature_error}")
                    overlay(frame,result,truth,"test",elapsed,args.test_seconds,frame_id,args.debug);cv2.imshow("P13 OLD vs NEW Same-Frame",frame);key=cv2.waitKey(1)&0xFF
                    if key==ord("q"):aborted=True;break
                    if key==ord("s"):screenshot_dir.mkdir(parents=True,exist_ok=True);cv2.imwrite(str(screenshot_dir/f"{truth}_test_{frame_id}.png"),frame)
                if aborted:break
                if class_frames>0:completed_classes.append(truth);log(f"TEST complete {truth}; frames={class_frames}")
        except Exception as exc:session_error=f"{type(exc).__name__}: {exc}";log(f"SESSION ERROR: {session_error}")
        finally:capture.release();cv2.destroyAllWindows();evaluator.close()
    completed=set(completed_classes)==set(CLASS_NAMES);config.update({"datetime_finished":now(),"session_completed":completed,"completed_classes":completed_classes,"aborted":aborted,"session_error":session_error});save_config(config);log(f"Session exit completed={completed}; classes={completed_classes}; frames={frame_id}")
    data=pd.read_csv(FRAME_CSV)
    if data.empty:empty_report();print(f"P13 INCOMPLETE: no TEST frames. Error: {session_error or 'none'}");return 2
    results=finalize_p13(data,config,completed,OUTPUT);print_console(results,completed);return 0 if completed else 2


if __name__=="__main__":raise SystemExit(main())
