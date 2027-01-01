"""P12 optimized NEW-15 display demo; OS actions are always disabled."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
import time

import cv2

from src.fusion_inference_v2 import FUSION_V2_SOURCE,OptimizedFusionRecognizer
from src.gesture_controller import GestureController
from webcam_demo import create_parser,validate_args


MODE="OPTIMIZED — CNN + NEW 15 GEOMETRIC FEATURES"


def overlay(frame,result,fps):
    if result.bbox is not None:
        x1,y1,x2,y2=result.bbox;cv2.rectangle(frame,(x1,y1),(x2,y2),(0,255,0),2)
    lines=[f"MODE: {MODE}",f"Gesture: {result.gesture}",f"Confidence: {100*result.confidence:.1f}%",
           f"Source: {result.source}",f"FPS: {fps:.1f}","Geometric features: NEW 15"]
    for index,text in enumerate(lines):cv2.putText(frame,text,(12,28+27*index),cv2.FONT_HERSHEY_SIMPLEX,.60,(30,240,30),2)


def main()->int:
    parser=create_parser(control=False);parser.description="P12 optimized V2 fusion demo.";parser.add_argument("--smoke-test",action="store_true")
    args=parser.parse_args();validate_args(args)
    recognizer=OptimizedFusionRecognizer(fusion_threshold=args.roi_threshold,fallback_threshold=args.fallback_threshold,
                                         smoothing_window=args.smoothing_window,hand_grace_frames=args.hand_grace_frames)
    print(f"MODE: {MODE}");print("P7/P8/P12 checkpoints + V2 scaler + dummy forward: PASS")
    if args.smoke_test:recognizer.close();print("demo_optimized static smoke: PASS");return 0
    controller=GestureController(stable_frames=args.stable_frames,cooldown=args.cooldown,enable_actions=False,action_log="outputs/p12/optimized_action_log.csv")
    capture=cv2.VideoCapture(args.camera);stats={"frames":0,"fusion":0,"fallback":0,"counts":Counter(),"inference":0.0,"fps":0.0};previous=time.perf_counter();ema=0.0;previous_source=None
    try:
        if not capture.isOpened():raise RuntimeError("Không mở được camera.")
        if not any(capture.read()[0] for _ in range(5)):raise RuntimeError("Camera không đọc được warm-up frame.")
        while True:
            ok,frame=capture.read()
            if not ok or frame is None:break
            if args.mirror:frame=cv2.flip(frame,1)
            start=time.perf_counter();result=recognizer.recognize(frame);elapsed=time.perf_counter()-start;now=time.perf_counter();current=1/max(now-previous,1e-9);previous=now;ema=current if ema==0 else .9*ema+.1*current
            if previous_source is not None and result.source!=previous_source:controller.reset_stability()
            previous_source=result.source;controller.update(result.gesture,result.confidence,result.source,result.action_hand_evidence)
            stats["frames"]+=1;stats["fusion" if result.source==FUSION_V2_SOURCE else "fallback"]+=1;stats["counts"][result.gesture]+=1;stats["inference"]+=elapsed;stats["fps"]+=ema
            overlay(frame,result,ema)
            if not args.headless:
                cv2.imshow(MODE,frame);key=cv2.waitKey(1)&0xFF
                if key==ord("q"):break
                if key==ord("r"):recognizer.reset();controller.reset()
            if args.max_frames>0 and stats["frames"]>=args.max_frames:break
    finally:capture.release();cv2.destroyAllWindows();recognizer.close()
    if not stats["frames"]:raise RuntimeError("No optimized inference frame processed.")
    lines=["P12 OPTIMIZED RUNTIME STATISTICS",f"Frames processed: {stats['frames']}",f"Fusion V2 frames: {stats['fusion']}",
           f"Fallback frames: {stats['fallback']}",f"Average FPS: {stats['fps']/stats['frames']:.3f}",
           f"Average inference time: {1000*stats['inference']/stats['frames']:.3f} ms","Runtime statistics without ground-truth are not accuracy."]
    Path("outputs/p12/optimized_live_latest.txt").write_text("\n".join(lines)+"\n",encoding="utf-8")
    return 0


if __name__=="__main__":raise SystemExit(main())
