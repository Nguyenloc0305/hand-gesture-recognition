"""P13 static shared-inference and temporary synthetic reporting smoke tests."""

from __future__ import annotations

from pathlib import Path
import tempfile

import cv2
import pandas as pd

from src.p13_live_evaluation import P13SameFrameEvaluator
from src.p13_live_metrics import finalize_p13
from src.utils import CLASS_NAMES


def main()->int:
    manifest=pd.read_csv("outputs/p8/roi_manifest.csv");sample=manifest[(manifest.split=="val")&manifest.detected.astype(bool)].iloc[0]
    frame=cv2.imread(str(Path(sample.filepath)));assert frame is not None;evaluator=P13SameFrameEvaluator()
    try:
        prediction=evaluator.infer(frame);assert prediction.hand_detected;assert prediction.old.source=="OLD_15";assert prediction.new.source=="NEW_15"
        assert prediction.old.feature_error is None and prediction.new.feature_error is None
    finally:evaluator.close()
    rows=[]
    for index,name in enumerate(CLASS_NAMES):
        for repeat in range(3):
            detected=repeat!=2;old=name if repeat==0 else "Unknown";new=name if repeat<2 else "No hand"
            rows.append({"ground_truth":name,"hand_detected":detected,"old_raw_pred":name if detected else "A","new_raw_pred":name if detected else "A",
                         "old_final_pred":old,"new_final_pred":new,"old_raw_correct":detected,"new_raw_correct":detected,
                         "old_correct":old==name,"new_correct":new==name,"old_raw_confidence":.8,"new_raw_confidence":.85,
                         "old_final_confidence":.75,"new_final_confidence":.82,"old_inference_ms":30.,"new_inference_ms":31.,
                         "old_source":"OLD_15" if detected else "FULLFRAME_FALLBACK","new_source":"NEW_15" if detected else "FULLFRAME_FALLBACK",
                         "mediapipe_ms":10.,"roi_cnn_ms":15. if detected else 0.,"old_feature_ms":.1,"new_feature_ms":.12,
                         "old_fusion_ms":.2,"new_fusion_ms":.21,"combined_loop_ms":28.})
    with tempfile.TemporaryDirectory(prefix="p13_metrics_") as directory:
        output=Path(directory);config={"class_order":list(CLASS_NAMES),"prepare_seconds":3,"test_seconds":10}
        results=finalize_p13(pd.DataFrame(rows),config,True,output)
        required={"p13_report.txt","p13_summary.csv","p13_per_class_metrics.csv","p13_paired_comparison.csv","p13_per_class_paired.csv",
                  "p13_old15_confusion_matrix.png","p13_new15_confusion_matrix.png","p13_old15_raw_confusion.png","p13_new15_raw_confusion.png",
                  "p13_old_vs_new_overall.png","p13_old_vs_new_per_class_recall.png","p13_old_vs_new_raw_recall.png"}
        assert required.issubset({path.name for path in output.iterdir()});assert results["paired"]["all_frames"]==18
    print("test_p13_live_evaluation: PASS");return 0


if __name__=="__main__":raise SystemExit(main())
