"""P11 static same-frame and synthetic reporting smoke tests; camera/test split not used."""

from __future__ import annotations

from pathlib import Path
import tempfile

import cv2
import pandas as pd

from src.live_evaluation import SameFrameEvaluator
from src.live_metrics import finalize_outputs
from src.utils import CLASS_NAMES


def main() -> int:
    manifest = pd.read_csv("outputs/p8/roi_manifest.csv")
    sample = manifest[(manifest.split == "val") & manifest.detected.astype(bool)].iloc[0]
    frame = cv2.imread(str(Path(sample.filepath)))
    assert frame is not None
    evaluator = SameFrameEvaluator()
    try:
        prediction = evaluator.infer(frame)
        assert prediction.before.source in {"ROI", "FULLFRAME_FALLBACK"}
        assert prediction.after.source in {"FUSION", "FULLFRAME_FALLBACK", "GEOMETRY_FAILURE_FALLBACK"}
        assert prediction.before.inference_ms > 0 and prediction.after.inference_ms > 0
    finally:
        evaluator.close()

    rows = []
    for index, class_name in enumerate(CLASS_NAMES):
        for repeat in range(2):
            before = class_name if repeat == 0 else ("Unknown" if index % 2 == 0 else CLASS_NAMES[(index+1) % 6])
            after = class_name if not (class_name == "V" and repeat == 1) else "No hand"
            rows.append({
                "ground_truth": class_name, "hand_detected": repeat == 0,
                "before_final_pred": before, "after_final_pred": after,
                "before_final_confidence": 0.8, "after_final_confidence": 0.9,
                "before_inference_ms": 30+index, "after_inference_ms": 34+index,
                "combined_loop_fps": 18.0, "before_correct": before == class_name,
                "after_correct": after == class_name,
                "before_source": "ROI" if repeat == 0 else "FULLFRAME_FALLBACK",
                "after_source": "FUSION" if repeat == 0 else "FULLFRAME_FALLBACK",
            })
    with tempfile.TemporaryDirectory(prefix="p11_metrics_") as directory:
        output = Path(directory)
        result = finalize_outputs(
            pd.DataFrame(rows),
            {"gesture_order": list(CLASS_NAMES), "prepare_seconds": 3, "test_seconds": 10},
            True, output,
        )
        required = {
            "p11_summary.csv", "p11_per_class_metrics.csv", "p11_paired_comparison.csv",
            "p11_before_confusion_matrix.png", "p11_after_confusion_matrix.png",
            "p11_before_vs_after.png", "p11_per_class_recall.png", "p11_report.txt",
        }
        assert required.issubset({path.name for path in output.iterdir()})
        assert result["paired"]["total_frames"] == 12
    print("test_live_evaluation: PASS")
    return 0


if __name__ == "__main__": raise SystemExit(main())
