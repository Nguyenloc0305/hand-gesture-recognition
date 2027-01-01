"""AFTER demo: P10 CNN logits + 15 geometry; P7 fallback; no OS actions."""

from pathlib import Path

from src.fusion_inference import FUSION_SOURCE, FusionGestureRecognizer
from src.p10_demo_runtime import run_live, update_comparison_csv
from webcam_demo import create_parser, validate_args


def main() -> int:
    parser = create_parser(control=False); parser.description = "P10 AFTER: CNN + 15 geometric features."
    parser.add_argument("--smoke-test", action="store_true", help="Validate P7/P8/P10/scaler without camera.")
    args = parser.parse_args(); validate_args(args)
    recognizer = FusionGestureRecognizer(
        fusion_threshold=args.roi_threshold, fallback_threshold=args.fallback_threshold,
        smoothing_window=args.smoothing_window, hand_grace_frames=args.hand_grace_frames,
    )
    print("MODE: AFTER — CNN + 15 GEOMETRIC FEATURES")
    print("P7/P8/P10 checkpoints + train-only scaler + dummy fusion: PASS")
    if args.smoke_test:
        recognizer.close(); update_comparison_csv(); print("demo_after static smoke: PASS"); return 0
    run_live(args, recognizer, "AFTER — CNN + 15 GEOMETRIC FEATURES", FUSION_SOURCE,
             Path("outputs/comparison/after_webcam_report.txt"), "AFTER — CNN + 15 GEOMETRIC FEATURES")
    return 0


if __name__ == "__main__": raise SystemExit(main())
