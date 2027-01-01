"""BEFORE demo: frozen P9 CNN hybrid baseline; display/dry-run only."""

from pathlib import Path

from src.inference import HybridGestureRecognizer, ROI_SOURCE
from src.p10_demo_runtime import run_live, update_comparison_csv
from webcam_demo import create_parser, validate_args


def main() -> int:
    parser = create_parser(control=False); parser.description = "P10 BEFORE: frozen P9 baseline."
    parser.add_argument("--smoke-test", action="store_true", help="Validate checkpoints/dummy forwards without camera.")
    args = parser.parse_args(); validate_args(args)
    recognizer = HybridGestureRecognizer(
        roi_threshold=args.roi_threshold, fallback_threshold=args.fallback_threshold,
        smoothing_window=args.smoothing_window, hand_grace_frames=args.hand_grace_frames,
    )
    print("MODE: BEFORE — CNN HYBRID BASELINE")
    print("P8/P7 checkpoint validation + dummy forwards: PASS")
    if args.smoke_test:
        recognizer.close(); update_comparison_csv(); print("demo_before static smoke: PASS"); return 0
    run_live(args, recognizer, "BEFORE — CNN HYBRID BASELINE", ROI_SOURCE,
             Path("outputs/comparison/before_live_latest.txt"), "BEFORE — CNN HYBRID BASELINE")
    return 0


if __name__ == "__main__": raise SystemExit(main())

