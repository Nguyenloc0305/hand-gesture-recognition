"""P9 gesture-control app. Dry-run is the default; real actions require --enable-actions."""

from __future__ import annotations

from src.gesture_controller import GestureController
from webcam_demo import create_parser, run_webcam


def main() -> int:
    args = create_parser(control=True).parse_args()
    if args.enable_actions:
        try:
            import pyautogui  # noqa: F401 - startup dependency check only
        except ImportError as exc:
            raise RuntimeError("--enable-actions yêu cầu pyautogui; cài requirements.txt trước.") from exc
        print("WARNING: REAL ACTIONS ENABLED by explicit user flag.")
    else:
        print("Control mode: DRY RUN (real actions disabled).")
    controller = GestureController(
        stable_frames=args.stable_frames, cooldown=args.cooldown, enable_actions=args.enable_actions,
    )
    run_webcam(args, controller=controller)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
