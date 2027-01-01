"""Safe, edge-triggered P9 gesture actions with stability, cooldown and CSV audit logging."""

from __future__ import annotations

import csv
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path


GESTURE_ACTIONS: dict[str, str | None] = {
    "A": "previous_slide",
    "B": "volume_down",
    "C": None,
    "Five": "volume_up",
    "Point": "next_slide",
    "V": "play_pause",
}

ACTION_KEYS = {
    "next_slide": "right", "previous_slide": "left", "play_pause": "space",
    "volume_up": "volumeup", "volume_down": "volumedown",
}


@dataclass(frozen=True)
class ActionDecision:
    gesture: str
    confidence: float
    source: str
    action: str | None
    executed: bool
    reason: str
    stable_count: int
    cooldown_remaining: float


class GestureController:
    def __init__(
        self,
        stable_frames: int = 5,
        cooldown: float = 1.5,
        enable_actions: bool = False,
        action_log: str | Path = "outputs/p9/action_log.csv",
        mapping: dict[str, str | None] | None = None,
    ) -> None:
        if stable_frames <= 0 or cooldown < 0:
            raise ValueError("stable_frames phải >0 và cooldown phải >=0.")
        self.stable_frames, self.cooldown = int(stable_frames), float(cooldown)
        self.enable_actions = bool(enable_actions)
        self.mapping = dict(GESTURE_ACTIONS if mapping is None else mapping)
        self.action_log = Path(action_log)
        self.action_log.parent.mkdir(parents=True, exist_ok=True)
        if not self.action_log.exists():
            with self.action_log.open("w", newline="", encoding="utf-8-sig") as stream:
                csv.DictWriter(stream, fieldnames=[
                    "timestamp", "gesture", "confidence", "source", "action", "executed", "reason"
                ]).writeheader()
        self.last_gesture: str | None = None
        self.stable_count = 0
        self.last_triggered_gesture: str | None = None
        self.last_action_time = float("-inf")
        self.armed = True

    def reset(self) -> None:
        self.last_gesture = None
        self.stable_count = 0
        self.last_triggered_gesture = None
        self.last_action_time = float("-inf")
        self.armed = True

    def reset_stability(self) -> None:
        self.last_gesture = None
        self.stable_count = 0

    def _execute(self, action: str) -> None:
        if action not in ACTION_KEYS:
            raise ValueError(f"Action không an toàn/không hỗ trợ: {action}")
        try:
            import pyautogui
        except ImportError as exc:
            raise RuntimeError("pyautogui chưa được cài; dùng --dry-run hoặc cài requirements.txt.") from exc
        pyautogui.press(ACTION_KEYS[action])

    def _log(self, decision: ActionDecision) -> None:
        with self.action_log.open("a", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=[
                "timestamp", "gesture", "confidence", "source", "action", "executed", "reason"
            ])
            writer.writerow({
                "timestamp": datetime.now(timezone.utc).astimezone().isoformat(timespec="milliseconds"),
                "gesture": decision.gesture, "confidence": f"{decision.confidence:.6f}",
                "source": decision.source, "action": decision.action or "",
                "executed": decision.executed, "reason": decision.reason,
            })

    def update(
        self,
        gesture: str,
        confidence: float,
        source: str,
        hand_evidence_valid: bool,
        now: float | None = None,
    ) -> ActionDecision:
        current_time = time.monotonic() if now is None else float(now)
        cooldown_remaining = max(0.0, self.cooldown - (current_time - self.last_action_time))
        action: str | None = None; executed = False
        if not hand_evidence_valid:
            self.last_gesture, self.stable_count, self.armed = None, 0, True
            reason = "hand_not_present"
        elif gesture in {"Unknown", "No hand"}:
            self.last_gesture, self.stable_count, self.armed = None, 0, True
            reason = "unknown"
        else:
            if gesture != self.last_gesture:
                self.last_gesture, self.stable_count, self.armed = gesture, 1, True
            else:
                self.stable_count += 1
            action = self.mapping.get(gesture)
            if action is None:
                reason = "no_action"
            elif self.stable_count < self.stable_frames:
                reason = "unstable"
            elif not self.armed:
                reason = "disarmed"
            elif cooldown_remaining > 0:
                reason = "cooldown"
            else:
                if self.enable_actions:
                    self._execute(action); executed = True; reason = "stable"
                else:
                    print(f"ACTION: {action}", flush=True); reason = "dry_run"
                self.last_action_time = current_time
                self.last_triggered_gesture = gesture
                self.armed = False
                cooldown_remaining = self.cooldown
        decision = ActionDecision(
            gesture, float(confidence), source, action, executed, reason,
            self.stable_count, cooldown_remaining,
        )
        self._log(decision)
        return decision
