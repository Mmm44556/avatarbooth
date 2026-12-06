"""Gesture detection from tracked pose landmarks (SPEC 4.3).

- Raise hand: a wrist (landmark 15 = person's left, 16 = right) above the nose
  (landmark 0) continuously for ``raise_hand_s`` -> :class:`RaiseHand`.
- Frame (optional): both wrists at head height, one on each side of the head,
  continuously for ``frame_hands_s`` -> :class:`TakePhoto`. While this pose holds it takes
  precedence over raise-hand (the poses can overlap when wrists are near nose height).

Each gesture fires once per hold (the pose must be released before it can fire again),
and after firing that gesture family is on cooldown for ``cooldown_s`` for that person.
Left and right raise-hand share one cooldown. A hold that completes during cooldown is
consumed without firing (lower the hand and raise it again), so keeping a hand up never
fires a delayed second event. Timing uses frame timestamps, not counts.
People the tracker is coasting (``missed_frames > 0``, stale landmarks) or with
low-visibility key points are treated as not posing, which interrupts their holds.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from avb.core.types import GestureEvent, Person

NOSE, L_SHOULDER, R_SHOULDER, L_WRIST, R_WRIST = 0, 11, 12, 15, 16


@dataclass
class RaiseHand(GestureEvent):
    side: str = "left"  # person's anatomical side ("left" = landmark 15)


@dataclass
class TakePhoto(GestureEvent):
    pass


@dataclass
class _PersonState:
    hold_start: dict[str, int] = field(default_factory=dict)  # pose key -> start ts
    fired: set[str] = field(default_factory=set)  # pose keys fired during current hold
    cooldown_until: dict[str, int] = field(default_factory=dict)  # family -> ts


class GestureDetector:
    def __init__(
        self,
        raise_hand_s: float = 0.8,
        frame_hands_s: float = 1.0,
        cooldown_s: float = 2.0,
        min_visibility: float = 0.5,
        enable_frame: bool = True,
    ) -> None:
        self.raise_ms = int(round(raise_hand_s * 1000))
        self.frame_ms = int(round(frame_hands_s * 1000))
        self.cooldown_ms = int(round(cooldown_s * 1000))
        self.min_vis = min_visibility
        self.enable_frame = enable_frame
        self._state: dict[int, _PersonState] = {}

    @classmethod
    def from_config(cls, cfg: object) -> GestureDetector:
        return cls(cfg.raise_hand_s, cfg.frame_hands_s, cfg.cooldown_s)  # type: ignore[attr-defined]

    def reset(self) -> None:
        self._state.clear()

    def _poses(self, p: Person) -> set[str]:
        """Pose keys currently held by ``p``: 'raise_left', 'raise_right', 'frame'."""
        if p.missed_frames:
            return set()
        xy, vis = p.landmarks_xy, p.visibility
        if vis[NOSE] < self.min_vis:
            return set()
        nose = xy[NOSE]
        held = set()
        lw_ok, rw_ok = vis[L_WRIST] >= self.min_vis, vis[R_WRIST] >= self.min_vis
        if (
            self.enable_frame
            and lw_ok
            and rw_ok
            and min(vis[L_SHOULDER], vis[R_SHOULDER]) >= self.min_vis
        ):
            sw = float(np.hypot(*(xy[L_SHOULDER] - xy[R_SHOULDER]))) or 1.0
            lw, rw = xy[L_WRIST], xy[R_WRIST]
            at_head = abs(lw[1] - nose[1]) <= 0.5 * sw and abs(rw[1] - nose[1]) <= 0.5 * sw
            opposite = (lw[0] - nose[0]) * (rw[0] - nose[0]) < 0
            near = all(0.2 * sw <= abs(w[0] - nose[0]) <= 1.5 * sw for w in (lw, rw))
            if at_head and opposite and near:
                return {"frame"}
        if lw_ok and xy[L_WRIST][1] < nose[1]:
            held.add("raise_left")
        if rw_ok and xy[R_WRIST][1] < nose[1]:
            held.add("raise_right")
        return held

    def update(self, persons: list[Person], timestamp_ms: int) -> list[GestureEvent]:
        events: list[GestureEvent] = []
        present = {p.track_id for p in persons}
        for tid in list(self._state):
            if tid not in present:
                del self._state[tid]
        for p in persons:
            st = self._state.setdefault(p.track_id, _PersonState())
            held = self._poses(p)
            for key in list(st.hold_start):
                if key not in held:  # released: hold ends, may fire again next time
                    del st.hold_start[key]
                    st.fired.discard(key)
            for key in sorted(held, key=lambda k: st.hold_start.get(k, timestamp_ms)):
                start = st.hold_start.setdefault(key, timestamp_ms)
                family = "photo" if key == "frame" else "raise"
                need = self.frame_ms if key == "frame" else self.raise_ms
                if key in st.fired or timestamp_ms - start < need:
                    continue
                st.fired.add(key)  # a completed hold is consumed even during cooldown
                if timestamp_ms < st.cooldown_until.get(family, -1):
                    continue
                st.cooldown_until[family] = timestamp_ms + self.cooldown_ms
                if key == "frame":
                    events.append(TakePhoto(p.track_id, timestamp_ms))
                else:
                    events.append(RaiseHand(p.track_id, timestamp_ms, side=key.split("_")[1]))
        return events
