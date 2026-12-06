"""Booth state machine (SPEC 4.13, T-50). Pure logic, driven by frame timestamps.

    IDLE --someone in the interaction zone for idle_to_live_s--> LIVE
    LIVE --nobody for live_to_idle_s--> IDLE
    LIVE --photo gesture / key--> CONSENT --confirm--> COUNTDOWN --countdown_s--> CAPTURE
         --(one frame)--> SHARE --share_display_s--> LIVE
    CONSENT --reject, or no answer for consent_timeout_s--> LIVE
    any --generator unhealthy--> MAINTENANCE --healthy for maintenance_recover_s--> IDLE

Inputs per frame: the ``VisionResult`` (people already limited to the interaction zone,
gesture events), whether the generator is healthy, and keys pressed since the last frame.

Gesture meaning depends on the state:
- LIVE: ``TakePhoto`` -> photo; ``RaiseHand`` -> previous (left hand) / next (right hand)
  theme. The display is mirrored, so the person's left hand is on their left on screen.
- CONSENT: ``RaiseHand`` -> confirm. There is no reject gesture (an unclear gesture must
  never count as consent); rejecting is the "no" key, walking away or the timeout.

Outputs: :class:`Transition` records and :class:`Action` requests for the app (switch
theme, capture the photo, reset temporal state). Timers use the frame timestamps (video
PTS in headless runs), never the wall clock.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from avb.core.gestures import RaiseHand, TakePhoto
from avb.core.types import VisionResult


class State(str, Enum):
    IDLE = "IDLE"
    LIVE = "LIVE"
    CONSENT = "CONSENT"
    COUNTDOWN = "COUNTDOWN"
    CAPTURE = "CAPTURE"
    SHARE = "SHARE"
    MAINTENANCE = "MAINTENANCE"


class Action(str, Enum):
    NEXT_THEME = "next_theme"
    PREV_THEME = "prev_theme"
    CAPTURE_PHOTO = "capture_photo"  # grab the composed output (without UI) now
    RESET_TEMPORAL = "reset_temporal"  # new scene: forget temporal blending history
    RESTART_GENERATOR = "restart_generator"  # entering MAINTENANCE


KEYS = ("photo", "yes", "no", "next", "prev")


@dataclass(frozen=True)
class Transition:
    src: State
    dst: State
    reason: str
    timestamp_ms: int


@dataclass
class StepResult:
    state: State
    transitions: list[Transition] = field(default_factory=list)
    actions: list[Action] = field(default_factory=list)


class BoothStateMachine:
    def __init__(
        self,
        idle_to_live_s: float = 0.5,
        live_to_idle_s: float = 2.0,
        consent_timeout_s: float = 8.0,
        countdown_s: float = 3.0,
        share_display_s: float = 10.0,
        maintenance_recover_s: float = 1.0,
        auto_rotate_themes: bool = False,
    ) -> None:
        self.idle_to_live_ms = idle_to_live_s * 1000
        self.live_to_idle_ms = live_to_idle_s * 1000
        self.consent_timeout_ms = consent_timeout_s * 1000
        self.countdown_ms = countdown_s * 1000
        self.share_ms = share_display_s * 1000
        self.recover_ms = maintenance_recover_s * 1000
        self.auto_rotate_themes = auto_rotate_themes
        self.state = State.IDLE
        self.entered_ms: int | None = None  # when the current state was entered
        self._present_since: int | None = None
        self._absent_since: int | None = None
        self._healthy_since: int | None = None
        self.history: list[Transition] = []

    @classmethod
    def from_config(cls, state_cfg: Any) -> BoothStateMachine:
        return cls(
            idle_to_live_s=state_cfg.idle_to_live_s,
            live_to_idle_s=state_cfg.live_to_idle_s,
            consent_timeout_s=state_cfg.consent_timeout_s,
            countdown_s=state_cfg.countdown_s,
            share_display_s=state_cfg.share_display_s,
            maintenance_recover_s=getattr(state_cfg, "maintenance_recover_s", 1.0),
            auto_rotate_themes=state_cfg.auto_rotate_themes,
        )

    # ------------------------------------------------------------------ helpers

    def elapsed_ms(self, t_ms: int) -> int:
        return 0 if self.entered_ms is None else t_ms - self.entered_ms

    def remaining_s(self, t_ms: int) -> float:
        """Seconds left in a timed state (countdown / consent / share), else 0."""
        total = {
            State.COUNTDOWN: self.countdown_ms,
            State.CONSENT: self.consent_timeout_ms,
            State.SHARE: self.share_ms,
        }.get(self.state)
        if total is None:
            return 0.0
        return max(0.0, (total - self.elapsed_ms(t_ms)) / 1000)

    def _go(self, dst: State, reason: str, t_ms: int, out: StepResult) -> None:
        tr = Transition(self.state, dst, reason, t_ms)
        self.state, self.entered_ms = dst, t_ms
        self.history.append(tr)
        out.transitions.append(tr)
        out.state = dst

    # --------------------------------------------------------------------- step

    def update(
        self,
        vision: VisionResult,
        gen_healthy: bool = True,
        keys: tuple[str, ...] | list[str] = (),
    ) -> StepResult:
        t = vision.timestamp_ms
        if self.entered_ms is None:
            self.entered_ms = t
        unknown = set(keys) - set(KEYS)
        if unknown:
            raise ValueError(f"unknown keys {sorted(unknown)}; expected {KEYS}")
        out = StepResult(self.state)

        # presence timers (people are already limited to the interaction zone)
        present = bool(vision.persons)
        if present:
            self._absent_since = None
            self._present_since = t if self._present_since is None else self._present_since
        else:
            self._present_since = None
            self._absent_since = t if self._absent_since is None else self._absent_since

        # generator health has priority over everything
        if not gen_healthy:
            self._healthy_since = None
            if self.state is not State.MAINTENANCE:
                self._go(State.MAINTENANCE, "generator unhealthy", t, out)
                out.actions.append(Action.RESTART_GENERATOR)
            return out
        if self.state is State.MAINTENANCE:
            self._healthy_since = t if self._healthy_since is None else self._healthy_since
            if t - self._healthy_since >= self.recover_ms:
                self._go(State.IDLE, "generator recovered", t, out)
                out.actions.append(Action.RESET_TEMPORAL)
            return out

        photo = "photo" in keys or any(isinstance(g, TakePhoto) for g in vision.gestures)
        raised = [g for g in vision.gestures if isinstance(g, RaiseHand)]
        s = self.state

        if s is State.IDLE:
            if self._present_since is not None and t - self._present_since >= self.idle_to_live_ms:
                self._go(State.LIVE, "person in zone", t, out)
                out.actions.append(Action.RESET_TEMPORAL)
                if self.auto_rotate_themes:
                    out.actions.append(Action.NEXT_THEME)
        elif s is State.LIVE:
            if self._absent_since is not None and t - self._absent_since >= self.live_to_idle_ms:
                self._go(State.IDLE, "zone empty", t, out)
            elif photo:
                self._go(State.CONSENT, "photo requested", t, out)
            else:
                for g in raised:
                    out.actions.append(Action.PREV_THEME if g.side == "left" else Action.NEXT_THEME)
                if "next" in keys:
                    out.actions.append(Action.NEXT_THEME)
                if "prev" in keys:
                    out.actions.append(Action.PREV_THEME)
        elif s is State.CONSENT:
            if "no" in keys:
                self._go(State.LIVE, "consent declined", t, out)
            elif "yes" in keys or raised:
                self._go(State.COUNTDOWN, "consent given", t, out)
            elif self.elapsed_ms(t) >= self.consent_timeout_ms:
                self._go(State.LIVE, "consent timeout", t, out)
        elif s is State.COUNTDOWN:
            if self.elapsed_ms(t) >= self.countdown_ms:
                self._go(State.CAPTURE, "countdown done", t, out)
                out.actions.append(Action.CAPTURE_PHOTO)
        elif s is State.CAPTURE:
            self._go(State.SHARE, "captured", t, out)
        elif s is State.SHARE and self.elapsed_ms(t) >= self.share_ms:
            self._go(State.LIVE, "share done", t, out)
        return out
