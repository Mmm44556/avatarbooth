"""T-50: booth state machine; every transition driven by synthetic VisionResult sequences."""

from __future__ import annotations

import numpy as np
import pytest

from avb.booth.state import Action, BoothStateMachine, State, Transition
from avb.config import AppConfig
from avb.core.gestures import RaiseHand, TakePhoto
from avb.core.types import Person, VisionResult

FPS_MS = 33


def _person(tid: int = 1) -> Person:
    return Person(tid, np.array([100, 50, 200, 350.0]), np.zeros((33, 2)), np.ones(33))


def _vr(t: int, n: int = 1, gestures=()) -> VisionResult:
    return VisionResult(
        t // FPS_MS,
        t,
        [_person(i + 1) for i in range(n)],
        np.zeros((4, 4), np.float32),
        gestures=list(gestures),
    )


class Driver:
    """Feeds frames at 30 fps and records transitions / actions."""

    def __init__(self, **kw) -> None:
        self.sm = BoothStateMachine(**kw)
        self.t = 0
        self.transitions: list[Transition] = []
        self.actions: list[tuple[int, Action]] = []

    def step(self, n: int = 1, gestures=(), healthy: bool = True, keys=()) -> State:
        r = self.sm.update(_vr(self.t, n, gestures), healthy, keys)
        self.transitions += r.transitions
        self.actions += [(self.t, a) for a in r.actions]
        self.t += FPS_MS
        return r.state

    def run(self, seconds: float, n: int = 1, healthy: bool = True) -> State:
        state = self.sm.state
        for _ in range(int(round(seconds * 1000 / FPS_MS))):
            state = self.step(n, healthy=healthy)
        return state

    def until(self, state: State, max_s: float = 20.0, **kw) -> None:
        for _ in range(int(max_s * 1000 / FPS_MS)):
            if self.sm.state is state:
                return
            self.step(**kw)
        raise AssertionError(f"never reached {state}, stuck in {self.sm.state}")

    def live(self) -> Driver:
        self.run(0.6)
        assert self.sm.state is State.LIVE
        return self


def test_idle_to_live_needs_half_a_second() -> None:
    d = Driver()
    d.run(0.4)
    assert d.sm.state is State.IDLE
    d.run(0.2, n=0)  # gap resets the presence timer
    d.run(0.4)
    assert d.sm.state is State.IDLE
    d.run(0.15)
    assert d.sm.state is State.LIVE
    tr = d.transitions[-1]
    assert (tr.src, tr.dst, tr.reason) == (State.IDLE, State.LIVE, "person in zone")
    assert d.actions[-1][1] is Action.RESET_TEMPORAL


def test_live_to_idle_after_two_seconds_empty() -> None:
    d = Driver().live()
    d.run(1.8, n=0)
    d.run(0.2)  # someone came back: the absence timer restarts
    d.run(1.9, n=0)
    assert d.sm.state is State.LIVE
    d.run(0.2, n=0)
    assert d.sm.state is State.IDLE and d.transitions[-1].reason == "zone empty"


@pytest.mark.parametrize("how", ["gesture", "key"])
def test_live_to_consent(how: str) -> None:
    d = Driver().live()
    if how == "gesture":
        d.step(gestures=[TakePhoto(1, d.t)])
    else:
        d.step(keys=["photo"])
    assert d.sm.state is State.CONSENT


@pytest.mark.parametrize("how", ["gesture", "key"])
def test_consent_confirmed(how: str) -> None:
    d = Driver().live()
    d.step(keys=["photo"])
    d.run(1.0)
    if how == "gesture":
        d.step(gestures=[RaiseHand(1, d.t, "right")])
    else:
        d.step(keys=["yes"])
    assert d.sm.state is State.COUNTDOWN and d.transitions[-1].reason == "consent given"


def test_consent_declined_by_key() -> None:
    d = Driver().live()
    d.step(keys=["photo"])
    d.step(keys=["no"])
    assert d.sm.state is State.LIVE and d.transitions[-1].reason == "consent declined"


def test_consent_times_out_after_8s_and_no_gesture_means_no() -> None:
    d = Driver().live()
    d.step(keys=["photo"])
    d.step(gestures=[TakePhoto(1, d.t)])  # not a confirmation
    d.run(7.8)
    assert d.sm.state is State.CONSENT
    assert d.sm.remaining_s(d.t) == pytest.approx(0.13, abs=0.05)
    d.run(0.2)
    assert d.sm.state is State.LIVE and d.transitions[-1].reason == "consent timeout"
    assert not any(a is Action.CAPTURE_PHOTO for _, a in d.actions)


def test_countdown_capture_share_live() -> None:
    d = Driver().live()
    d.step(keys=["photo"])
    d.step(keys=["yes"])
    t_count = d.sm.entered_ms
    d.run(2.9)
    assert d.sm.state is State.COUNTDOWN and 0 < d.sm.remaining_s(d.t) < 0.2
    d.until(State.CAPTURE, max_s=0.2)
    captures = [t for t, a in d.actions if a is Action.CAPTURE_PHOTO]
    assert len(captures) == 1 and captures[0] - t_count >= 3000
    d.step()
    assert d.sm.state is State.SHARE  # capture lasts exactly one frame
    d.run(9.9)
    assert d.sm.state is State.SHARE
    d.run(0.15)
    assert d.sm.state is State.LIVE and d.transitions[-1].reason == "share done"
    assert len([a for _, a in d.actions if a is Action.CAPTURE_PHOTO]) == 1


def _drive_to(state: State) -> Driver:
    d = Driver()
    if state is State.IDLE:
        return d
    d.live()
    path = {
        State.LIVE: [],
        State.CONSENT: [{"keys": ["photo"]}],
        State.COUNTDOWN: [{"keys": ["photo"]}, {"keys": ["yes"]}],
    }
    if state in path:
        for kw in path[state]:
            d.step(**kw)
    elif state in (State.CAPTURE, State.SHARE):
        d.step(keys=["photo"])
        d.step(keys=["yes"])
        d.until(State.CAPTURE)
        if state is State.SHARE:
            d.step()
    assert d.sm.state is state
    return d


@pytest.mark.parametrize(
    "state", [State.IDLE, State.LIVE, State.CONSENT, State.COUNTDOWN, State.CAPTURE, State.SHARE]
)
def test_generator_failure_from_any_state_then_recovery(state: State) -> None:
    d = _drive_to(state)
    d.step(healthy=False)
    assert d.sm.state is State.MAINTENANCE
    assert d.transitions[-1].src is state and d.actions[-1][1] is Action.RESTART_GENERATOR
    d.run(5.0, healthy=False)  # stays; restart requested only once
    assert [a for _, a in d.actions].count(Action.RESTART_GENERATOR) == 1
    d.run(0.5)
    d.step(healthy=False)  # flapping: recovery timer restarts
    d.run(0.9)
    assert d.sm.state is State.MAINTENANCE
    d.run(0.2)
    rec = [tr for tr in d.transitions if tr.src is State.MAINTENANCE]
    assert len(rec) == 1 and rec[0].dst is State.IDLE and rec[0].reason == "generator recovered"
    assert d.sm.state is not State.MAINTENANCE


def test_live_gestures_and_keys_switch_themes() -> None:
    d = Driver().live()
    n0 = len(d.actions)
    d.step(gestures=[RaiseHand(1, d.t, "left")])
    d.step(gestures=[RaiseHand(1, d.t, "right")])
    d.step(keys=["next"])
    d.step(keys=["prev"])
    assert [a for _, a in d.actions[n0:]] == [
        Action.PREV_THEME,
        Action.NEXT_THEME,
        Action.NEXT_THEME,
        Action.PREV_THEME,
    ]
    d2 = Driver()
    d2.step(gestures=[RaiseHand(1, 0, "right")])  # ignored while IDLE
    assert not any(a in (Action.NEXT_THEME, Action.PREV_THEME) for _, a in d2.actions)


def test_auto_rotate_theme_on_new_visitor() -> None:
    d = Driver(auto_rotate_themes=True).live()
    assert Action.NEXT_THEME in [a for _, a in d.actions]


def test_misc() -> None:
    sm = BoothStateMachine.from_config(AppConfig().state)
    assert sm.consent_timeout_ms == 8000 and sm.recover_ms == 1000
    with pytest.raises(ValueError, match="unknown keys"):
        sm.update(_vr(0), keys=["launch"])
    assert sm.remaining_s(0) == 0.0


def test_every_spec_transition_is_covered() -> None:
    """Run all scenarios above once more and check the union covers SPEC 4.13."""
    seen: set[tuple[State, State]] = set()
    drivers = []
    for st in [State.IDLE, State.LIVE, State.CONSENT, State.COUNTDOWN, State.CAPTURE, State.SHARE]:
        d = _drive_to(st)
        d.step(healthy=False)
        d.run(1.1)
        drivers.append(d)
    d = Driver().live()
    d.step(keys=["photo"])
    d.step(keys=["no"])
    d.step(keys=["photo"])
    d.run(8.1)
    d.step(keys=["photo"])
    d.step(keys=["yes"])
    d.run(13.2)
    d.run(2.1, n=0)
    drivers.append(d)
    for dr in drivers:
        seen |= {(tr.src, tr.dst) for tr in dr.transitions}
    expected = {
        (State.IDLE, State.LIVE),
        (State.LIVE, State.IDLE),
        (State.LIVE, State.CONSENT),
        (State.CONSENT, State.COUNTDOWN),
        (State.CONSENT, State.LIVE),
        (State.COUNTDOWN, State.CAPTURE),
        (State.CAPTURE, State.SHARE),
        (State.SHARE, State.LIVE),
        (State.MAINTENANCE, State.IDLE),
    } | {(s, State.MAINTENANCE) for s in State if s is not State.MAINTENANCE}
    assert expected <= seen, expected - seen
