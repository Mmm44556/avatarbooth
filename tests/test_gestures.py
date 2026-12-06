"""T-13: gestures from synthetic landmark sequences."""

from __future__ import annotations

import numpy as np
import pytest

from avb.core.gestures import GestureDetector, RaiseHand, TakePhoto
from avb.core.types import Person

FPS = 30


def _person(
    tid: int,
    cx: float = 300,
    left: str = "down",
    right: str = "down",
    missed: int = 0,
    vis: float = 1.0,
) -> Person:
    """Standing pose; each wrist is 'down' (hip), 'up' (above head) or 'head' (beside face)."""
    xy = np.zeros((33, 2), np.float32)
    nose = np.array([cx, 100.0])
    xy[:] = nose + (0, 150)  # everything else at the hips
    xy[0] = nose
    xy[11], xy[12] = nose + (40, 50), nose + (-40, 50)  # person's left is image-right
    pos = {"down": (0, 170), "up": (0, -60), "head": (55, 0)}
    for idx, state, sign in ((15, left, 1), (16, right, -1)):
        dx, dy = pos[state]
        xy[idx] = nose + (sign * (dx or 45), dy)
    v = np.full(33, vis, np.float32)
    return Person(tid, (int(cx - 80), 50, int(cx + 80), 400), xy, v, None, missed)


def _run(det: GestureDetector, frames: list[list[Person]], t0: int = 0):
    """Feed frames at 30 fps; return [(frame index, event)]."""
    out = []
    for i, persons in enumerate(frames):
        for e in det.update(persons, t0 + round(i * 1000 / FPS)):
            out.append((i, e))
    return out


def _hold(seconds: float, **kw) -> list[list[Person]]:
    return [[_person(1, **kw)] for _ in range(round(seconds * FPS) + 1)]


def _rest(seconds: float) -> list[list[Person]]:
    return [[_person(1)] for _ in range(round(seconds * FPS))]


def test_raise_0_8s_triggers_once() -> None:
    ev = _run(GestureDetector(), _rest(0.3) + _hold(2.0, right="up") + _rest(0.5))
    assert len(ev) == 1
    i, e = ev[0]
    assert isinstance(e, RaiseHand) and e.side == "right" and e.track_id == 1
    assert i == 9 + 24  # first frame where held >= 800 ms (24 frames after the start)
    assert e.timestamp_ms == round(33 * 1000 / FPS)


def test_raise_0_5s_does_not_trigger() -> None:
    ev = _run(GestureDetector(), _rest(0.3) + _hold(0.5, left="up") + _rest(1.0))
    assert ev == []


def test_hold_just_under_threshold_does_not_trigger() -> None:
    frames = _rest(0.2) + [[_person(1, left="up")] for _ in range(24)] + _rest(0.5)  # 767 ms
    assert _run(GestureDetector(), frames) == []


def test_no_repeat_within_cooldown_then_fires_after() -> None:
    frames = (
        _hold(0.9, left="up")  # fires at 0.8 s
        + _rest(0.2)
        + _hold(0.9, left="up")  # completes ~1.9 s after the first event: inside cooldown
        + _rest(0.5)
        + _hold(0.9, left="up")  # well after cooldown: fires
    )
    ev = _run(GestureDetector(cooldown_s=2.0), frames)
    assert len(ev) == 2
    assert ev[1][1].timestamp_ms - ev[0][1].timestamp_ms >= 2000


def test_keeping_hand_up_never_fires_again() -> None:
    ev = _run(GestureDetector(cooldown_s=2.0), _hold(6.0, right="up"))
    assert len(ev) == 1


def test_both_hands_up_fire_one_event() -> None:
    ev = _run(GestureDetector(), _hold(3.0, left="up", right="up"))
    assert len(ev) == 1


def test_two_people_trigger_independently() -> None:
    frames = [
        [_person(1, cx=150, right="up"), _person(2, cx=450, left="up")]
        for _ in range(round(1.0 * FPS))
    ]
    ev = _run(GestureDetector(), frames)
    assert sorted((e.track_id, e.side) for _, e in ev) == [(1, "right"), (2, "left")]
    assert ev[0][0] == ev[1][0]  # same frame


def test_cooldown_is_per_person() -> None:
    a = [[_person(1, cx=150, right="up"), _person(2, cx=450)] for _ in range(30)]
    b = [[_person(1, cx=150), _person(2, cx=450, right="up")] for _ in range(30)]
    ev = _run(GestureDetector(cooldown_s=2.0), a + b)
    assert [e.track_id for _, e in ev] == [1, 2]


def test_frame_gesture_takes_photo_not_raise() -> None:
    ev = _run(GestureDetector(), _hold(1.2, left="head", right="head"))
    assert len(ev) == 1 and isinstance(ev[0][1], TakePhoto)
    assert ev[0][0] == 30  # 1.0 s


def test_coasting_or_invisible_people_interrupt_hold() -> None:
    frames = (
        [[_person(1, right="up")] for _ in range(15)]
        + [[_person(1, right="up", missed=1)]]
        + [[_person(1, right="up")] for _ in range(15)]
    )
    assert _run(GestureDetector(), frames) == []  # never 0.8 s uninterrupted
    assert _run(GestureDetector(), _hold(1.0, right="up", vis=0.2)) == []


def test_state_dropped_when_person_leaves() -> None:
    det = GestureDetector()
    _run(det, _hold(0.5, right="up"))
    det.update([], 600)
    assert det._state == {}


@pytest.mark.parametrize("fps", [15, 60])
def test_timing_uses_timestamps_not_frame_counts(fps: int) -> None:
    det = GestureDetector()
    times = [round(i * 1000 / fps) for i in range(fps * 2)]
    fired = [t for t in times for _ in det.update([_person(1, left="up")], t)]
    assert len(fired) == 1 and 800 <= fired[0] < 800 + 1000 / fps + 1
