"""Motion noise, exposure hold, and the overflow bridge (no GPU)."""

import numpy as np

from avb.gen.v2_schedule import adaptive_noise, bridge_overflow, frame_motion, level_exposure


def test_still_frame_has_no_motion_and_keeps_the_theme_noise() -> None:
    still = np.full((4, 8, 8, 3), 40, np.uint8)
    assert frame_motion(still) == 0.0
    assert adaptive_noise(0.0, 0.7, 0.7) == 0.7


def test_motion_lowers_the_noise_scale() -> None:
    frames = np.zeros((2, 8, 8, 3), np.uint8)
    frames[1] = 255
    assert frame_motion(frames) == 1.0
    assert adaptive_noise(1.0, 0.7, 0.7) < 0.7


def test_exposure_shift_is_pulled_back_and_capped() -> None:
    frames = np.full((2, 4, 4, 3), 100, np.uint8)
    frames[1] = 140
    out, _ref = level_exposure(frames, 100.0, limit=24.0)
    assert out[0].mean() == 100
    assert abs(out[1].mean() - 116) < 2  # 140 pulled toward 100, but only by 24


def test_overflow_repeats_the_boundary_frame() -> None:
    frames = [np.full((2, 2, 3), i, np.uint8) for i in range(6)]
    ids = list(range(6))
    keeps = [None] * 6
    frames, ids, keeps, extra = bridge_overflow(frames, ids, keeps, cap=3)
    assert extra == 3 and ids == [3, 4, 5]
    assert frames[0].flat[0] == 2  # last dropped frame, held across the cut
    assert frames[1].flat[0] == 4
