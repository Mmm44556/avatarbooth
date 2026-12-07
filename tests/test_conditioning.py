"""T-22: conditioning (crop smoothing, OpenPose skeleton, canny in mask)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

import make_synthetic_fixtures as msf
from avb.booth.conditioning import (
    COLORS,
    LIMBS,
    Conditioner,
    CropBox,
    canny_map,
    coco18,
    draw_pose,
    fit_crop,
    target_crop,
)
from avb.core.types import Person, VisionResult


def _person(tid: int, bbox, xy=None, vis=None, missed: int = 0) -> Person:
    xy = np.zeros((33, 2), np.float32) if xy is None else xy
    vis = np.ones(33, np.float32) if vis is None else vis
    return Person(tid, tuple(int(v) for v in bbox), xy, vis, None, missed)


def _vision(fid: int, ts: int, persons: list[Person], h: int, w: int) -> VisionResult:
    return VisionResult(fid, ts, persons, np.zeros((h, w), np.float32), None, [])


# ------------------------------------------------------------------- crop jitter


def _jitter(boxes: list[CropBox]) -> float:
    arr = np.array([(b.cx, b.cy, b.w) for b in boxes])
    return float(np.linalg.norm(np.diff(arr, axis=0), axis=1).std())


def _crops(fx: msf.Fixture, noise: float, seed: int = 0, smoothed: bool = True):
    rng = np.random.default_rng(seed)
    w, h = fx.meta["width"], fx.meta["height"]
    cond = Conditioner(512, 512, controls=())
    rgb = np.zeros((h, w, 3), np.uint8)
    out = []
    for g in fx.frames:
        persons = [
            _person(p["id"] + 1, np.array(p["bbox"], float) + rng.normal(0, noise, 4))
            for p in g["persons"]
        ]
        if smoothed:
            out.append(cond(rgb, _vision(g["frame_id"], g["timestamp_ms"], persons, h, w)).crop)
        else:
            out.append(fit_crop(*target_crop(persons, w, h, 1.0, 0.15), w, h, 1.0))
    return out


@pytest.mark.parametrize("name", ["crossing", "three_people", "enter_exit"])
@pytest.mark.parametrize("seed", [0, 1])
def test_crop_jitter_reduced_70pct(synthetic_dir: Path, name: str, seed: int) -> None:
    fx = msf.load_fixture(name, synthetic_dir)
    raw = _jitter(_crops(fx, 3.0, seed, smoothed=False))
    sm = _jitter(_crops(fx, 3.0, seed, smoothed=True))
    assert 1 - sm / raw >= 0.70, (raw, sm)


def test_crop_noise_removed_while_following_real_motion(synthetic_dir: Path) -> None:
    """approach: the camera must follow a real zoom. Smoothing removes the noise (result is
    as steady as smoothing the noise-free path) but keeps the motion, so the ratio there
    depends on the noise level; >= 70% from 5 px of detection noise."""
    fx = msf.load_fixture("approach", synthetic_dir)
    floor = _jitter(_crops(fx, 0.0))
    assert _jitter(_crops(fx, 3.0)) <= floor * 1.1
    raw5, sm5 = _jitter(_crops(fx, 5.0, smoothed=False)), _jitter(_crops(fx, 5.0))
    assert 1 - sm5 / raw5 >= 0.70


def test_crop_standing_still_noise() -> None:
    rng = np.random.default_rng(0)
    cond = Conditioner(512, 512, controls=())
    rgb = np.zeros((360, 640, 3), np.uint8)
    raw, sm = [], []
    for i in range(120):
        box = np.array([250, 80, 350, 330.0]) + rng.normal(0, 3, 4)
        p = [_person(1, box)]
        raw.append(fit_crop(*target_crop(p, 640, 360, 1.0), 640, 360, 1.0))
        sm.append(cond(rgb, _vision(i, round(i * 1000 / 30), p, 360, 640)).crop)
    assert 1 - _jitter(sm[30:]) / _jitter(raw[30:]) >= 0.9


def test_crop_inside_frame_and_aspect(synthetic_dir: Path) -> None:
    fx = msf.load_fixture("approach", synthetic_dir)
    cond = Conditioner(512, 896, controls=())  # portrait generation
    rgb = np.zeros((360, 640, 3), np.uint8)
    for g in fx.frames:
        persons = [_person(1, p["bbox"]) for p in g["persons"]]
        c = cond(rgb, _vision(g["frame_id"], g["timestamp_ms"], persons, 360, 640))
        assert c.crop.w / c.crop.h == pytest.approx(512 / 896)
        assert c.crop.x0 >= -1e-6 and c.crop.y0 >= -1e-6
        assert c.crop.x0 + c.crop.w <= 640 + 1e-6 and c.crop.y0 + c.crop.h <= 360 + 1e-6
        assert c.image.shape == (896, 512, 3) and c.mask.shape == (896, 512)


def test_no_people_uses_whole_frame() -> None:
    c = Conditioner(512, 512, controls=())(
        np.zeros((360, 640, 3), np.uint8), _vision(0, 0, [], 360, 640)
    )
    assert (c.crop.cx, c.crop.cy, c.crop.w, c.crop.h) == (320, 180, 360, 360)


def test_follow_people_off_keeps_the_whole_frame() -> None:
    """V2 restyle: a close person must not zoom the view (fixed camera, no pan/zoom)."""
    rgb = np.zeros((360, 640, 3), np.uint8)
    near = [_person(1, (280, 60, 360, 160))]  # head and shoulders close to the camera
    zoom = Conditioner(672, 384, controls=())(rgb, _vision(0, 0, near, 360, 640))
    fixed = Conditioner(672, 384, controls=(), follow_people=False)(
        rgb, _vision(0, 0, near, 360, 640)
    )
    assert zoom.crop.w < 300
    assert (fixed.crop.cx, fixed.crop.cy) == (320, 180) and fixed.crop.w == pytest.approx(630)


# ---------------------------------------------------------------------- skeleton


def _standing_landmarks() -> np.ndarray:
    xy = np.zeros((33, 2), np.float32)
    pts = {
        0: (100, 40), 2: (95, 35), 5: (105, 35), 7: (90, 38), 8: (110, 38),
        11: (80, 70), 12: (120, 70), 13: (70, 110), 14: (130, 110), 15: (65, 150),
        16: (135, 150), 23: (88, 150), 24: (112, 150), 25: (86, 200), 26: (114, 200),
        27: (85, 245), 28: (115, 245),
    }  # fmt: skip
    for i, p in pts.items():
        xy[i] = p
    return xy


def test_skeleton_pixels_at_known_landmarks() -> None:
    xy = _standing_landmarks()
    kp = coco18(xy, np.ones(33))
    assert np.allclose(kp[1], (100, 70))  # neck = shoulder midpoint
    assert np.allclose(kp[2], xy[12]) and np.allclose(kp[5], xy[11])  # R = person's right
    img = draw_pose([kp], 200, 260)
    for j in range(18):
        x, y = np.round(kp[j]).astype(int)
        assert tuple(img[y, x]) == COLORS[j], j  # joint center has its OpenPose color
    # limb midpoint (not covered by a joint) has the limb color at 60% brightness
    a, b = LIMBS[7]  # R hip -> R knee
    mx, my = np.round((kp[a] + kp[b]) / 2).astype(int)
    assert tuple(img[my, mx]) == tuple(int(c * 0.6) for c in COLORS[7])
    assert img[5, 5].tolist() == [0, 0, 0] and img[255, 195].tolist() == [0, 0, 0]


def test_invisible_joints_not_drawn() -> None:
    xy = _standing_landmarks()
    vis = np.ones(33, np.float32)
    vis[16] = 0.1  # right wrist hidden
    kp = coco18(xy, vis)
    assert np.isnan(kp[4]).all()
    img = draw_pose([kp], 200, 260)
    x, y = xy[16].astype(int)
    assert img[y, x].tolist() == [0, 0, 0]
    mx, my = ((xy[14] + xy[16]) / 2).astype(int)  # elbow->wrist limb absent
    assert img[my + 8, mx].tolist() == [0, 0, 0]


def test_pose_map_follows_crop_transform() -> None:
    xy = _standing_landmarks() + (300, 60)  # in camera coordinates
    person = _person(1, (360, 80, 440, 320), xy)
    cond = Conditioner(256, 256, controls=("pose",))
    c = cond(np.zeros((360, 640, 3), np.uint8), _vision(0, 0, [person], 360, 640))
    expect = c.crop.to_gen(xy[0], 256)  # nose
    x, y = np.round(expect).astype(int)
    assert tuple(c.control["pose"][y, x]) == COLORS[0]


def test_coasting_people_excluded_from_pose_map() -> None:
    person = _person(1, (360, 80, 440, 320), _standing_landmarks() + (300, 60), missed=3)
    c = Conditioner(256, 256)(np.zeros((360, 640, 3), np.uint8), _vision(0, 0, [person], 360, 640))
    assert c.control["pose"].max() == 0


def test_landmark_smoothing_reduces_pose_jitter() -> None:
    rng = np.random.default_rng(0)
    base = _standing_landmarks() + (300, 60)
    cond = Conditioner(256, 256)
    noses_raw, noses_sm = [], []
    for i in range(60):
        xy = base + rng.normal(0, 2.0, base.shape).astype(np.float32)
        p = _person(1, (360, 80, 440, 320), xy)
        c = cond(np.zeros((360, 640, 3), np.uint8), _vision(i, i * 33, [p], 360, 640))
        noses_raw.append(c.crop.to_gen(xy[0], 256))
        noses_sm.append(c.crop.to_gen(cond.landmarks._state[1][0], 256))
    d = lambda a: np.linalg.norm(np.diff(np.array(a[10:]), axis=0), axis=1).mean()  # noqa: E731
    assert d(noses_sm) < 0.7 * d(noses_raw)


# ------------------------------------------------------------------------- canny


def test_canny_only_inside_mask() -> None:
    yy, xx = np.mgrid[0:200, 0:200]
    checker = (((xx // 10) + (yy // 10)) % 2 * 255).astype(np.uint8)
    rgb = np.stack([checker] * 3, -1)
    mask = np.zeros((200, 200), np.float32)
    mask[50:150, 60:140] = 1.0
    edges = canny_map(rgb, mask)
    assert edges.shape == (200, 200, 3)
    on = edges[..., 0] > 0
    assert on[mask >= 0.5].sum() > 100  # edges exist inside
    assert not on[mask < 0.5].any()  # and nowhere else


def test_conditioner_canny_uses_person_mask() -> None:
    rgb = np.random.default_rng(0).integers(0, 255, (360, 640, 3), np.uint8)
    vision = _vision(0, 0, [], 360, 640)
    vision.person_mask[100:250, 250:400] = 1.0
    c = Conditioner(256, 256, controls=("canny",))(rgb, vision)
    on = c.control["canny"][..., 0] > 0
    assert on.any() and not on[c.mask < 0.5].any()


# ------------------------------------------------------------------------- depth


def test_depth_interface() -> None:
    with pytest.raises(ValueError, match="DepthEstimator"):
        Conditioner(controls=("depth",))
    with pytest.raises(ValueError, match="unknown"):
        Conditioner(controls=("normal",))

    class FakeDepth:
        def estimate(self, rgb: np.ndarray) -> np.ndarray:
            return np.full(rgb.shape[:2], 128, np.uint8)

    c = Conditioner(64, 64, controls=("depth",), depth=FakeDepth())(
        np.zeros((120, 160, 3), np.uint8), _vision(0, 0, [], 120, 160)
    )
    assert c.control["depth"].shape == (64, 64, 3) and c.control["depth"].max() == 128
