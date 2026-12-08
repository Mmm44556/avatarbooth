"""T-41: compositor (person_on_plate / full_frame, feather, tint, overlay, mirror once)."""

from __future__ import annotations

import time
from pathlib import Path

import cv2
import numpy as np
import pytest

import make_synthetic_fixtures as msf
from avb.booth.compositor import Compositor, blend_over, cover_resize, feather_alpha
from avb.booth.conditioning import crop_resize, fit_crop
from avb.booth.theme import Look, Theme, ThemeLibrary
from avb.gen.base import ThemeParams

ROOT = Path(__file__).resolve().parents[1]
GW, GH, OW, OH = 256, 448, 512, 896  # generation 9:16 -> output 2x


def _plate(w: int = OW, h: int = OH) -> np.ndarray:
    y, x = np.mgrid[0:h, 0:w]
    return np.stack([x * 255 // w, y * 255 // h, (x + y) % 256], -1).astype(np.uint8)


def _theme(
    mode: str = "person_on_plate",
    feather: int = 8,
    overlay=None,
    bg=None,
    tint=None,
    tint_strength=0.0,
    rim: float = 0.0,
) -> Theme:
    return Theme(
        id="t",
        name="T",
        path=Path("."),
        mode=mode,
        params=ThemeParams(),
        controls=("pose",),
        look=Look(tint=tint, tint_strength=tint_strength, feather_px=feather, rim_light=rim),
        background=_plate() if bg is None else bg,
        overlay=overlay,
        preview=None,
    )


def _comp(theme: Theme, mirror: bool = False) -> Compositor:
    c = Compositor(OW, OH, mirror=mirror)
    c.set_theme(theme)
    return c


def test_background_region_equals_plate_on_synthetic_fixture(synthetic_dir: Path) -> None:
    fx = msf.load_fixture("crossing", synthetic_dir)
    fw, fh = fx.meta["width"], fx.meta["height"]
    box = fit_crop(fw / 2, fh / 2, fh * GW / GH, fw, fh, GW / GH)
    frame_mask = fx.person_mask(60).astype(np.float32)
    mask = crop_resize(frame_mask, box, GW, GH)
    gen = np.full((GH, GW, 3), (250, 20, 20), np.uint8)  # "generated" person color
    feather = 8
    out = _comp(_theme(feather=feather)).compose(gen, mask)
    assert out.shape == (OH, OW, 3)
    # pixels farther than the feather band (plus interpolation) from any person pixel
    big = cv2.resize(mask, (OW, OH), interpolation=cv2.INTER_LINEAR) >= 0.5
    dist = cv2.distanceTransform((~big).astype(np.uint8), cv2.DIST_L2, 5)
    bg = dist > feather / 2 + 3
    assert bg.mean() > 0.5
    err = np.abs(out[bg].astype(int) - _plate()[bg]).max()
    assert err < 2, err  # background region == background image (< 2/255)
    inner = cv2.distanceTransform(big.astype(np.uint8), cv2.DIST_L2, 5) > feather / 2 + 3
    assert inner.sum() > 100
    assert np.abs(out[inner].astype(int) - (250, 20, 20)).max() <= 2  # person = generation


@pytest.mark.parametrize("feather", [0, 6, 12, 24])
def test_feather_width_matches_setting(feather: int) -> None:
    mask = np.zeros((GH, GW), np.float32)
    mask[:, : GW // 2] = 1.0  # vertical edge
    white = np.full((OH, OW, 3), 255, np.uint8)
    out = _comp(_theme(feather=feather, bg=white)).compose(np.zeros((GH, GW, 3), np.uint8), mask)
    alpha = 1.0 - out[OH // 2, :, 0].astype(np.float32) / 255.0  # black person over white
    ramp = int(((alpha > 0.02) & (alpha < 0.98)).sum())
    if feather == 0:
        assert ramp <= 2  # hard edge (only interpolation)
    else:
        assert abs(ramp - feather) <= 2, (ramp, feather)
    # the ramp is centered on the mask edge (output x = OW/2)
    edge = int(np.argmin(np.abs(alpha - 0.5)))
    assert abs(edge - OW // 2) <= 1


def test_feather_alpha_edge_cases() -> None:
    assert feather_alpha(np.zeros((8, 8), np.float32), 4).max() == 0
    assert feather_alpha(np.ones((8, 8), np.float32), 4).min() == 1


def test_mirror_happens_exactly_once() -> None:
    mask = np.zeros((GH, GW), np.float32)
    mask[100:300, 20:90] = 1.0  # person on the left of the camera image
    gen = np.zeros((GH, GW, 3), np.uint8)
    gen[..., 0] = np.arange(GW, dtype=np.uint8)[None, :]  # asymmetric content
    flat = np.full((OH, OW, 3), 128, np.uint8)  # symmetric theme
    for mode in ("person_on_plate", "full_frame"):
        th = _theme(mode=mode, bg=flat)
        plain = _comp(th, mirror=False).compose(gen, mask)
        mirrored = _comp(th, mirror=True).compose(gen, mask)
        assert np.array_equal(mirrored, cv2.flip(plain, 1)), mode
        assert not np.array_equal(mirrored, plain)
    # person ends up on the right (once), not back on the left (twice)
    out = _comp(_theme(bg=flat), mirror=True).compose(np.zeros_like(gen), mask)
    assert out[400, OW - 110, 0] == 0 and out[400, 110, 0] == 128


def test_overlay_and_assets_are_never_mirrored() -> None:
    ov = np.zeros((OH, OW, 4), np.uint8)
    ov[20:60, 20:200] = (255, 255, 0, 255)  # "text" in the top-left
    plate = _plate()
    th = _theme(overlay=ov, bg=plate)
    mask = np.zeros((GH, GW), np.float32)
    for mirror in (False, True):
        out = _comp(th, mirror=mirror).compose(np.zeros((GH, GW, 3), np.uint8), mask)
        assert (out[30, 30] == (255, 255, 0)).all()  # overlay stays top-left
        assert np.array_equal(out[300:, :], plate[300:, :])  # plate not flipped


def test_overlay_transparent_area_does_not_touch_base() -> None:
    rng = np.random.default_rng(0)
    base = rng.integers(0, 256, (OH, OW, 3), np.uint8)
    ov = np.zeros((OH, OW, 4), np.uint8)
    ov[:100] = (10, 200, 30, 255)
    ov[100:200] = (10, 200, 30, 128)
    out = blend_over(base, np.ascontiguousarray(ov[..., :3]), ov[..., 3] / 255.0)
    assert np.array_equal(out[200:], base[200:])  # alpha 0: untouched, bit-exact
    assert (out[:100] == (10, 200, 30)).all()
    half = (base[100:200].astype(int) * 127 + np.array([10, 200, 30]) * 128) / 255
    assert np.abs(out[100:200] - half).max() <= 1


def test_tint_and_rim_only_touch_the_person() -> None:
    mask = np.zeros((GH, GW), np.float32)
    mask[100:350, 80:180] = 1.0
    gen = np.full((GH, GW, 3), 120, np.uint8)
    plain = _comp(_theme()).compose(gen, mask)
    toned = _comp(_theme(tint=(255, 0, 0), tint_strength=0.5, rim=0.8)).compose(gen, mask)
    far = np.zeros((OH, OW), bool)
    far[:150] = True
    assert np.array_equal(plain[far], toned[far])  # background untouched
    # grade toward red at constant luminance: R kept, G/B pulled down
    assert toned[450, 260, 0] >= plain[450, 260, 0] and toned[450, 260, 2] < plain[450, 260, 2]
    no_rim = _comp(_theme(tint=(255, 0, 0), tint_strength=0.5)).compose(gen, mask)
    edge = toned[450, 158:168].astype(int).sum() - no_rim[450, 158:168].astype(int).sum()
    assert edge > 0  # rim light brightens the boundary band
    assert np.array_equal(toned[450, 250:270], no_rim[450, 250:270])  # not the interior


def test_full_frame_keeps_whole_generation() -> None:
    """full_frame must not cut with the camera silhouette."""
    gen = np.zeros((GH, GW, 3), np.uint8)
    gen[8:64, 8:64] = (0, 220, 40)  # mark outside a typical standing silhouette
    mask = np.zeros((GH, GW), np.float32)
    mask[180:400, 70:190] = 1.0
    cut = _comp(_theme()).compose(gen, mask)
    full = _comp(_theme(mode="full_frame")).compose(gen, mask)
    # 2x upscale: gen (8,8) lands near output (16,16)
    assert list(full[24, 24]) == [0, 220, 40]
    assert list(cut[24, 24]) != [0, 220, 40]  # person_on_plate still uses the camera cutout


def test_cover_resize_and_set_theme_errors() -> None:
    wide = _plate(1600, 900)
    r = cover_resize(wide, OW, OH)
    assert r.shape == (OH, OW, 3)
    # centered: the middle column of the source maps to the middle of the output
    src_mid = cv2.resize(wide, (round(1600 * OH / 900), OH))[:, round(1600 * OH / 900) // 2]
    assert np.abs(r[:, OW // 2].astype(int) - src_mid).max() <= 3
    th = _theme()
    th.background = None
    with pytest.raises(ValueError, match="needs a background"):
        Compositor(OW, OH).set_theme(th)
    c = _comp(_theme())
    with pytest.raises(ValueError, match="sizes differ"):
        c.compose(np.zeros((GH, GW, 3), np.uint8), np.zeros((10, 10), np.float32))


def test_demo_themes_compose_at_output_resolution() -> None:
    lib = ThemeLibrary(ROOT / "themes")
    c = Compositor(1080, 1920, mirror=True)
    gen = np.full((896, 512, 3), 100, np.uint8)
    mask = np.zeros((896, 512), np.float32)
    mask[200:800, 180:330] = 1
    for tid in lib.ids:
        c.set_theme(lib.get(tid))
        t0 = time.perf_counter()
        out = c.compose(gen, mask, camera=gen)
        assert out.shape == (1920, 1080, 3) and out.dtype == np.uint8
        assert time.perf_counter() - t0 < 0.5


def test_landscape_output_uses_landscape_assets() -> None:
    import dataclasses

    from avb.booth.theme import load_theme

    theme = load_theme(ROOT / "themes" / "ember_foxes")
    assert theme.overlay_landscape is not None and theme.background_landscape is not None
    land = Compositor(192, 108, mirror=False)
    land.set_theme(theme)
    # the top corner brackets of the landscape overlay are visible; a cover-cropped
    # portrait overlay loses them
    assert land._overlay_a is not None and land._overlay_a[5:8, 3:20].max() > 0.5
    no_land = dataclasses.replace(theme, overlay_landscape=None, background_landscape=None)
    land.set_theme(no_land)  # falls back to the portrait asset
    assert land._overlay_a is not None and land._overlay_a[5:8, 3:20].max() < 0.5
    port = Compositor(108, 192, mirror=False)
    port.set_theme(theme)
    assert port._overlay_a is not None and port._overlay_a[5:8, 3:20].max() > 0.5


def test_person_on_camera_keeps_the_real_background() -> None:
    """Only the people are generated: everywhere else shows the camera image."""
    theme = _theme("person_on_camera", feather=0)
    c = Compositor(OW, OH, mirror=False)
    c.set_theme(theme)
    gh, gw = OH // 4, OW // 4
    gen = np.full((gh, gw, 3), 250, np.uint8)  # "stadium" the model drew everywhere
    cam = np.full((gh, gw, 3), 40, np.uint8)  # the real room
    mask = np.zeros((gh, gw), np.float32)
    mask[gh // 4 : 3 * gh // 4, gw // 3 : 2 * gw // 3] = 1.0  # the person
    out = c.compose(gen, mask, camera=cam)
    assert out[5, 5].max() < 60  # background: the camera, not the generated scene
    assert out[OH // 2, OW // 2].min() > 200  # person: generated
    with pytest.raises(ValueError, match="camera"):
        c.compose(gen, mask)


def test_face_keep_shows_the_camera_and_the_body_stays_generated() -> None:
    """Face and hair (keep = 1) are the camera. The rest of the person is generated."""
    theme = _theme("person_on_camera", feather=0)
    c = Compositor(OW, OH, mirror=False)
    c.set_theme(theme)
    gh, gw = OH // 4, OW // 4
    gen = np.full((gh, gw, 3), 250, np.uint8)
    cam = np.full((gh, gw, 3), 40, np.uint8)
    mask = np.ones((gh, gw), np.float32)
    keep = np.zeros((gh, gw), np.float32)
    keep[gh // 2 - 4 : gh // 2 + 4, gw // 2 - 4 : gw // 2 + 4] = 1.0
    out = c.compose(gen, mask, camera=cam, keep=keep)
    assert out[OH // 2, OW // 2].max() < 60  # face: camera
    assert out[OH // 3, OW // 2].min() > 180  # body, away from the eroded edge: generated


def test_roi_upscale_matches_full_upscale_then_crop() -> None:
    """T-90: the person layer computed only around the people equals the full upscale."""
    from avb.booth.upscale import Upscaler, upscale_roi

    rng = np.random.default_rng(1)
    img = rng.integers(0, 255, (96, 54, 3), np.uint8)
    up = Upscaler()
    full = up(img, 540, 960)
    box = (101, 233, 377, 801)
    roi = up.roi(img, 540, 960, box)
    assert roi is not None and roi.shape == (568, 276, 3)
    diff = np.abs(roi.astype(int) - full[233:801, 101:377].astype(int))
    assert diff.max() <= 2 and diff.mean() < 0.1
    a = rng.random((96, 54)).astype(np.float32)
    fa = cv2.resize(a, (540, 960), interpolation=cv2.INTER_LINEAR)
    ra = upscale_roi(a, 540, 960, box, cv2.INTER_LINEAR)
    assert np.abs(ra - fa[233:801, 101:377]).max() < 1e-3
    assert up.roi(img, 27, 48, box) is None  # downscale: whole-image area resize


def test_person_on_camera_background_is_cached_and_not_sharpened() -> None:
    from avb.booth.upscale import Upscaler

    theme = _theme("person_on_camera", feather=0)
    c = Compositor(OW, OH, mirror=True, upscale=Upscaler())
    c.set_theme(theme)
    gh, gw = OH // 4, OW // 4
    rng = np.random.default_rng(2)
    plate = rng.integers(0, 255, (gh, gw, 3), np.uint8)  # noisy: sharpening would show
    gen = np.full((gh, gw, 3), 250, np.uint8)
    mask = np.zeros((gh, gw), np.float32)
    mask[gh // 4 : gh // 2, gw // 3 : 2 * gw // 3] = 1.0
    out1 = c.compose(gen, mask, camera=plate)
    bg1 = c._bg
    out2 = c.compose(gen, mask, camera=plate)
    assert c._bg is bg1 and np.array_equal(out1, out2)  # same plate: not recomputed
    plain = cv2.resize(cv2.flip(plate, 1), (OW, OH), interpolation=cv2.INTER_CUBIC)
    assert np.array_equal(out1[OH - 10 :, :], plain[OH - 10 :, :])  # no unsharp mask
