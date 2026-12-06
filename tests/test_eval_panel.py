"""T-62: evaluation panel + metric values on known inputs."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

import eval_panel
import make_synthetic_fixtures as msf
from avb.booth.metrics import FACE_IDX, face_geometry, flicker, identity_proxy, warp_error
from avb.booth.theme import ThemeLibrary
from avb.core.capture import VideoSource
from avb.gen.passthrough import PassthroughGenerator

ROOT = Path(__file__).resolve().parents[1]


def _face() -> np.ndarray:
    lm = np.zeros((478, 2))
    pts = {
        "eye_l": (40, 50),
        "eye_r": (80, 50),
        "nose_bridge": (60, 50),
        "nose_tip": (60, 75),
        "forehead": (60, 10),
        "chin": (60, 110),
        "cheek_l": (20, 60),
        "cheek_r": (100, 60),
        "mouth_l": (45, 90),
        "mouth_r": (75, 90),
        "lip_top": (60, 87),
        "lip_bottom": (60, 93),
    }
    for k, xy in pts.items():
        lm[FACE_IDX[k]] = xy
    return lm


def test_face_geometry_known_values() -> None:
    g = face_geometry(_face())
    # eye 40/80, nose 25/100, mouth 30/80, eyes->mouth 40/100, width/height 80/100
    np.testing.assert_allclose(g, [0.5, 0.25, 0.375, 0.4, 0.8])


def test_identity_proxy_known_values_and_invariance() -> None:
    a = _face()
    assert identity_proxy(a, a) == 0.0
    th = np.deg2rad(20)
    rot = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    moved = (a @ rot.T) * 2.5 + [300, -40]  # similarity transform: same proportions
    assert identity_proxy(a, moved) == pytest.approx(0.0, abs=1e-9)
    wide = a.copy()
    wide[FACE_IDX["eye_l"]] = (36, 50)
    wide[FACE_IDX["eye_r"]] = (84, 50)  # eye distance 40 -> 48 (+20%), nothing else
    assert identity_proxy(a, wide) == pytest.approx(0.2 / 5)


def test_flicker_and_warp_error_known_values() -> None:
    rng = np.random.default_rng(0)
    cam = rng.integers(0, 255, (60, 80, 3), np.uint8)  # textured, static between frames
    a = np.full((60, 80, 3), 100, np.uint8)
    b = np.full((60, 80, 3), 110, np.uint8)
    assert flicker(a, b, cam, cam) == pytest.approx(10.0)
    assert flicker(a, a, cam, cam) == 0.0
    mask = np.zeros((60, 80), np.float32)
    mask[20:40, 20:50] = 1
    assert warp_error(a, b, cam, cam, mask) == pytest.approx(10.0, abs=0.01)


def test_panel_on_synthetic_fixture(tmp_path: Path, synthetic_dir: Path) -> None:
    theme = ThemeLibrary(ROOT / "themes").get("jade_tide")
    result, panels = eval_panel.evaluate(
        synthetic_dir / "crossing.avi",
        PassthroughGenerator(),
        theme.params,
        (256, 144),  # landscape like the 640x360 fixture: the crop covers both people
        frames=30,
        identity=True,
    )
    s = result["summary"]
    assert s["frames"] == 30 and len(result["per_frame"]) == 30
    for k in ("flicker_raw", "flicker_out", "warp_error_raw", "warp_error_out"):
        assert isinstance(s[k], float) and s[k] >= 0, k  # (reduction itself: T-42 tests)
    assert s["faces_measured"] == 0 and s["identity_raw"] is None  # geometric people: no faces
    eval_panel.write_report(result, panels, tmp_path, "crossing")
    page = (tmp_path / "index.html").read_text(encoding="utf-8")
    assert "<svg" in page and str(s["flicker_raw"]) in page
    assert json.loads((tmp_path / "metrics.json").read_text())["summary"] == s
    with VideoSource(tmp_path / "side_by_side.mp4") as src:
        got = list(src)
    assert len(got) == 30 and got[0][2].shape == (144, 256 * 3, 3)


def test_cli(tmp_path: Path, synthetic_dir: Path) -> None:
    assert (
        eval_panel.main(
            [
                "--source",
                str(synthetic_dir / "approach.avi"),
                "--frames",
                "10",
                "--no-identity",
                "--out",
                str(tmp_path),
            ]
        )
        == 0
    )
    assert (tmp_path / "index.html").is_file()
    assert msf  # fixtures module importable for ground-truth vision
