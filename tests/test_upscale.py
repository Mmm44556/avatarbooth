"""T-43: upscaling (size, quality sanity, speed)."""

from __future__ import annotations

import time

import cv2
import numpy as np
import pytest

from avb.booth.compositor import Compositor
from avb.booth.upscale import Upscaler
from avb.config import ConfigError, load_config


def _img(w: int = 512, h: int = 896) -> np.ndarray:
    rng = np.random.default_rng(0)
    small = rng.integers(0, 255, (h // 8, w // 8, 3), np.uint8)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC)


@pytest.mark.parametrize("method", ["linear", "cubic", "lanczos"])
@pytest.mark.parametrize("size", [(1080, 1920), (720, 1280), (256, 448)])
def test_output_size(method: str, size: tuple[int, int]) -> None:
    out = Upscaler(method)(_img(), *size)
    assert out.shape == (size[1], size[0], 3) and out.dtype == np.uint8


def test_sharpening_adds_detail_without_shifting_colors() -> None:
    src = _img()  # smooth color field ...
    for i in range(0, 512, 32):  # ... plus hard edges, like a generated frame has
        cv2.rectangle(src, (i, i), (i + 20, i + 300), (240, 240, 240), 2)
    soft = Upscaler(sharpen=0.0)(src, 1080, 1920)
    sharp = Upscaler(sharpen=0.4)(src, 1080, 1920)

    def detail(x: np.ndarray) -> float:
        return float(np.abs(cv2.Laplacian(cv2.cvtColor(x, cv2.COLOR_RGB2GRAY), cv2.CV_32F)).mean())

    assert detail(sharp) > detail(soft) * 1.1
    assert np.abs(sharp.astype(float).mean((0, 1)) - soft.astype(float).mean((0, 1))).max() < 1.5
    flat = np.full((64, 64, 3), 77, np.uint8)
    assert (Upscaler()(flat, 128, 128) == 77).all()  # no ringing on flat input


def test_default_upscale_under_5ms_on_1080x1920() -> None:
    up, src = Upscaler(), _img()
    up(src, 1080, 1920)
    t = []
    for _ in range(30):
        t0 = time.perf_counter()
        up(src, 1080, 1920)
        t.append((time.perf_counter() - t0) * 1000)
    assert float(np.median(t)) < 5.0, np.median(t)


def test_plugs_into_compositor_and_validates() -> None:
    from pathlib import Path

    from avb.booth.theme import ThemeLibrary

    c = Compositor(1080, 1920, upscale=Upscaler())
    c.set_theme(ThemeLibrary(Path(__file__).resolve().parents[1] / "themes").get("ember_foxes"))
    img = _img()
    assert c.compose(img, np.ones((896, 512), np.float32), camera=img).shape == (1920, 1080, 3)
    with pytest.raises(ValueError):
        Upscaler("nearest-ish")
    with pytest.raises(ValueError):
        Upscaler(sharpen=-1)


def test_config_gen_aspect_must_match_output() -> None:
    cfg = load_config(None)
    assert (cfg.gen.width, cfg.gen.height) == (512, 896)  # 9:16 like 1080x1920
    with pytest.raises(ConfigError, match="aspect"):
        load_config(None, {"gen.height": 512})
    rotated = load_config(
        None, {"display.width": 1920, "display.height": 1080, "display.rotate": 90}
    )
    assert rotated.content_size() == (1080, 1920)  # landscape signal, portrait wall
    with pytest.raises(ConfigError, match="aspect"):
        load_config(None, {"display.width": 1920, "display.height": 1080})
