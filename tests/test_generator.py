"""T-20: Generator interface and PassthroughGenerator."""

from __future__ import annotations

import time

import numpy as np
import pytest

from avb.config import GenConfig
from avb.core.types import GenRequest
from avb.gen.base import GenerationError, ThemeParams
from avb.gen.factory import create_generator
from avb.gen.passthrough import PassthroughGenerator


def _img(h: int, w: int, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    base = np.zeros((h, w, 3), np.uint8)
    base[: h // 2] = (200, 120, 60)
    base[h // 2 :, : w // 3] = (30, 160, 220)
    return np.clip(base + rng.integers(0, 40, base.shape), 0, 255).astype(np.uint8)


def _req(img: np.ndarray, fid: int = 0) -> GenRequest:
    return GenRequest(fid, fid * 33, img, {}, "t", 0)


@pytest.mark.parametrize("shape", [(512, 512), (896, 512), (97, 131), (8, 8)])
def test_output_size_matches_input(shape: tuple[int, int]) -> None:
    img = _img(*shape)
    res = PassthroughGenerator().generate(_req(img, 7))
    assert res.image.shape == img.shape and res.image.dtype == np.uint8
    assert res.frame_id == 7 and res.skipped is False


def test_deterministic_for_same_input_and_params() -> None:
    theme = ThemeParams(strength=0.7, tint=(255, 60, 30), tint_strength=0.4)
    img = _img(256, 256)
    a = PassthroughGenerator(theme=theme).generate(_req(img)).image
    b = PassthroughGenerator(theme=theme).generate(_req(img.copy())).image
    g = PassthroughGenerator(theme=theme)
    c = [g.generate(_req(img, i)).image for i in range(3)]
    assert np.array_equal(a, b) and all(np.array_equal(a, x) for x in c)
    other = PassthroughGenerator(theme=ThemeParams(strength=0.2)).generate(_req(img)).image
    assert not np.array_equal(a, other)


def test_strength_and_tint() -> None:
    img = _img(128, 128)
    zero = PassthroughGenerator(theme=ThemeParams(strength=0.0)).generate(_req(img)).image
    assert np.array_equal(zero, img)  # strength 0 = input unchanged (like img2img)
    full = PassthroughGenerator(theme=ThemeParams(strength=1.0)).generate(_req(img)).image
    assert np.abs(full.astype(int) - img).mean() > 5
    red = (
        PassthroughGenerator(theme=ThemeParams(strength=0.0, tint=(255, 0, 0), tint_strength=0.6))
        .generate(_req(img))
        .image
    )
    r, g, b = red.reshape(-1, 3).mean(0) - img.reshape(-1, 3).mean(0)
    assert r > g and r > b and g < 0 and b < 0


@pytest.mark.parametrize("delay_ms", [10.0, 33.0, 60.0])
def test_simulated_delay_within_5ms(delay_ms: float) -> None:
    g = PassthroughGenerator(delay_ms=delay_ms)
    img = _img(64, 64)  # processing time well below the delay
    for i in range(5):
        t0 = time.perf_counter()
        res = g.generate(_req(img, i))
        wall = (time.perf_counter() - t0) * 1000
        assert abs(wall - delay_ms) < 5.0, wall
        assert abs(res.latency_ms - delay_ms) < 5.0, res.latency_ms


def test_delay_does_not_add_to_slow_processing() -> None:
    g = PassthroughGenerator(delay_ms=0.5)
    res = g.generate(_req(_img(512, 512)))
    plain = PassthroughGenerator().generate(_req(_img(512, 512)))
    assert res.latency_ms < plain.latency_ms + 5.0


def test_hot_theme_swap_and_health() -> None:
    g = PassthroughGenerator()
    g.warmup()
    assert g.health()["frames"] == 0
    img = _img(64, 64)
    before = g.generate(_req(img)).image
    g.load_theme(
        ThemeParams(theme_id="night", tint=(20, 20, 200), tint_strength=0.5, params_version=3)
    )
    after = g.generate(_req(img, 1)).image
    assert not np.array_equal(before, after)
    h = g.health()
    assert h["ok"] and h["theme_id"] == "night" and h["params_version"] == 3
    assert h["frames"] == 2 and h["backend"] == "passthrough"


def test_invalid_input_and_params() -> None:
    with pytest.raises(GenerationError):
        PassthroughGenerator().generate(_req(np.zeros((8, 8), np.uint8)))
    with pytest.raises(GenerationError):
        PassthroughGenerator().generate(_req(np.zeros((8, 8, 3), np.float32)))
    with pytest.raises(ValueError):
        ThemeParams(strength=1.5)
    with pytest.raises(ValueError):
        PassthroughGenerator(delay_ms=-1)


def test_factory() -> None:
    g = create_generator("passthrough", GenConfig(passthrough_delay_ms=12.0))
    inner = getattr(g, "inner", g)  # wrapped in the similarity filter by default (T-32)
    assert isinstance(inner, PassthroughGenerator) and inner.delay_ms == 12.0
    raw = create_generator("passthrough", GenConfig(similarity_filter=False))
    assert isinstance(raw, PassthroughGenerator)
    with pytest.raises(ValueError, match="GenConfig"):
        create_generator("streamdiffusion")  # needs gen.base_model (T-31)
    with pytest.raises(ValueError):
        create_generator("magic")


def test_passthrough_satisfies_protocol() -> None:
    from avb.gen.base import Generator

    def use(g: Generator) -> None:
        g.load_theme(ThemeParams())
        g.warmup()
        g.generate(_req(_img(16, 16)))
        assert g.health()["ok"]
        g.close()

    use(PassthroughGenerator())
