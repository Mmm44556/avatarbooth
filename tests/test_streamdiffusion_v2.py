"""T-35.b: StreamDiffusionV2 adapter. Glue tested with a fake pipeline; real V2 is cuda."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pytest

from avb.config import GenConfig
from avb.core.types import GenRequest
from avb.gen.base import GenerationError, ThemeParams
from avb.gen.factory import create_generator
from avb.gen.similarity import SimilarityFilteredGenerator
from avb.gen.streamdiffusion_v2 import StreamDiffusionV2Generator, V2BackendConfig


class FakePipeline:
    def __init__(self, chunk_size: int = 2, width: int = 8, height: int = 8) -> None:
        self.chunk_size = chunk_size
        self.width, self.height = width, height
        self.prompts: list[str] = []
        self.chunks: list[np.ndarray] = []
        self.noise_scale = 0.8
        self.closed = False

    def set_noise_scale(self, strength: float) -> None:
        self.noise_scale = float(strength)

    def prepare(self, prompt: str) -> None:
        self.prompts.append(prompt)

    def process_chunk(self, frames: np.ndarray) -> np.ndarray | None:
        self.chunks.append(frames.copy())
        return 255 - frames  # invert so tests can see a transform

    def close(self) -> None:
        self.closed = True


def _cfg(**kw) -> V2BackendConfig:
    return V2BackendConfig(checkpoint_folder="ckpts", width=8, height=8, **kw)


def _gen(
    pipe: FakePipeline | None = None, theme: ThemeParams | None = None
) -> tuple[StreamDiffusionV2Generator, FakePipeline]:
    pipe = pipe or FakePipeline()
    g = StreamDiffusionV2Generator(
        _cfg(), theme=theme, pipeline_factory=lambda _c: pipe, require_cuda=False
    )
    return g, pipe


def _req(img: np.ndarray, fid: int = 0) -> GenRequest:
    return GenRequest(fid, fid * 33, img, {}, "t", 0)


def test_holds_camera_until_first_chunk_then_inverts() -> None:
    g, pipe = _gen(FakePipeline(chunk_size=2, width=8, height=8))
    src = np.full((16, 16, 3), 200, np.uint8)
    a = g.generate(_req(src, 0)).image
    b = g.generate(_req(src, 1)).image
    assert a.shape == (16, 16, 3) and a.mean() > 150  # still the camera
    assert b.mean() > 150
    c = g.generate(_req(src, 2)).image  # 1 + chunk_size = 3
    assert len(pipe.chunks) == 1 and pipe.chunks[0].shape == (3, 8, 8, 3)
    assert c.mean() < 80  # inverted


def test_later_chunks_use_chunk_size_only() -> None:
    g, pipe = _gen(FakePipeline(chunk_size=2, width=8, height=8))
    src = np.full((8, 8, 3), 10, np.uint8)
    for i in range(3):
        g.generate(_req(src, i))
    assert len(pipe.chunks) == 1
    for i in range(3, 5):
        g.generate(_req(src, i))
    assert len(pipe.chunks) == 2
    assert pipe.chunks[1].shape[0] == 2


def test_theme_swap_resets_buffer_and_sets_noise() -> None:
    g, pipe = _gen(theme=ThemeParams(prompt="navy jersey", strength=0.7))
    assert pipe.prompts[0] == "navy jersey" and pipe.noise_scale == pytest.approx(0.7)
    src = np.zeros((8, 8, 3), np.uint8)
    g.generate(_req(src, 0))
    g.load_theme(ThemeParams(prompt="orange jersey", strength=0.9, params_version=2))
    assert pipe.prompts[-1] == "orange jersey" and pipe.noise_scale == pytest.approx(0.9)
    assert g.health()["params_version"] == 2
    g.generate(_req(src, 1))
    assert len(pipe.chunks) == 0  # buffer was cleared


def test_health_and_close() -> None:
    g, pipe = _gen()
    g.warmup()
    h = g.health()
    assert h["ok"] and h["backend"] == "streamdiffusionv2" and h["chunk_size"] == 2
    g.close()
    assert pipe.closed


def test_factory_needs_config_and_skips_similarity(tmp_path: Path, monkeypatch) -> None:
    with pytest.raises(ValueError, match="GenConfig"):
        create_generator("streamdiffusionv2")
    with pytest.raises(ValueError, match="unknown generator"):
        create_generator("magic")

    ckpt = tmp_path / "wan"
    ckpt.mkdir()
    pipe = FakePipeline()
    monkeypatch.setattr("avb.gen.streamdiffusion_v2.cuda_available", lambda: True)
    monkeypatch.setattr("avb.gen.streamdiffusion_v2._default_pipeline_factory", lambda _c: pipe)
    g = create_generator(
        "streamdiffusionv2",
        GenConfig(
            v2_checkpoint=str(ckpt),
            similarity_filter=True,
            width=8,
            height=16,
            v2_delay_s=0.0,
        ),
        models_dir=str(tmp_path),
    )
    assert isinstance(g, StreamDiffusionV2Generator)
    assert not isinstance(g, SimilarityFilteredGenerator)
    g.close()


def test_missing_checkpoint_and_bad_mode() -> None:
    with pytest.raises(GenerationError, match="checkpoint folder"):
        StreamDiffusionV2Generator(
            V2BackendConfig(checkpoint_folder=""),
            require_cuda=False,
            pipeline_factory=lambda c: FakePipeline(),
        )
    with pytest.raises(ValueError, match="v2 mode"):
        StreamDiffusionV2Generator(
            _cfg(mode="pipe"), pipeline_factory=lambda c: FakePipeline(), require_cuda=False
        )


def test_import_error_is_generation_error(tmp_path: Path, monkeypatch) -> None:
    ckpt = tmp_path / "wan"
    ckpt.mkdir()
    monkeypatch.setattr("avb.gen.streamdiffusion_v2.cuda_available", lambda: True)

    def boom(_cfg: V2BackendConfig) -> FakePipeline:
        raise GenerationError(
            "streamdiffusionv2 failed to import (missing); see docs/CUDA_SETUP.md"
        )

    monkeypatch.setattr("avb.gen.streamdiffusion_v2._default_pipeline_factory", boom)
    with pytest.raises(GenerationError, match="CUDA_SETUP"):
        StreamDiffusionV2Generator(
            V2BackendConfig(checkpoint_folder=str(ckpt), width=8, height=8),
            require_cuda=False,
        )


class SlowPipeline(FakePipeline):
    def __init__(
        self, delay: float = 0.4, chunk_size: int = 2, width: int = 8, height: int = 8
    ) -> None:
        super().__init__(chunk_size=chunk_size, width=width, height=height)
        self.delay = delay

    def process_chunk(self, frames: np.ndarray) -> np.ndarray | None:
        time.sleep(self.delay)
        return super().process_chunk(frames)


def _wait_queued(g: StreamDiffusionV2Generator, n: int, timeout: float = 2.0) -> None:
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout:
        if g.health()["queued"] >= n:
            return
        time.sleep(0.01)
    raise AssertionError(f"queued {g.health()['queued']} < {n}: {g.health()}")


def test_delay_generate_does_not_wait_for_chunk() -> None:
    pipe = SlowPipeline(delay=0.4, chunk_size=2, width=8, height=8)
    g = StreamDiffusionV2Generator(
        _cfg(delay_s=2.0, fps=16),
        pipeline_factory=lambda _c: pipe,
        require_cuda=False,
    )
    src = np.full((8, 8, 3), 100, np.uint8)
    try:
        t0 = time.perf_counter()
        for i in range(5):
            res = g.generate(_req(src, i))
            assert res.latency_ms < 80
        assert time.perf_counter() - t0 < 0.3
    finally:
        g.close()
    assert pipe.closed


def test_delay_holds_restyle_until_buffer_is_full() -> None:
    # delay 1s @ 10 fps → hold 10 decoded frames before playback starts
    pipe = FakePipeline(chunk_size=2, width=8, height=8)
    g = StreamDiffusionV2Generator(
        _cfg(delay_s=1.0, fps=10),
        pipeline_factory=lambda _c: pipe,
        require_cuda=False,
    )
    src = np.full((8, 8, 3), 200, np.uint8)
    try:
        for i in range(3):
            assert g.generate(_req(src, i)).image.mean() > 150
        _wait_queued(g, 1)
        assert g.health()["hold"] == 10
        still = g.generate(_req(src, 50))
        assert still.image.mean() > 150  # not yet past the hold
        for i in range(51, 80):
            g.generate(_req(src, i))
            if g.health()["queued"] > 10:
                break
        _wait_queued(g, 11)
        shown = g.generate(_req(src, 90)).image
        assert shown.mean() < 80  # inverted restyle
    finally:
        g.close()


def test_delay_keeps_playing_when_queue_falls_below_hold() -> None:
    """GPU slower than fps must still advance; a hard hold floor froze the character."""

    class OneChunk(FakePipeline):
        def process_chunk(self, frames: np.ndarray) -> np.ndarray | None:
            if self.chunks:
                return None
            self.chunks.append(frames.copy())
            t = frames.shape[0]
            return np.stack(
                [np.full(frames.shape[1:], 40 * (i + 1), np.uint8) for i in range(t)],
                axis=0,
            )

    pipe = OneChunk(chunk_size=2, width=8, height=8)
    g = StreamDiffusionV2Generator(
        _cfg(delay_s=0.2, fps=10),  # hold = 2
        pipeline_factory=lambda _c: pipe,
        require_cuda=False,
    )
    src = np.full((8, 8, 3), 200, np.uint8)
    try:
        for i in range(8):
            g.generate(_req(src, i))
            if g.health()["queued"] >= 3:
                break
        _wait_queued(g, 3)
        first = g.generate(_req(src, 20)).image.mean()
        assert 20 < first < 55  # ~40
        time.sleep(0.12)
        second = g.generate(_req(src, 21)).image.mean()
        assert second > first + 10  # ~60; would stay ~40 if hold floor froze playback
    finally:
        g.close()


def test_factory_passes_delay(tmp_path: Path, monkeypatch) -> None:
    ckpt = tmp_path / "wan"
    ckpt.mkdir()
    pipe = FakePipeline()
    monkeypatch.setattr("avb.gen.streamdiffusion_v2.cuda_available", lambda: True)
    monkeypatch.setattr("avb.gen.streamdiffusion_v2._default_pipeline_factory", lambda _c: pipe)
    g = create_generator(
        "streamdiffusionv2",
        GenConfig(v2_checkpoint=str(ckpt), width=8, height=16, v2_delay_s=2.0),
        models_dir=str(tmp_path),
    )
    try:
        assert isinstance(g, StreamDiffusionV2Generator)
        assert g.cfg.delay_s == 2.0 and g.health()["worker"] is True
    finally:
        g.close()


@pytest.mark.cuda
def test_cuda_v2_installed_or_skip(tmp_path: Path) -> None:
    pytest.importorskip("streamdiffusionv2")
    from avb.gen.streamdiffusion_v2 import cuda_available

    if not cuda_available():
        pytest.skip("no CUDA")
    ckpt = Path("models/streamdiffusionv2/wan_causal_dmd_v2v")
    if not ckpt.is_dir():
        pytest.skip(f"V2 checkpoint missing: {ckpt}")
    g = StreamDiffusionV2Generator(
        V2BackendConfig(checkpoint_folder=str(ckpt), width=512, height=512, steps=1)
    )
    img = np.full((512, 512, 3), 120, np.uint8)
    res = g.generate(_req(img, 0))
    assert res.image.shape == (512, 512, 3) and res.image.dtype == np.uint8
    g.close()
