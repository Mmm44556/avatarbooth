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


def test_newest_chunk_replaces_unplayed_frames() -> None:
    """No playback queue: a new decode is shown at once, older leftovers are dropped."""

    class Counting(FakePipeline):
        def process_chunk(self, frames: np.ndarray) -> np.ndarray | None:
            self.chunks.append(frames.copy())
            n = len(self.chunks)
            return np.stack([np.full(frames.shape[1:], 10 * n + i, np.uint8) for i in range(4)])

    pipe = Counting(chunk_size=2)
    g = StreamDiffusionV2Generator(_cfg(), pipeline_factory=lambda _c: pipe, require_cuda=False)
    src = np.full((8, 8, 3), 200, np.uint8)
    shown = [float(g.generate(_req(src, i)).image.mean()) for i in range(5)]
    # chunk 1 after 3 frames (10, 11 shown), chunk 2 after 2 more -> 20 at once, not 12
    assert shown[2:] == [10.0, 11.0, 20.0]
    assert g.health()["queued"] == 3


def test_chunk_error_keeps_serving_and_reports() -> None:
    class Boom(FakePipeline):
        def process_chunk(self, frames: np.ndarray) -> np.ndarray | None:
            raise RuntimeError("shape mismatch")

    g = StreamDiffusionV2Generator(
        _cfg(), pipeline_factory=lambda _c: Boom(chunk_size=2), require_cuda=False
    )
    src = np.full((8, 8, 3), 200, np.uint8)
    for i in range(3):
        assert g.generate(_req(src, i)).image.mean() > 150  # still the camera
    h = g.health()
    assert not h["ok"] and "shape mismatch" in h["error"] and h["chunk_errors"] == 1


@pytest.mark.parametrize("failure", ["raise", "none"])
def test_stalled_stream_raises_and_reprepares(failure: str) -> None:
    """First chunk decodes, then nothing: generate() must not serve that frame forever."""

    class FirstOnly(FakePipeline):
        def process_chunk(self, frames: np.ndarray) -> np.ndarray | None:
            if self.chunks and len(self.prompts) == 1:
                self.chunks.append(frames.copy())
                if failure == "raise":
                    raise RuntimeError("shape mismatch")
                return None
            return super().process_chunk(frames)

    pipe = FirstOnly(chunk_size=2)
    g = StreamDiffusionV2Generator(
        _cfg(stall_s=0.05), pipeline_factory=lambda _c: pipe, require_cuda=False
    )
    src = np.full((8, 8, 3), 200, np.uint8)
    for i in range(5):  # chunk 1 decodes, chunk 2 fails
        g.generate(_req(src, i))
    assert g.health()["chunks_out"] == 1 and g.health()["chunks_in"] == 2
    time.sleep(0.1)
    with pytest.raises(GenerationError, match="stream reset"):
        g.generate(_req(src, 6))
    assert g.health()["stall_resets"] == 1 and len(pipe.prompts) == 2
    for i in range(7, 10):  # re-prepared stream decodes again
        g.generate(_req(src, i))
    assert g.health()["chunks_out"] == 2


def test_warmup_frames_are_not_shown() -> None:
    g, _pipe = _gen(FakePipeline(chunk_size=2))
    g.warmup()
    src = np.full((8, 8, 3), 200, np.uint8)
    assert g.generate(_req(src, 0)).image.mean() > 150  # camera, not a black warm-up decode
    assert g.health()["frames"] == 1


def test_factory_passes_v2_settings(tmp_path: Path, monkeypatch) -> None:
    ckpt = tmp_path / "wan"
    ckpt.mkdir()
    pipe = FakePipeline()
    monkeypatch.setattr("avb.gen.streamdiffusion_v2.cuda_available", lambda: True)
    monkeypatch.setattr("avb.gen.streamdiffusion_v2._default_pipeline_factory", lambda _c: pipe)
    g = create_generator(
        "streamdiffusionv2",
        GenConfig(v2_checkpoint=str(ckpt), width=8, height=16, v2_fps=12, v2_stall_s=2.0),
        models_dir=str(tmp_path),
    )
    assert isinstance(g, StreamDiffusionV2Generator)
    assert g.cfg.fps == 12 and g.cfg.stall_s == 2.0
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
