"""T-35.b: StreamDiffusionV2 adapter. Glue tested with a fake pipeline; real V2 is cuda."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pytest

from avb.config import GenConfig
from avb.core.types import GenRequest
from avb.gen.base import GenerationError, GenerationOOM, ThemeParams
from avb.gen.factory import create_generator
from avb.gen.similarity import SimilarityFilteredGenerator
from avb.gen.streamdiffusion_v2 import (
    StreamDiffusionV2Generator,
    V2BackendConfig,
    live_chunk_span,
)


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
    pipe: FakePipeline | None = None, theme: ThemeParams | None = None, **kw
) -> tuple[StreamDiffusionV2Generator, FakePipeline]:
    pipe = pipe or FakePipeline()
    g = StreamDiffusionV2Generator(
        _cfg(**kw), theme=theme, pipeline_factory=lambda _c: pipe, require_cuda=False
    )
    return g, pipe


def _req(img: np.ndarray, fid: int = 0, fps: float = 16.0) -> GenRequest:
    """PTS spaced at ``fps`` (default: the model rate, so every frame is kept)."""
    return GenRequest(fid, int(np.ceil(fid * 1000.0 / fps)), img, {}, "t", 0)


def _wait(cond, timeout: float = 2.0) -> None:
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout:
        if cond():
            return
        time.sleep(0.005)
    raise AssertionError("timed out")


def test_holds_camera_until_first_chunk_then_shows_decode() -> None:
    g, pipe = _gen(FakePipeline(chunk_size=2))
    src = np.full((16, 16, 3), 200, np.uint8)
    try:
        for i in range(3):  # 1 + chunk_size = 3 frames for the first chunk
            img = g.generate(_req(src, i)).image
            assert img.shape == (16, 16, 3) and img.mean() > 150  # still the camera
        _wait(lambda: g.health()["chunks_out"] == 1)
        assert pipe.chunks[0].shape == (3, 8, 8, 3)
        assert g.generate(_req(src, 3)).image.mean() < 80  # inverted, right away
    finally:
        g.close()


def test_generate_never_waits_for_a_chunk() -> None:
    class Slow(FakePipeline):
        def process_chunk(self, frames: np.ndarray) -> np.ndarray | None:
            time.sleep(0.4)
            return super().process_chunk(frames)

    g, _pipe = _gen(Slow(chunk_size=2))
    src = np.full((8, 8, 3), 100, np.uint8)
    try:
        t0 = time.perf_counter()
        for i in range(6):
            g.generate(_req(src, i))
        assert time.perf_counter() - t0 < 0.2
    finally:
        g.close()


def test_later_chunks_use_the_official_motion_index() -> None:
    """First chunk start_idx=0 (no motion lookup). Later chunks index cat(prev, chunk)."""
    assert live_chunk_span(True, 5) == (0, 5)
    assert live_chunk_span(False, 4) == (1, 5)


def test_later_chunks_are_contiguous_chunk_size() -> None:
    g, pipe = _gen(FakePipeline(chunk_size=2))
    try:
        for i in range(7):
            g.generate(_req(np.full((8, 8, 3), i * 10, np.uint8), i))
            time.sleep(0.01)
        _wait(lambda: len(pipe.chunks) == 3)
        firsts = [int(c[:, 0, 0, 0].tolist()[0]) for c in pipe.chunks]
        assert [c.shape[0] for c in pipe.chunks] == [3, 2, 2]
        assert firsts == [0, 30, 50]  # no frame skipped between chunks
    finally:
        g.close()


def test_camera_is_kept_on_the_model_fps_grid() -> None:
    g, _pipe = _gen(FakePipeline(chunk_size=8), fps=15)
    src = np.full((8, 8, 3), 200, np.uint8)
    try:
        for i in range(9):  # 30 fps camera for 0.3 s -> 5 frames at 15 fps
            g.generate(_req(src, i, fps=30))
        assert g.health()["buffered"] == 5
    finally:
        g.close()


def test_input_grid_follows_a_slow_gpu() -> None:
    """GPU sustaining ~5 fps: keep frames ~200 ms apart instead of bursts with jumps."""
    g, _pipe = _gen(FakePipeline(chunk_size=8), fps=16)
    src = np.full((8, 8, 3), 200, np.uint8)
    try:
        g._gpu_fps = 5.0  # as measured from process_chunk
        for i in range(16):  # 1 s of camera at 16 fps
            g.generate(_req(src, i))
        assert g.health()["buffered"] == 5
    finally:
        g.close()


def test_gpu_rate_is_measured() -> None:
    class Slow(FakePipeline):
        def process_chunk(self, frames: np.ndarray) -> np.ndarray | None:
            time.sleep(0.05 * len(frames))  # ~20 frames/s
            return super().process_chunk(frames)

    g, _pipe = _gen(Slow(chunk_size=2), fps=30)
    src = np.full((8, 8, 3), 200, np.uint8)
    try:
        for i in range(3):
            g.generate(_req(src, i, fps=30))
        _wait(lambda: g.health()["chunks_out"] == 1)
        assert g.health()["gpu_fps"] < 29
    finally:
        g.close()


def test_theme_swap_resets_buffer_and_sets_noise() -> None:
    g, pipe = _gen(theme=ThemeParams(prompt="navy jersey", strength=0.7))
    try:
        assert pipe.prompts[0] == "navy jersey" and pipe.noise_scale == pytest.approx(0.7)
        src = np.zeros((8, 8, 3), np.uint8)
        g.generate(_req(src, 0))
        g.load_theme(ThemeParams(prompt="orange jersey", strength=0.9, params_version=2))
        _wait(lambda: pipe.prompts[-1] == "orange jersey")
        assert pipe.noise_scale == pytest.approx(0.9)
        assert g.health()["params_version"] == 2 and g.health()["buffered"] == 0
    finally:
        g.close()


def test_same_theme_again_keeps_the_stream() -> None:
    theme = ThemeParams(prompt="navy jersey")
    g, pipe = _gen(theme=theme)
    try:
        g.load_theme(ThemeParams(prompt="navy jersey"))
        time.sleep(0.05)
        assert pipe.prompts == ["navy jersey"]
    finally:
        g.close()


def test_health_and_close() -> None:
    g, pipe = _gen()
    g.warmup()
    h = g.health()
    assert h["ok"] and h["worker"] and h["backend"] == "streamdiffusionv2"
    assert h["chunk_size"] == 2 and h["queued"] == 0  # warm-up frames are not shown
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

    g, pipe = _gen(Counting(chunk_size=2))
    src = np.full((8, 8, 3), 200, np.uint8)
    try:
        for i in range(3):
            g.generate(_req(src, i))
        _wait(lambda: g.health()["chunks_out"] == 1)
        assert g.generate(_req(src, 3)).image.mean() == 10
        g.generate(_req(src, 4))  # completes chunk 2
        _wait(lambda: g.health()["chunks_out"] == 2)
        assert g.generate(_req(src, 5)).image.mean() == 20  # not 11
    finally:
        g.close()


def test_chunk_error_keeps_serving_and_reports() -> None:
    class Boom(FakePipeline):
        def process_chunk(self, frames: np.ndarray) -> np.ndarray | None:
            raise RuntimeError("shape mismatch")

    g, _pipe = _gen(Boom(chunk_size=2))
    src = np.full((8, 8, 3), 200, np.uint8)
    try:
        for i in range(3):
            assert g.generate(_req(src, i)).image.mean() > 150  # still the camera
        _wait(lambda: g.health()["chunk_errors"] == 1)
        h = g.health()
        assert not h["ok"] and "shape mismatch" in h["error"] and h["worker"]
    finally:
        g.close()


def test_gpu_thread_survives_a_failing_prepare() -> None:
    class BadTheme(FakePipeline):
        def prepare(self, prompt: str) -> None:
            super().prepare(prompt)
            if prompt == "boom":
                raise RuntimeError("CUDA out of memory")

    g, pipe = _gen(BadTheme(chunk_size=2))
    src = np.full((8, 8, 3), 200, np.uint8)
    try:
        g.load_theme(ThemeParams(prompt="boom"))
        _wait(lambda: g.health()["chunk_errors"] >= 1)
        assert g.health()["worker"] and "out of memory" in g.health()["error"]
        g.load_theme(ThemeParams(prompt="ok"))
        for i in range(3):
            g.generate(_req(src, i))
        _wait(lambda: g.health()["chunks_out"] == 1)
        assert g.health()["ok"]
    finally:
        g.close()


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

    g, pipe = _gen(FirstOnly(chunk_size=2), stall_s=0.05)
    src = np.full((8, 8, 3), 200, np.uint8)
    try:
        for i in range(3):
            g.generate(_req(src, i))
        _wait(lambda: g.health()["chunks_out"] == 1)
        for i in range(3, 5):
            g.generate(_req(src, i))
        _wait(lambda: g.health()["chunks_in"] == 2)
        time.sleep(0.1)
        with pytest.raises(GenerationError, match="stream reset"):
            g.generate(_req(src, 5))
        _wait(lambda: len(pipe.prompts) == 2)
        assert g.health()["stall_resets"] == 1
        for i in range(6, 9):  # re-prepared stream decodes again
            g.generate(_req(src, i))
        _wait(lambda: g.health()["chunks_out"] == 2)
    finally:
        g.close()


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
    try:
        assert g.cfg.fps == 12 and g.cfg.stall_s == 2.0 and g.health()["worker"]
    finally:
        g.close()


def test_result_frame_id_is_the_source_camera_frame() -> None:
    """The booth matches the mask to the frame a decode came from, not the newest one."""

    class Lagging(FakePipeline):  # like "single" mode: one chunk of None before output
        def process_chunk(self, frames: np.ndarray) -> np.ndarray | None:
            self.chunks.append(frames.copy())
            return None if len(self.chunks) == 2 else 255 - frames

    g, _pipe = _gen(Lagging(chunk_size=2))
    src = np.full((8, 8, 3), 200, np.uint8)
    try:
        for i in range(3):
            g.generate(_req(src, i))
        _wait(lambda: g.health()["chunks_out"] == 1)
        assert g.generate(_req(src, 3)).frame_id == 0  # first decode of chunk [0, 1, 2]
        for i in range(4, 7):  # chunk [3, 4] -> None, chunk [5, 6] -> decodes [3, 4]
            g.generate(_req(src, i))
            time.sleep(0.02)
        _wait(lambda: g.health()["chunks_out"] == 2)
        assert g.generate(_req(src, 7)).frame_id == 3
        assert g.generate(_req(src, 8)).frame_id == 4
    finally:
        g.close()


def test_chunk_error_does_not_shift_later_frame_ids() -> None:
    """T-85: a failed chunk's ids are dropped, so later decodes keep their own source id."""

    class FailOnce(FakePipeline):
        def process_chunk(self, frames: np.ndarray) -> np.ndarray | None:
            self.chunks.append(frames.copy())
            if len(self.chunks) == 2:
                raise RuntimeError("transient")
            return 255 - frames

    g, _pipe = _gen(FailOnce(chunk_size=2))
    src = np.full((8, 8, 3), 200, np.uint8)
    try:
        for i in range(3):  # chunk [0, 1, 2] decodes
            g.generate(_req(src, i))
        _wait(lambda: g.health()["chunks_out"] == 1)
        for i in range(3, 5):  # chunk [3, 4] fails
            g.generate(_req(src, i))
        _wait(lambda: g.health()["chunk_errors"] == 1)
        for i in range(5, 7):  # chunk [5, 6] decodes
            g.generate(_req(src, i))
        _wait(lambda: g.health()["chunks_out"] == 2)
        assert g.generate(_req(src, 7)).frame_id == 5  # not 3 (the failed chunk)
        assert g.generate(_req(src, 8)).frame_id == 6
    finally:
        g.close()


def test_pending_until_first_decode_and_theme_swap_keeps_last() -> None:
    """T-86: no decode yet -> pending (the booth never shows the raw camera); a theme swap
    holds the last decode; reset_stream (new visitor) forgets it."""
    g, pipe = _gen(FakePipeline(chunk_size=2))
    src = np.full((8, 8, 3), 200, np.uint8)
    try:
        assert g.generate(_req(src, 0)).pending
        for i in range(1, 3):
            g.generate(_req(src, i))
        _wait(lambda: g.health()["chunks_out"] == 1)
        first = g.generate(_req(src, 3))
        assert not first.pending and first.image.mean() < 80
        g.load_theme(ThemeParams(prompt="other", params_version=1))
        held = g.generate(_req(src, 4))
        assert not held.pending and held.image.mean() < 80  # last decode, not the camera
        _wait(lambda: pipe.prompts[-1] == "other")
        g.reset_stream()
        _wait(lambda: len(pipe.prompts) == 3)
        assert g.generate(_req(src, 5)).pending
    finally:
        g.close()


def test_oom_reports_pauses_then_recovers() -> None:
    """T-87: OOM -> GenerationOOM and a pause (no reset every stall_s), then re-prepare."""

    class Oom(FakePipeline):
        oom = True

        def process_chunk(self, frames: np.ndarray) -> np.ndarray | None:
            if self.oom:
                self.oom = False
                raise RuntimeError("CUDA out of memory. Tried to allocate 2.00 GiB")
            return super().process_chunk(frames)

    g, pipe = _gen(Oom(chunk_size=2), oom_retry_s=0.3, stall_s=0.05)
    src = np.full((8, 8, 3), 200, np.uint8)
    try:
        for i in range(3):
            g.generate(_req(src, i))
        _wait(lambda: g.health()["oom_errors"] == 1)
        h = g.health()
        assert not h["ok"] and "out of GPU memory" in h["error"] and "oom_retry_in_s" in h
        with pytest.raises(GenerationOOM):
            g.generate(_req(src, 3))
        time.sleep(0.1)
        assert len(pipe.prompts) == 1 and g.health()["stall_resets"] == 0  # paused
        _wait(lambda: len(pipe.prompts) == 2, timeout=2.0)  # re-prepared after the pause
        _wait(lambda: g.health()["ok"])
        for i in range(4, 7):
            g.generate(_req(src, i))
        _wait(lambda: g.health()["chunks_out"] == 1)
    finally:
        g.close()


def test_warmup_runs_three_chunks_and_fails_without_output() -> None:
    g, pipe = _gen(FakePipeline(chunk_size=2))
    try:
        g.warmup()
        assert len(pipe.chunks) >= 3
    finally:
        g.close()

    class Never(FakePipeline):
        def process_chunk(self, frames: np.ndarray) -> np.ndarray | None:
            self.chunks.append(frames)
            return None

    g, _pipe = _gen(Never(chunk_size=2))
    try:
        with pytest.raises(GenerationError, match="warm-up decoded nothing"):
            g.warmup(timeout_s=0.3)
    finally:
        g.close()


def test_sink_refresh_when_the_scene_leaves_the_first_frames() -> None:
    g, pipe = _gen(FakePipeline(chunk_size=2), refresh_changed=0.5, refresh_min_s=0.0)
    try:
        dark, bright = np.zeros((8, 8, 3), np.uint8), np.full((8, 8, 3), 220, np.uint8)
        for i in range(3):  # first chunk = sink
            g.generate(_req(dark, i))
        _wait(lambda: g.health()["chunks_out"] == 1)
        shown = g.generate(_req(bright, 3)).image
        for i in range(4, 12):  # 4 chunks of a different scene
            shown = g.generate(_req(bright, i)).image
            time.sleep(0.02)
        _wait(lambda: g.health()["sink_refreshes"] == 1)
        _wait(lambda: len(pipe.prompts) == 2)  # re-prepared
        assert g.generate(_req(bright, 12)).image.shape == shown.shape
    finally:
        g.close()


def test_no_sink_refresh_for_a_steady_scene() -> None:
    g, pipe = _gen(FakePipeline(chunk_size=2), refresh_changed=0.25, refresh_min_s=0.0)
    src = np.full((8, 8, 3), 120, np.uint8)
    try:
        for i in range(12):
            g.generate(_req(src, i))
            time.sleep(0.01)
        _wait(lambda: g.health()["chunks_in"] >= 4)
        assert g.health()["sink_refreshes"] == 0 and len(pipe.prompts) == 1
    finally:
        g.close()


def test_warmup_reprepares_so_black_frames_are_not_the_sink() -> None:
    g, pipe = _gen(FakePipeline(chunk_size=2))
    try:
        g.warmup()
        _wait(lambda: len(pipe.prompts) == 2)
        assert g.health()["queued"] == 0 and g.health()["buffered"] == 0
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


def test_gpu_thread_is_woken_by_a_full_buffer() -> None:
    """T-92: generate() wakes the GPU thread once a chunk is ready (no 3 ms polling)."""
    import threading

    g, pipe = _gen(FakePipeline(chunk_size=2))
    sets: list[int] = []

    class Spy(threading.Event):
        def set(self) -> None:
            sets.append(len(pipe.chunks))
            super().set()

    g._wake = Spy()
    src = np.full((8, 8, 3), 200, np.uint8)
    try:
        g.generate(_req(src, 0))
        g.generate(_req(src, 1))
        assert sets == []  # 2 of 3 frames: nothing to do yet
        g.generate(_req(src, 2))
        assert sets == [0]
        _wait(lambda: len(pipe.chunks) == 1)
    finally:
        g.close()


def test_v2_size_must_be_a_multiple_of_16() -> None:
    from avb.gen.streamdiffusion_v2 import _check_v2_size

    _check_v2_size(672, 384)
    with pytest.raises(GenerationError, match="multiples of 16.*try 512x896"):
        _check_v2_size(520, 900)


def test_exposure_shift_is_not_a_new_scene() -> None:
    """T-93: a moderate global brightness change (auto exposure) does not refresh."""
    from avb.gen.streamdiffusion_v2 import _changed

    rng = np.random.default_rng(0)
    scene = rng.uniform(40, 200, (18, 32)).astype(np.float32)
    assert _changed(scene + 30.0, scene) == 0.0
    assert _changed(np.full((18, 32), 220, np.float32), np.zeros((18, 32), np.float32)) == 1.0
    other = rng.uniform(40, 200, (18, 32)).astype(np.float32)
    assert _changed(other, scene) > 0.5


def test_sink_refresh_keeps_the_chunk_that_triggered_it() -> None:
    """T-93: the decode that triggers the refresh is still shown (no freeze on the old one)."""

    class Counting(FakePipeline):
        def process_chunk(self, frames: np.ndarray) -> np.ndarray | None:
            self.chunks.append(frames.copy())
            return np.stack([np.full(frames.shape[1:], len(self.chunks), np.uint8)] * 2)

    g, pipe = _gen(Counting(chunk_size=2), refresh_changed=0.5, refresh_min_s=0.0)
    try:
        dark, bright = np.zeros((8, 8, 3), np.uint8), np.full((8, 8, 3), 220, np.uint8)
        for i in range(3):
            g.generate(_req(dark, i))
        _wait(lambda: g.health()["chunks_out"] == 1)
        for i in range(3, 9):  # 3 chunks of a different scene: the 3rd triggers a refresh
            g.generate(_req(bright, i))
            time.sleep(0.02)
        _wait(lambda: g.health()["sink_refreshes"] == 1)
        assert g.generate(_req(bright, 9)).image.mean() == 4  # the triggering chunk's decode
        assert "last_sink_refresh_s_ago" in g.health()
    finally:
        g.close()


@pytest.mark.parametrize("pace", [False, True])
def test_pace_spreads_a_chunk_over_the_chunk_interval(pace: bool) -> None:
    """T-94: paced, a chunk's frames are not popped on back-to-back calls."""

    class Four(FakePipeline):
        def process_chunk(self, frames: np.ndarray) -> np.ndarray | None:
            self.chunks.append(frames.copy())
            n = len(self.chunks)
            return np.stack([np.full(frames.shape[1:], 10 * n + i, np.uint8) for i in range(4)])

    g, _pipe = _gen(Four(chunk_size=2), pace=pace, fps=4)  # 250 ms per frame at first
    src = np.full((8, 8, 3), 200, np.uint8)
    try:
        for i in range(3):
            g.generate(_req(src, i, fps=4))
        _wait(lambda: g.health()["chunks_out"] == 1)
        shown = [int(g.generate(_req(src, 3 + k, fps=1000)).image.mean()) for k in range(4)]
        if pace:
            assert shown == [10, 10, 10, 10]  # next frame only after the interval
        else:
            assert shown == [10, 11, 12, 13]  # back to back
    finally:
        g.close()


def test_ignored_theme_fields_warn_once(capsys) -> None:
    """T-98: V2 says once that negative_prompt / seed / steps / guidance are not used."""
    g, _pipe = _gen(theme=ThemeParams(prompt="a"))
    try:
        g.load_theme(ThemeParams(prompt="b"))
        time.sleep(0.05)
        out = capsys.readouterr().out
        assert out.count("not used by StreamDiffusionV2") == 1
    finally:
        g.close()


def test_demo_theme_prompts_have_no_negations_or_venue() -> None:
    """T-98: person_on_camera keeps the real background: prompts describe the person only,
    and negations ("no logos") are not used (they can prime the very thing)."""
    from avb.booth.theme import ThemeLibrary

    root = Path(__file__).resolve().parents[1] / "themes"
    lib = ThemeLibrary(root)
    for tid in lib.ids:
        t = lib.get(tid)
        p = t.params.prompt.lower()
        assert " no " not in f" {p} " and "stadium" not in p and "crowd" not in p, tid
