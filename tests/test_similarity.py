"""T-32: similarity filter (runs everywhere), TensorRT cache + warmup (CUDA)."""

from __future__ import annotations

import os
import time
from pathlib import Path

import numpy as np
import pytest

import make_synthetic_fixtures as msf
from avb.config import GenConfig
from avb.core.capture import VideoSource
from avb.core.types import GenRequest
from avb.gen.base import ThemeParams
from avb.gen.factory import create_generator, engine_dir
from avb.gen.passthrough import PassthroughGenerator
from avb.gen.similarity import SimilarityFilteredGenerator


def _noisy_static(n: int, sigma: float = 2.5, seed: int = 0):
    """A static scene seen by a camera: same content + sensor noise every frame."""
    rng = np.random.default_rng(seed)
    base = msf.background(640, 360).astype(np.float32)
    base[120:330, 280:340] = (220, 40, 40)
    for _ in range(n):
        yield np.clip(base + rng.normal(0, sigma, base.shape), 0, 255).astype(np.uint8)


def _req(i: int, img: np.ndarray, control: dict | None = None) -> GenRequest:
    return GenRequest(i, i * 33, img, control or {}, "t", 0)


def test_static_input_skips_over_half() -> None:
    g = SimilarityFilteredGenerator(PassthroughGenerator(), threshold=1.0, max_skip=10)
    results = [g.generate(_req(i, img)) for i, img in enumerate(_noisy_static(120))]
    ratio = sum(r.skipped for r in results) / len(results)
    assert ratio > 0.5, ratio
    assert g.health()["similarity_filter"]["skip_ratio"] == pytest.approx(ratio, abs=1e-3)


def test_moving_people_are_not_skipped(synthetic_dir: Path) -> None:
    g = SimilarityFilteredGenerator(PassthroughGenerator(), threshold=1.0, max_skip=10)
    with VideoSource(synthetic_dir / "crossing.avi") as src:
        results = [g.generate(_req(fid, rgb)) for fid, _, rgb in src]
    walking = results[10:110]  # both people moving through the frame
    assert sum(r.skipped for r in walking) / len(walking) < 0.1


def test_skip_returns_previous_output_and_max_skip_refreshes() -> None:
    inner = PassthroughGenerator()
    g = SimilarityFilteredGenerator(inner, threshold=5.0, max_skip=3)
    img = msf.background(64, 48)
    out = [g.generate(_req(i, img)) for i in range(9)]
    assert [r.skipped for r in out] == [False, True, True, True, False, True, True, True, False]
    assert all(np.array_equal(r.image, out[0].image) for r in out)
    assert [r.frame_id for r in out] == list(range(9))
    assert inner.health()["frames"] == 3


def test_pose_change_prevents_skip() -> None:
    g = SimilarityFilteredGenerator(PassthroughGenerator(), threshold=1.0)
    img = msf.background(64, 64)
    pose_a = np.zeros((64, 64, 3), np.uint8)
    pose_b = pose_a.copy()
    pose_b[10:40, 20:30] = (255, 0, 0)
    assert not g.generate(_req(0, img, {"pose": pose_a})).skipped
    assert g.generate(_req(1, img, {"pose": pose_a})).skipped
    assert not g.generate(_req(2, img, {"pose": pose_b})).skipped


def test_theme_change_forces_fresh_frame() -> None:
    g = SimilarityFilteredGenerator(PassthroughGenerator(), threshold=1.0)
    img = msf.background(64, 64)
    a = g.generate(_req(0, img))
    g.load_theme(ThemeParams(theme_id="b", tint=(0, 0, 255), tint_strength=0.5))
    b = g.generate(_req(1, img))
    assert not b.skipped and not np.array_equal(a.image, b.image)


def test_deterministic() -> None:
    runs = []
    for _ in range(2):
        g = SimilarityFilteredGenerator(PassthroughGenerator())
        runs.append([g.generate(_req(i, x)).skipped for i, x in enumerate(_noisy_static(60))])
    assert runs[0] == runs[1]


def test_engine_dir_per_model_and_size() -> None:
    cfg = GenConfig(base_model="stable-diffusion-v1-5/stable-diffusion-v1-5", width=512, height=896)
    assert engine_dir(cfg) == "models/trt/stable-diffusion-v1-5_stable-diffusion-v1-5_512x896"


def test_factory_wraps_local_not_remote() -> None:
    assert isinstance(create_generator("passthrough", GenConfig()), SimilarityFilteredGenerator)
    remote = create_generator("remote://127.0.0.1:5998", GenConfig())
    assert not isinstance(remote, SimilarityFilteredGenerator)
    remote.close()


# ------------------------------------------------------------------------- CUDA

CUDA_MODEL = os.environ.get("AVB_CUDA_TEST_MODEL", "stable-diffusion-v1-5/stable-diffusion-v1-5")


def _sd(tmp_engines: str):
    from avb.gen.streamdiffusion_backend import SDBackendConfig, StreamDiffusionGenerator

    return StreamDiffusionGenerator(
        SDBackendConfig(model_id=CUDA_MODEL, acceleration="tensorrt", engine_dir=tmp_engines),
        theme=ThemeParams(prompt="a football player, stadium", strength=0.5, steps=2),
    )


@pytest.mark.cuda
@pytest.mark.slow
def test_cuda_trt_engine_cached_and_warm_first_frame(tmp_path: Path) -> None:
    """[CUDA] second start does not rebuild engines; first frame after warmup < 3x mean."""
    engines = str(tmp_path / "trt")
    t0 = time.perf_counter()
    g = _sd(engines)
    first_start = time.perf_counter() - t0
    g.close()
    files = {p: p.stat().st_mtime for p in Path(engines).rglob("*") if p.is_file()}
    assert files, "no engines were built"

    t0 = time.perf_counter()
    g = _sd(engines)
    second_start = time.perf_counter() - t0
    assert {p: p.stat().st_mtime for p in Path(engines).rglob("*") if p.is_file()} == files
    assert second_start < first_start / 2

    g.warmup()
    img = msf.background(512, 512)
    times = [g.generate(_req(i, img)).latency_ms for i in range(30)]
    assert times[0] < 3 * float(np.mean(times[1:]))
    g.close()


@pytest.mark.cuda
@pytest.mark.slow
def test_cuda_static_scene_skip_ratio(tmp_path: Path) -> None:
    """[CUDA] real backend behind the filter: a static scene skips > 50% of frames."""
    g = SimilarityFilteredGenerator(_sd(str(tmp_path / "trt")))
    g.warmup()
    results = [g.generate(_req(i, x)) for i, x in enumerate(_noisy_static(60))]
    assert sum(r.skipped for r in results) / len(results) > 0.5
    g.close()
