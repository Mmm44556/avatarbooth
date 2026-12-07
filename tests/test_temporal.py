"""T-42: optical-flow temporal blending; flicker / warp_error / ghosting."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

import make_synthetic_fixtures as msf
from avb.booth.metrics import flicker, ghost_extent, warp_error
from avb.booth.temporal import FlowEstimator, TemporalStabilizer, warp
from avb.core.capture import VideoSource
from avb.core.types import GenRequest
from avb.gen.passthrough import PassthroughGenerator


def _flickery(clean: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Simulated per-frame diffusion flicker: pixel noise + a global color shift."""
    noise = rng.normal(0, 8, clean.shape) + rng.normal(0, 4, (1, 1, 3))
    return np.clip(clean.astype(np.float32) + noise, 0, 255).astype(np.uint8)


def _run(synthetic_dir: Path, name: str, n: int = 90):
    fx = msf.load_fixture(name, synthetic_dir)
    gen = PassthroughGenerator()
    stab = TemporalStabilizer()
    rng = np.random.default_rng(0)
    cams, cleans, raws, outs = [], [], [], []
    with VideoSource(fx.video) as src:
        for fid, ts, cam in src:
            if fid >= n:
                break
            clean = gen.generate(GenRequest(fid, ts, cam, {}, "t", 0)).image
            raw = _flickery(clean, rng)
            cams.append(cam)
            cleans.append(clean)
            raws.append(raw)
            outs.append(stab(raw, cam))
    return fx, cams, cleans, raws, outs


@pytest.mark.parametrize("name", ["crossing", "approach"])
def test_flicker_reduced_by_half_without_ghosting(synthetic_dir: Path, name: str) -> None:
    fx, cams, cleans, raws, outs = _run(synthetic_dir, name)
    f_raw, f_out, ghosts = [], [], []
    for t in range(10, len(cams)):  # after the blend has settled
        f_raw.append(flicker(raws[t - 1], raws[t], cams[t - 1], cams[t]))
        f_out.append(flicker(outs[t - 1], outs[t], cams[t - 1], cams[t]))
        trail = [fx.person_mask(k) for k in range(t - 5, t)]  # where people were
        ghosts.append(ghost_extent(outs[t], cleans[t], fx.person_mask(t), trail))
    reduction = 1 - np.nanmean(f_out) / np.nanmean(f_raw)
    assert reduction >= 0.5, (reduction, np.nanmean(f_raw), np.nanmean(f_out))
    assert max(ghosts) < 3.0, max(ghosts)


def test_warp_error_improves(synthetic_dir: Path) -> None:
    fx, cams, _, raws, outs = _run(synthetic_dir, "crossing", 60)
    e_raw = np.mean(
        [
            warp_error(
                raws[t - 1], raws[t], cams[t - 1], cams[t], fx.person_mask(t).astype(np.float32)
            )
            for t in range(10, 60)
        ]
    )
    e_out = np.mean(
        [
            warp_error(
                outs[t - 1], outs[t], cams[t - 1], cams[t], fx.person_mask(t).astype(np.float32)
            )
            for t in range(10, 60)
        ]
    )
    assert e_out < e_raw


def test_ghost_metric_detects_a_trail() -> None:
    """A naive blend (no flow, fixed alpha) leaves a measurable trail; the metric sees it."""
    h, w = 60, 200
    clean = [np.zeros((h, w, 3), np.uint8) for _ in range(6)]
    masks = []
    for t in range(6):
        m = np.zeros((h, w), bool)
        m[20:40, 40 + 10 * t : 60 + 10 * t] = True
        clean[t][m] = 255
        masks.append(m)
    naive = clean[0].astype(np.float32)
    for t in range(1, 6):
        naive = 0.3 * clean[t] + 0.7 * naive
    g = ghost_extent(naive.astype(np.uint8), clean[5], masks[5], masks[:5])
    assert g >= 20  # trail reaches back over several frames of motion
    assert ghost_extent(clean[5], clean[5], masks[5], masks[:5]) == 0.0


def test_static_scene_is_averaged_and_motion_takes_fresh_frame() -> None:
    rng = np.random.default_rng(1)
    cam = msf.background(320, 180)
    stab = TemporalStabilizer(alpha_static=0.25)
    out = None
    for _ in range(30):
        out = stab(_flickery(cam, rng), cam)
    assert np.abs(out.astype(float) - cam).std() < 5  # noise std 8.9 -> averaged
    assert stab.last_alpha is not None and stab.last_alpha.mean() < 0.35
    moved = np.roll(cam, 20, axis=1)
    moved[:, :20] = 0
    stab(moved, moved)
    assert stab.last_alpha[:, :20].min() > 0.9  # revealed region: fresh generation


def test_disabled_stabilizer_returns_generation() -> None:
    stab = TemporalStabilizer(enabled=False)
    cam = np.full((16, 16, 3), 10, np.uint8)
    gen = np.full((16, 16, 3), 200, np.uint8)
    assert np.array_equal(stab(gen, cam), gen)
    assert np.array_equal(stab(gen, cam), gen)


def test_first_frame_reset_and_shape_checks() -> None:
    stab = TemporalStabilizer()
    a = np.full((64, 64, 3), 100, np.uint8)
    assert np.array_equal(stab(a, a), a)
    b = np.full((64, 64, 3), 200, np.uint8)
    stab.reset()
    assert np.array_equal(stab(b, a), b)  # no history after reset
    big = np.zeros((32, 48, 3), np.uint8)
    assert np.array_equal(stab(big, big), big)  # size change -> restart, no exception
    with pytest.raises(ValueError):
        stab(a, big)
    with pytest.raises(ValueError):
        TemporalStabilizer(alpha_static=0)


def test_flow_and_warp_align_a_shift() -> None:
    img = msf.background(256, 144)
    img[40:100, 60:120] = (220, 40, 40)
    shifted = np.roll(img, 4, axis=1)
    flow = FlowEstimator(scale=1.0).backward(shifted, img)
    assert np.median(flow[50:90, 70:110, 0]) == pytest.approx(-4, abs=0.5)
    back = warp(img, flow)
    assert np.abs(back[45:95, 70:110].astype(int) - shifted[45:95, 70:110]).mean() < 3


@pytest.mark.cuda
@pytest.mark.slow
def test_cuda_real_generation_flicker_reduced_40pct(synthetic_dir: Path) -> None:
    """[CUDA] on real StreamDiffusion output, flicker drops >= 40% vs. unprocessed."""
    import cv2

    from avb.gen.base import ThemeParams
    from avb.gen.streamdiffusion_backend import StreamDiffusionGenerator, approved_config

    g = StreamDiffusionGenerator(
        approved_config(),
        ThemeParams(prompt="football players on a stadium pitch, photo", strength=0.5),
    )
    g.warmup()
    stab = TemporalStabilizer()
    fx = msf.load_fixture("crossing", synthetic_dir)
    cams, raws, outs = [], [], []
    with VideoSource(fx.video) as src:
        for fid, ts, cam in src:
            if fid >= 60:
                break
            cam = cv2.resize(cam, (512, 512))
            raw = g.generate(GenRequest(fid, ts, cam, {}, "t", 0)).image
            cams.append(cam)
            raws.append(raw)
            outs.append(stab(raw, cam))
    g.close()
    f_raw = np.nanmean([flicker(raws[t - 1], raws[t], cams[t - 1], cams[t]) for t in range(5, 60)])
    f_out = np.nanmean([flicker(outs[t - 1], outs[t], cams[t - 1], cams[t]) for t in range(5, 60)])
    assert 1 - f_out / f_raw >= 0.4, (f_raw, f_out)
