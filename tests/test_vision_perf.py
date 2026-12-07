"""T-82: vision on a downscaled frame, segmentation in parallel with pose."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from avb.config import VisionConfig
from avb.core.vision import PoseObservation, Vision

ROOT = Path(__file__).resolve().parents[1]
W, H = 1920, 1080


class RecPose:
    def __init__(self) -> None:
        self.shapes: list[tuple[int, ...]] = []

    def detect(self, rgb, ts):
        self.shapes.append(rgb.shape)
        xs = np.linspace(0.40, 0.60, 33)
        ys = np.linspace(0.15, 0.90, 33)
        return [PoseObservation(np.stack([xs, ys], 1).astype(np.float32), np.ones(33, np.float32))]

    def close(self):
        pass


class EllipseSeg:
    """Soft person blob in normalized coordinates (resolution independent)."""

    def __init__(self) -> None:
        self.shapes: list[tuple[int, ...]] = []
        self.threads: set[str] = set()

    def segment(self, rgb, ts):
        import threading

        self.shapes.append(rgb.shape)
        self.threads.add(threading.current_thread().name)
        h, w = rgb.shape[:2]
        m = np.zeros((h, w), np.float32)
        cv2.ellipse(m, (w // 2, int(h * 0.55)), (int(w * 0.1), int(h * 0.4)), 0, 0, 360, 1.0, -1)
        return cv2.GaussianBlur(m, (0, 0), max(1.0, w / 400)), np.zeros((h, w), np.uint8)

    def close(self):
        pass


def _iou(a: np.ndarray, b: np.ndarray) -> float:
    a, b = a > 0.5, b > 0.5
    return float((a & b).sum() / max((a | b).sum(), 1))


def _run(max_side: int, parallel: bool = True, frames: int = 6):
    pose, seg = RecPose(), EllipseSeg()
    v = Vision(pose, seg, enter_frames=1, infer_max_side=max_side, parallel=parallel)
    rgb = np.zeros((H, W, 3), np.uint8)
    r = None
    for i in range(frames):
        r = v.process(i, i * 33, rgb)
    v.close()
    return r, pose, seg


def test_models_see_the_downscaled_frame_outputs_are_full_resolution() -> None:
    r, pose, seg = _run(960)
    assert pose.shapes[0] == (540, 960, 3) and seg.shapes[0] == (540, 960, 3)
    assert r.person_mask.shape == (H, W) and r.person_mask.dtype == np.float32
    assert r.seg_classes is not None and r.seg_classes.shape == (H, W)
    full, _, _ = _run(0)
    # landmarks: same normalized output -> < 2 px apart in full-resolution pixels
    err = np.abs(r.persons[0].landmarks_xy - full.persons[0].landmarks_xy).max()
    assert err < 2.0
    assert r.persons[0].bbox == full.persons[0].bbox
    assert _iou(r.person_mask, full.person_mask) >= 0.97


def test_small_frames_are_not_resized() -> None:
    pose, seg = RecPose(), EllipseSeg()
    v = Vision(pose, seg, infer_max_side=960)
    v.process(0, 0, np.zeros((360, 640, 3), np.uint8))
    v.close()
    assert pose.shapes == [(360, 640, 3)] and seg.shapes == [(360, 640, 3)]


def test_segmentation_runs_on_its_own_thread() -> None:
    _, _, seg = _run(960, parallel=True, frames=2)
    assert all(t.startswith("avb-seg") for t in seg.threads)
    _, _, seg = _run(960, parallel=False, frames=2)
    assert not any(t.startswith("avb-seg") for t in seg.threads)


def test_zone_is_applied_at_full_resolution() -> None:
    v = Vision(RecPose(), EllipseSeg(), interaction_zone=(0.5, 0.0, 1.0, 1.0))
    r = v.process(0, 0, np.zeros((H, W, 3), np.uint8))
    v.close()
    assert r.person_mask[:, : W // 2].max() == 0.0 and r.person_mask[:, W // 2 :].max() > 0.5


def _models_or_skip() -> None:
    from avb.core.models import ModelNotAvailable, resolve_model

    try:
        resolve_model("mp-pose-full", ROOT / "models")
        resolve_model("mp-selfie-multiclass", ROOT / "models")
    except ModelNotAvailable:
        pytest.skip("MediaPipe models not downloaded (tools/fetch_models.py)")


def _compare_real(frames: list[np.ndarray]) -> tuple[list[float], list[float]]:
    """Full-resolution vs downscaled inference on the same frames."""
    vf = Vision.from_config(VisionConfig(infer_max_side=0, enter_frames=1), ROOT / "models")
    vs = Vision.from_config(VisionConfig(enter_frames=1), ROOT / "models")
    errs, ious = [], []
    try:
        for i, rgb in enumerate(frames):
            a, b = vf.process(i, i * 33, rgb), vs.process(i, i * 33, rgb)
            if a.person_mask.max() > 0.5 or b.person_mask.max() > 0.5:
                ious.append(_iou(a.person_mask, b.person_mask))
            for pa in a.persons:
                pb = min(
                    b.persons,
                    key=lambda p: np.abs(np.subtract(p.bbox, pa.bbox)).sum(),
                    default=None,
                )
                if pb is not None:
                    good = (pa.visibility > 0.8) & (pb.visibility > 0.8)
                    if good.any():
                        errs.append(
                            float(np.median(np.abs(pa.landmarks_xy - pb.landmarks_xy)[good]))
                        )
    finally:
        vf.close()
        vs.close()
    return errs, ious


@pytest.mark.slow
def test_real_mediapipe_soft_mask_agrees_with_full_resolution(synthetic_dir: Path) -> None:
    """Real MediaPipe, raw segmenter output at 1080p vs the downscaled path.

    The geometric figures are not people to the network: it only marks small fragments
    with borderline probabilities, so a thresholded IoU is meaningless here (it flips on
    0.5 +- noise). The soft masks are compared instead; IoU >= 0.97 is checked on real
    recordings ([HUMAN], test below) and with resolution-independent fakes (above).
    """
    from avb.core.capture import VideoSource
    from avb.core.models import resolve_model
    from avb.core.vision import MediaPipeSegmenter

    _models_or_skip()
    with VideoSource(synthetic_dir / "crossing.avi") as src:
        frames = [cv2.resize(rgb, (W, H)) for fid, _, rgb in src if fid % 10 == 0]
    path = resolve_model("mp-selfie-multiclass", ROOT / "models")
    full, small = MediaPipeSegmenter(path), MediaPipeSegmenter(path)
    v = Vision(RecPose(), EllipseSeg())  # only for its downscaling rule
    try:
        for i, rgb in enumerate(frames):
            pa, _ = full.segment(rgb, i * 33)
            pb, _ = small.segment(v._small(rgb), i * 33)
            pb = cv2.resize(pb, (W, H), interpolation=cv2.INTER_LINEAR)
            assert float(np.abs(pa - pb).mean()) < 0.01, i
    finally:
        full.close()
        small.close()
        v.close()


REAL = sorted((ROOT / "fixtures" / "real").glob("*.mp4")) if (ROOT / "fixtures").exists() else []


@pytest.mark.slow
@pytest.mark.skipif(not REAL, reason="[HUMAN] no real fixtures in fixtures/real/ (T-14)")
def test_real_fixture_landmarks_and_mask_match_full_resolution() -> None:
    from avb.core.capture import VideoSource

    _models_or_skip()
    frames = []
    for video in REAL:
        with VideoSource(video) as src:
            frames += [rgb for fid, _, rgb in src if fid % 15 == 0]
    errs, ious = _compare_real(frames)
    assert errs and float(np.median(errs)) < 2.0, errs
    assert ious and float(np.mean(ious)) >= 0.97


@pytest.mark.slow
def test_mac_passthrough_pipeline_30fps_with_1080p_camera(
    tmp_path: Path, synthetic_dir: Path
) -> None:
    import bench

    r = bench.bench_pipeline(
        "passthrough",
        frames=300,
        camera=(W, H),
        video=synthetic_dir / "crossing.avi",
        out_dir=tmp_path,
    )
    assert r["output_fps"] >= 29.5, bench.pipeline_markdown(r)


@pytest.mark.parametrize("parallel", [True, False])
def test_segmentation_can_pause_while_nobody_is_there(parallel: bool) -> None:
    """T-91: paused -> the segmenter is not run, the mask is all ones; resuming restarts
    the mask EMA (no history from before the pause)."""
    pose, seg = RecPose(), EllipseSeg()
    v = Vision(pose, seg, enter_frames=1, infer_max_side=480, parallel=parallel)
    rgb = np.zeros((270, 480, 3), np.uint8)
    try:
        v.process(0, 0, rgb)
        v.segment_enabled = False
        r = v.process(1, 33, rgb)
        assert len(seg.shapes) == 1 and r.person_mask.min() == 1.0
        assert r.seg_classes is None
        v.segment_enabled = True
        assert v.smoother._state is None
        r = v.process(2, 66, rgb)
        assert len(seg.shapes) == 2 and r.person_mask.min() < 0.5
    finally:
        v.close()
