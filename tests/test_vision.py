"""T-12: Vision orchestration with fake detectors, plus MediaPipe smoke tests."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from avb.config import VisionConfig
from avb.core.models import ModelNotAvailable, resolve_model
from avb.core.vision import PoseObservation, Vision, bbox_from_landmarks, in_zone

ROOT = Path(__file__).resolve().parents[1]
W, H = 320, 240


def _pose_at(cx: float) -> PoseObservation:
    """A crude standing figure centered at normalized x = cx."""
    rng = np.random.default_rng(0)
    xs = cx + rng.uniform(-0.05, 0.05, 33)
    ys = np.linspace(0.2, 0.9, 33)
    return PoseObservation(np.stack([xs, ys], 1).astype(np.float32), np.ones(33, np.float32))


class FakePose:
    def __init__(self, script: list[list[PoseObservation]]) -> None:
        self.script, self.i, self.closed = script, 0, False

    def detect(self, rgb, ts):
        out = self.script[min(self.i, len(self.script) - 1)]
        self.i += 1
        return out

    def close(self):
        self.closed = True


class FakeSeg:
    closed = False

    def segment(self, rgb, ts):
        m = np.zeros(rgb.shape[:2], np.float32)
        m[50:200, 100:200] = 1.0
        return m, None

    def close(self):
        self.closed = True


class FakeFace:
    def detect(self, rgb, ts):
        face = np.full((478, 2), 0.0, np.float32)
        face[:] = (0.3, 0.25)
        return [face]

    def close(self):
        pass


def _frame() -> np.ndarray:
    return np.zeros((H, W, 3), np.uint8)


def test_bbox_from_landmarks_padded_and_clipped() -> None:
    xy = np.array([[100, 50], [140, 200]], np.float32)
    box = bbox_from_landmarks(xy, np.ones(2), W, H)
    assert box[0] < 100 and box[1] < 50 and box[2] > 140 and box[3] > 200
    edge = bbox_from_landmarks(np.array([[0, 0], [10, 10]], np.float32), np.ones(2), W, H)
    assert edge[0] == 0 and edge[1] == 0


def test_vision_tracks_with_hysteresis_and_mask() -> None:
    pose = FakePose([[_pose_at(0.3), _pose_at(0.7)]] * 10)
    v = Vision(pose, FakeSeg(), FakeFace(), enter_frames=3, exit_frames=5)
    results = [v.process(i, i * 33, _frame()) for i in range(4)]
    assert [len(r.persons) for r in results] == [0, 0, 2, 2]
    r = results[-1]
    assert [p.track_id for p in r.persons] == [1, 2]
    p = r.persons[0]
    assert p.landmarks_xy.shape == (33, 2) and p.landmarks_xy[:, 0].mean() == pytest.approx(
        0.3 * W, abs=3
    )
    assert p.face_landmarks_xy is not None and r.persons[1].face_landmarks_xy is None
    assert r.person_mask.shape == (H, W) and r.person_mask.dtype == np.float32
    assert r.person_mask[100, 150] == pytest.approx(1.0)
    v.close()
    assert pose.closed


def test_vision_without_segmenter_uses_full_mask() -> None:
    pose = FakePose([[_pose_at(0.5)]] * 3)
    v = Vision(pose, None, enter_frames=1, parallel=False)
    r = v.process(0, 0, _frame())
    assert r.person_mask.shape == (H, W) and r.person_mask.min() == pytest.approx(1.0)
    v.close()
    assert pose.closed


def test_interaction_zone_filters_people_and_mask() -> None:
    pose = FakePose([[_pose_at(0.15), _pose_at(0.6)]] * 5)
    v = Vision(pose, FakeSeg(), enter_frames=1, interaction_zone=(0.4, 0.0, 1.0, 1.0))
    r = v.process(0, 0, _frame())
    assert len(r.persons) == 1 and r.persons[0].bbox[0] > 0.4 * W * 0.8
    assert r.person_mask[:, : int(0.4 * W)].max() == 0.0
    assert in_zone(np.array([200, 0, 220, 100.0]), (0.4, 0, 1, 1), W, H)


def test_resolve_model_errors(tmp_path: Path) -> None:
    with pytest.raises(ModelNotAvailable, match="manifest not found"):
        resolve_model("x", tmp_path)
    (tmp_path / "manifest.toml").write_text('[[model]]\nid = "a"\nfile = "a.task"\n')
    with pytest.raises(ModelNotAvailable, match="fetch_models"):
        resolve_model("a", tmp_path)
    with pytest.raises(ModelNotAvailable, match="not listed"):
        resolve_model("b", tmp_path)


def _models_or_skip() -> None:
    cfg = VisionConfig()
    try:
        for mid in (cfg.pose_model, cfg.seg_model):
            resolve_model(mid, ROOT / "models")
    except ModelNotAvailable as e:
        pytest.skip(f"{e} (run: make models)")


@pytest.mark.slow
def test_mediapipe_runs_on_synthetic_video(synthetic_dir: Path) -> None:
    """Real MediaPipe inference end to end (geometric figures: no poses expected)."""
    from avb.core.capture import VideoSource

    _models_or_skip()
    v = Vision.from_config(VisionConfig(face_landmarks=True), ROOT / "models")
    try:
        with VideoSource(synthetic_dir / "crossing.avi") as src:
            for fid, ts, rgb in src:
                r = v.process(fid, ts, rgb)
                assert r.person_mask.shape == rgb.shape[:2]
                assert r.seg_classes is not None and r.seg_classes.shape == rgb.shape[:2]
                if fid >= 20:
                    break
    finally:
        v.close()


REAL = sorted((ROOT / "fixtures" / "real").glob("*.mp4")) if (ROOT / "fixtures").exists() else []


@pytest.mark.slow
@pytest.mark.skipif(not REAL, reason="[HUMAN] no real fixtures in fixtures/real/ (T-14)")
@pytest.mark.parametrize("video", REAL, ids=[p.name for p in REAL])
def test_mediapipe_on_real_fixture(video: Path) -> None:
    from avb.core.capture import VideoSource

    _models_or_skip()
    v = Vision.from_config(VisionConfig(face_landmarks=True), ROOT / "models")
    seen = 0
    try:
        with VideoSource(video) as src:
            for fid, ts, rgb in src:
                seen = max(seen, len(v.process(fid, ts, rgb).persons))
    finally:
        v.close()
    assert seen >= 1


def test_vision_emits_gestures() -> None:
    from avb.core.gestures import GestureDetector, RaiseHand

    pose = _pose_at(0.5)
    pose.landmarks[16] = (0.52, 0.05)  # right wrist above the nose (y=0.2)
    v = Vision(FakePose([[pose]] * 40), FakeSeg(), enter_frames=1, gestures=GestureDetector())
    events = [e for i in range(40) for e in v.process(i, i * 33, _frame()).gestures]
    assert len(events) == 1 and isinstance(events[0], RaiseHand) and events[0].side == "right"
