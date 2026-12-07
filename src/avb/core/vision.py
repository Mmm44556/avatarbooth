"""Vision: pose, segmentation, person tracking, interaction zone (SPEC 4.2).

The MediaPipe models sit behind three small protocols (:class:`PoseDetector`,
:class:`PersonSegmenter`, :class:`FaceDetector`) so the rest is testable with fakes.
``mediapipe`` itself is imported lazily inside the MediaPipe implementations.

Performance (T-82): the models run on a copy of the frame scaled to ``infer_max_side``
(long side, default 960; MediaPipe's own networks take 256 px inputs, so a 1080p frame
only costs more conversion and mask upsampling), landmarks are normalized and map back
to full-resolution pixels exactly, and the mask is cleaned and smoothed at the small size
and upsampled once at the end. Segmentation runs in its own thread, in parallel with pose
(MediaPipe releases the GIL), so vision latency is the slower of the two, not the sum.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import cv2
import numpy as np

from avb.core.filters import MaskSmoother
from avb.core.gestures import GestureDetector
from avb.core.models import resolve_model
from avb.core.tracking import Detection, PersonTracker
from avb.core.types import Person, VisionResult

NUM_POSE_LANDMARKS = 33
NOSE = 0


@dataclass
class PoseObservation:
    landmarks: np.ndarray  # (33, 2) normalized x, y in [0, 1] (may exceed slightly)
    visibility: np.ndarray  # (33,)


class PoseDetector(Protocol):
    def detect(self, rgb: np.ndarray, timestamp_ms: int) -> list[PoseObservation]: ...
    def close(self) -> None: ...


class PersonSegmenter(Protocol):
    def segment(self, rgb: np.ndarray, timestamp_ms: int) -> tuple[np.ndarray, np.ndarray | None]:
        """Return (person probability (H, W) float32 0..1, class map (H, W) uint8 or None)."""
        ...

    def close(self) -> None: ...


class FaceDetector(Protocol):
    def detect(self, rgb: np.ndarray, timestamp_ms: int) -> list[np.ndarray]:
        """Each face: (478, 2) normalized x, y."""
        ...

    def close(self) -> None: ...


# ------------------------------------------------------------------ MediaPipe impls


class _MonotonicTs:
    """MediaPipe VIDEO mode needs strictly increasing timestamps."""

    def __init__(self) -> None:
        self.last = -1

    def __call__(self, ts: int) -> int:
        ts = max(int(ts), self.last + 1)
        self.last = ts
        return ts


def _mp_image(rgb: np.ndarray) -> Any:
    import mediapipe as mp

    return mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))


class MediaPipePose:
    def __init__(self, model_path: str | Path, num_poses: int = 3, min_conf: float = 0.5) -> None:
        from mediapipe.tasks.python import vision
        from mediapipe.tasks.python.core.base_options import BaseOptions

        self._task = vision.PoseLandmarker.create_from_options(
            vision.PoseLandmarkerOptions(
                base_options=BaseOptions(model_asset_path=str(model_path)),
                running_mode=vision.RunningMode.VIDEO,
                num_poses=num_poses,
                min_pose_detection_confidence=min_conf,
                min_pose_presence_confidence=min_conf,
                min_tracking_confidence=min_conf,
            )
        )
        self._ts = _MonotonicTs()

    def detect(self, rgb: np.ndarray, timestamp_ms: int) -> list[PoseObservation]:
        res = self._task.detect_for_video(_mp_image(rgb), self._ts(timestamp_ms))
        out = []
        for lms in res.pose_landmarks:
            xy = np.array([[lm.x, lm.y] for lm in lms], np.float32)
            vis = np.array([lm.visibility or 0.0 for lm in lms], np.float32)
            out.append(PoseObservation(xy, vis))
        return out

    def close(self) -> None:
        self._task.close()


class MediaPipeSegmenter:
    """Selfie multiclass (person = 1 - background) or binary selfie segmenter."""

    def __init__(self, model_path: str | Path, category_mask: bool = True) -> None:
        """``category_mask=False``: no multiclass map (``seg_classes`` None), for callers
        that only use the person probability (the booth, T-91)."""
        from mediapipe.tasks.python import vision
        from mediapipe.tasks.python.core.base_options import BaseOptions

        self._task = vision.ImageSegmenter.create_from_options(
            vision.ImageSegmenterOptions(
                base_options=BaseOptions(model_asset_path=str(model_path)),
                running_mode=vision.RunningMode.VIDEO,
                output_confidence_masks=True,
                output_category_mask=category_mask,
            )
        )
        self._ts = _MonotonicTs()

    def segment(self, rgb: np.ndarray, timestamp_ms: int) -> tuple[np.ndarray, np.ndarray | None]:
        res = self._task.segment_for_video(_mp_image(rgb), self._ts(timestamp_ms))
        masks = res.confidence_masks
        if len(masks) == 1:  # binary model: the single mask is the person
            return masks[0].numpy_view()[..., 0].astype(np.float32), None
        prob = 1.0 - masks[0].numpy_view()[..., 0].astype(np.float32)
        classes = res.category_mask.numpy_view()[..., 0].copy() if res.category_mask else None
        return prob, classes

    def close(self) -> None:
        self._task.close()


class MediaPipeFace:
    def __init__(self, model_path: str | Path, num_faces: int = 3) -> None:
        from mediapipe.tasks.python import vision
        from mediapipe.tasks.python.core.base_options import BaseOptions

        self._task = vision.FaceLandmarker.create_from_options(
            vision.FaceLandmarkerOptions(
                base_options=BaseOptions(model_asset_path=str(model_path)),
                running_mode=vision.RunningMode.VIDEO,
                num_faces=num_faces,
            )
        )
        self._ts = _MonotonicTs()

    def detect(self, rgb: np.ndarray, timestamp_ms: int) -> list[np.ndarray]:
        res = self._task.detect_for_video(_mp_image(rgb), self._ts(timestamp_ms))
        return [np.array([[lm.x, lm.y] for lm in f], np.float32) for f in res.face_landmarks]

    def close(self) -> None:
        self._task.close()


# --------------------------------------------------------------------------- Vision


def bbox_from_landmarks(
    xy: np.ndarray, visibility: np.ndarray, width: int, height: int, min_vis: float = 0.5
) -> np.ndarray:
    """Person box (pixels, float) from pose landmarks, padded to cover head and limbs."""
    pts = xy[visibility >= min_vis]
    if len(pts) < 2:
        pts = xy
    x0, y0 = pts.min(axis=0)
    x1, y1 = pts.max(axis=0)
    w, h = max(x1 - x0, 1.0), max(y1 - y0, 1.0)
    # landmarks stop at the eyes/ears: extend more upward (hair, hats) than downward
    box = np.array([x0 - 0.15 * w, y0 - 0.25 * h, x1 + 0.15 * w, y1 + 0.05 * h])
    return np.clip(box, [0, 0, 0, 0], [width, height, width, height])


def in_zone(bbox: np.ndarray, zone: tuple[float, float, float, float], w: int, h: int) -> bool:
    cx, cy = (bbox[0] + bbox[2]) / 2 / w, (bbox[1] + bbox[3]) / 2 / h
    return zone[0] <= cx <= zone[2] and zone[1] <= cy <= zone[3]


class Vision:
    def __init__(
        self,
        pose: PoseDetector,
        segmenter: PersonSegmenter | None,
        face: FaceDetector | None = None,
        *,
        enter_frames: int = 5,
        exit_frames: int = 30,
        interaction_zone: tuple[float, float, float, float] = (0.0, 0.0, 1.0, 1.0),
        mask_ema: float = 0.6,
        gestures: GestureDetector | None = None,
        infer_max_side: int = 960,
        parallel: bool = True,
    ) -> None:
        self.pose, self.segmenter, self.face = pose, segmenter, face
        self.gestures = gestures
        self.zone = interaction_zone
        self.tracker = PersonTracker(enter_frames=enter_frames, exit_frames=exit_frames)
        self.smoother = MaskSmoother(alpha=mask_ema)
        self.infer_max_side = infer_max_side  # 0 = run the models at full resolution
        self._pool = (
            ThreadPoolExecutor(1, thread_name_prefix="avb-seg")
            if parallel and segmenter is not None
            else None
        )
        self._zone_mask: np.ndarray | None = None
        self._segment_enabled = True
        self._ones: np.ndarray | None = None

    @classmethod
    def from_config(
        cls,
        vision_cfg: Any,
        models_dir: str | Path = "models",
        gesture_cfg: Any = None,
        *,
        segment: bool = True,
        infer_max_side: int | None = None,
        seg_classes: bool = True,
    ) -> Vision:
        """Build with MediaPipe models from :class:`avb.config.VisionConfig` (and, if given,
        a :class:`avb.config.GestureConfig` to enable gesture detection).

        ``segment=False`` skips the selfie model (V2 restyle path: presence from pose only).
        """
        pose = MediaPipePose(
            resolve_model(vision_cfg.pose_model, models_dir), num_poses=vision_cfg.num_poses
        )
        seg = (
            MediaPipeSegmenter(resolve_model(vision_cfg.seg_model, models_dir), seg_classes)
            if segment
            else None
        )
        face = (
            MediaPipeFace(resolve_model(vision_cfg.face_model, models_dir), vision_cfg.num_poses)
            if vision_cfg.face_landmarks
            else None
        )
        side = vision_cfg.infer_max_side if infer_max_side is None else infer_max_side
        return cls(
            pose,
            seg,
            face,
            enter_frames=vision_cfg.enter_frames,
            exit_frames=vision_cfg.exit_frames,
            interaction_zone=tuple(vision_cfg.interaction_zone),
            mask_ema=vision_cfg.mask_ema,
            gestures=GestureDetector.from_config(gesture_cfg) if gesture_cfg else None,
            infer_max_side=side,
        )

    @property
    def segment_enabled(self) -> bool:
        return self._segment_enabled

    @segment_enabled.setter
    def segment_enabled(self, on: bool) -> None:
        """Pause segmentation while nobody is around (T-91); the mask EMA restarts when it
        resumes, so an empty room's mask history never bleeds into a person."""
        if on and not self._segment_enabled:
            self.smoother.reset()
        self._segment_enabled = bool(on)

    def _small(self, rgb: np.ndarray) -> np.ndarray:
        h, w = rgb.shape[:2]
        m = self.infer_max_side
        if not m or max(h, w) <= m:
            return rgb
        s = m / max(h, w)
        return cv2.resize(rgb, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)

    def _zone(self, h: int, w: int) -> np.ndarray | None:
        x0, y0, x1, y1 = self.zone
        if (x0, y0, x1, y1) == (0.0, 0.0, 1.0, 1.0):
            return None
        if self._zone_mask is None or self._zone_mask.shape != (h, w):
            z = np.zeros((h, w), np.float32)
            z[int(y0 * h) : int(np.ceil(y1 * h)), int(x0 * w) : int(np.ceil(x1 * w))] = 1
            self._zone_mask = z
        return self._zone_mask

    def process(self, frame_id: int, timestamp_ms: int, rgb: np.ndarray) -> VisionResult:
        h, w = rgb.shape[:2]
        scale = np.array([w, h], np.float32)
        small = self._small(rgb)
        segment = self.segmenter is not None and self._segment_enabled
        seg = (
            self._pool.submit(self.segmenter.segment, small, timestamp_ms)  # type: ignore[union-attr]
            if self._pool is not None and segment
            else None
        )

        dets = []
        observed = self.pose.detect(small, timestamp_ms)
        for obs in observed:
            xy = obs.landmarks * scale  # normalized: exact at any inference size
            box = bbox_from_landmarks(xy, obs.visibility, w, h)
            if in_zone(box, self.zone, w, h):
                dets.append(Detection(box, (xy, obs.visibility)))
        tracks = self.tracker.update(dets)

        faces = []
        if self.face is not None:
            faces = [f * scale for f in self.face.detect(small, timestamp_ms)]

        persons = []
        for tr in tracks:
            xy, vis = tr.data
            b = np.round(np.clip(tr.bbox, [0, 0, 0, 0], [w, h, w, h])).astype(int)
            persons.append(
                Person(
                    track_id=int(tr.track_id or 0),
                    bbox=(int(b[0]), int(b[1]), int(b[2]), int(b[3])),
                    landmarks_xy=xy,
                    visibility=vis,
                    face_landmarks_xy=None,
                    missed_frames=tr.misses,
                )
            )
        _assign_faces(persons, faces)

        if not segment:
            if self._ones is None or self._ones.shape != (h, w):
                self._ones = np.ones((h, w), np.float32)
                self._ones.setflags(write=False)
            mask = self._ones
            classes = None
        else:
            assert self.segmenter is not None
            prob, classes = (
                seg.result() if seg is not None else self.segmenter.segment(small, timestamp_ms)
            )
            mask = self.smoother(prob)  # cleaned and smoothed at the inference size
            if mask.shape != (h, w):
                mask = cv2.resize(mask, (w, h), interpolation=cv2.INTER_LINEAR)
                if classes is not None:
                    classes = cv2.resize(classes, (w, h), interpolation=cv2.INTER_NEAREST)
        zone = self._zone(h, w)
        if zone is not None:
            mask = mask * zone
        events = self.gestures.update(persons, timestamp_ms) if self.gestures else []
        return VisionResult(
            frame_id, timestamp_ms, persons, mask, classes, events, detections=len(observed)
        )

    def close(self) -> None:
        if self._pool is not None:
            self._pool.shutdown(wait=True)
        for m in (self.pose, self.segmenter, self.face):
            if m is not None:
                m.close()


def _assign_faces(persons: list[Person], faces: list[np.ndarray]) -> None:
    """Give each face to the person whose nose is closest to the face centroid (in bbox)."""
    free = list(range(len(faces)))
    for p in persons:
        if p.missed_frames or not free:
            continue
        nose = p.landmarks_xy[NOSE]
        x0, y0, x1, y1 = p.bbox
        best, best_d = None, float("inf")
        for i in free:
            c = faces[i].mean(axis=0)
            if x0 <= c[0] <= x1 and y0 <= c[1] <= y1:
                d = float(np.hypot(*(c - nose)))
                if d < best_d:
                    best, best_d = i, d
        if best is not None:
            p.face_landmarks_xy = faces[best]
            free.remove(best)
