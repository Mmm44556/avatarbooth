"""Shared data structures (SPEC 3). Images are (H, W, 3) uint8 RGB unless noted."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

BBox = tuple[int, int, int, int]  # x0, y0, x1, y1 pixels (x1/y1 exclusive)


@dataclass
class Person:
    track_id: int
    bbox: BBox
    landmarks_xy: np.ndarray  # (33, 2) pixels, not mirrored
    visibility: np.ndarray  # (33,)
    face_landmarks_xy: np.ndarray | None = None  # (478, 2) pixels, optional
    # Frames since this person was last detected. > 0 means the tracker is coasting
    # (exit hysteresis): bbox is predicted and landmarks are the last ones seen.
    missed_frames: int = 0


@dataclass
class GestureEvent:
    """Base class for gesture events (concrete events in core/gestures.py, T-13)."""

    track_id: int
    timestamp_ms: int


@dataclass
class VisionResult:
    frame_id: int
    timestamp_ms: int
    persons: list[Person]
    person_mask: np.ndarray  # (H, W) float32 0..1, union of all people
    seg_classes: np.ndarray | None = None  # (h, w) uint8 multiclass segmentation
    gestures: list[GestureEvent] = field(default_factory=list)
    # poses seen anywhere in the frame this time, before the interaction zone and the
    # enter hysteresis: is the scene really empty (T-101)
    detections: int = 0


@dataclass
class GenRequest:
    frame_id: int
    timestamp_ms: int
    image: np.ndarray  # (h, w, 3) uint8 RGB at generation resolution
    control: dict[str, np.ndarray]  # "pose" | "canny" | "depth"
    theme_id: str
    params_version: int


@dataclass
class GenResult:
    frame_id: int
    image: np.ndarray  # (h, w, 3) uint8 RGB
    latency_ms: float
    skipped: bool = False  # similarity filter reused the previous frame
    # nothing generated yet (a video stream warming up): ``image`` is only the input; the
    # booth keeps its previous output instead of showing the raw camera (T-86)
    pending: bool = False
