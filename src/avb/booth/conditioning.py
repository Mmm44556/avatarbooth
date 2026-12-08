"""Conditioning: generation crop + control maps (SPEC 4.4).

Crop: the union of all tracked people's boxes plus a margin, expanded to the generation
aspect ratio and kept inside the frame (whole frame when nobody is there). The crop is
smoothed over time with a critically damped spring on (center x, center y, width): unlike
an EMA it starts every move at zero velocity, so detection noise and enter/exit jumps
become smooth glides instead of a jittery or jerky virtual camera. Cropping uses a
sub-pixel affine warp, so integer rounding adds no jitter of its own.

Control maps (all (h, w, 3) uint8 at generation resolution):
- ``pose``: OpenPose-style (COCO-18) skeleton from MediaPipe's 33 landmarks, drawn from
  per-person temporally smoothed landmarks.
- ``canny``: OpenCV Canny on the crop, kept only inside the person mask.
- ``depth``: needs a :class:`DepthEstimator` (commercially licensed model, T-33).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import cv2
import numpy as np

from avb.core.types import Person, VisionResult

CONTROL_KINDS = ("pose", "canny", "depth")

# MediaPipe index for each OpenPose COCO-18 keypoint (-1 = neck, the shoulder midpoint).
# OpenPose order: nose, neck, R sho, R elb, R wri, L sho, L elb, L wri, R hip, R knee,
# R ank, L hip, L knee, L ank, R eye, L eye, R ear, L ear ("R" = the person's right).
MP_TO_COCO = [0, -1, 12, 14, 16, 11, 13, 15, 24, 26, 28, 23, 25, 27, 5, 2, 8, 7]
LIMBS = [
    (1, 2), (1, 5), (2, 3), (3, 4), (5, 6), (6, 7), (1, 8), (8, 9), (9, 10),
    (1, 11), (11, 12), (12, 13), (1, 0), (0, 14), (14, 16), (0, 15), (15, 17),
]  # fmt: skip
COLORS = [
    (255, 0, 0),
    (255, 85, 0),
    (255, 170, 0),
    (255, 255, 0),
    (170, 255, 0),
    (85, 255, 0),
    (0, 255, 0),
    (0, 255, 85),
    (0, 255, 170),
    (0, 255, 255),
    (0, 170, 255),
    (0, 85, 255),
    (0, 0, 255),
    (85, 0, 255),
    (170, 0, 255),
    (255, 0, 255),
    (255, 0, 170),
    (255, 0, 85),
]  # fmt: skip  (RGB)


# ---------------------------------------------------------------------- crop box


@dataclass(frozen=True)
class CropBox:
    """Axis-aligned crop in camera pixels with the generation aspect ratio."""

    cx: float
    cy: float
    w: float
    h: float

    @property
    def x0(self) -> float:
        return self.cx - self.w / 2

    @property
    def y0(self) -> float:
        return self.cy - self.h / 2

    def scale(self, out_w: int) -> float:
        return out_w / self.w

    def to_gen(self, xy: np.ndarray, out_w: int) -> np.ndarray:
        """Camera pixel coordinates -> generation pixel coordinates."""
        s = self.scale(out_w)
        return (np.asarray(xy, np.float32) - (self.x0, self.y0)) * s

    def affine(self, out_w: int) -> np.ndarray:
        s = self.scale(out_w)
        return np.array([[s, 0, -self.x0 * s], [0, s, -self.y0 * s]], np.float32)


def fit_crop(cx: float, cy: float, w: float, frame_w: int, frame_h: int, aspect: float) -> CropBox:
    """Clamp a (center, width) crop of ``aspect`` = w/h to lie inside the frame."""
    w = float(min(max(w, 8.0), frame_w, frame_h * aspect))
    h = w / aspect
    cx = float(np.clip(cx, w / 2, frame_w - w / 2))
    cy = float(np.clip(cy, h / 2, frame_h - h / 2))
    return CropBox(cx, cy, w, h)


def target_crop(
    persons: list[Person], frame_w: int, frame_h: int, aspect: float, margin: float = 0.15
) -> tuple[float, float, float]:
    """Unsmoothed crop (cx, cy, w): union of boxes + margin, at ``aspect``; or whole frame."""
    if not persons:
        w = min(frame_w, frame_h * aspect)
        return frame_w / 2, frame_h / 2, w
    b = np.array([p.bbox for p in persons], np.float32)
    x0, y0 = b[:, 0].min(), b[:, 1].min()
    x1, y1 = b[:, 2].max(), b[:, 3].max()
    w = (x1 - x0) * (1 + 2 * margin)
    h = (y1 - y0) * (1 + 2 * margin)
    return float((x0 + x1) / 2), float((y0 + y1) / 2), float(max(w, h * aspect))


class CropSmoother:
    """Critically damped spring toward the target (cx, cy, w); time step from timestamps."""

    def __init__(self, omega: float = 6.0, max_dt_s: float = 0.1) -> None:
        self.omega, self.max_dt = omega, max_dt_s
        self._x: np.ndarray | None = None
        self._v = np.zeros(3)
        self._t: int | None = None

    def reset(self) -> None:
        self._x, self._t = None, None
        self._v = np.zeros(3)

    def __call__(self, target: tuple[float, float, float], timestamp_ms: int) -> np.ndarray:
        t = np.asarray(target, float)
        if self._x is None or self._t is None:
            self._x, self._t = t.copy(), timestamp_ms
            return self._x.copy()
        dt = min(max((timestamp_ms - self._t) / 1000.0, 0.0), self.max_dt)
        self._t = timestamp_ms
        w = self.omega
        acc = w * w * (t - self._x) - 2 * w * self._v
        self._v = self._v + acc * dt  # semi-implicit Euler: stable for w*dt <= ~1
        self._x = self._x + self._v * dt
        return self._x.copy()


def crop_resize(
    img: np.ndarray, box: CropBox, out_w: int, out_h: int, interp: int = cv2.INTER_LINEAR
) -> np.ndarray:
    return cv2.warpAffine(
        img, box.affine(out_w), (out_w, out_h), flags=interp, borderMode=cv2.BORDER_REPLICATE
    )


# ------------------------------------------------------------------- control maps


def coco18(xy: np.ndarray, vis: np.ndarray, min_vis: float = 0.5) -> np.ndarray:
    """(18, 2) OpenPose keypoints from MediaPipe landmarks; NaN where not visible."""
    out = np.full((18, 2), np.nan, np.float32)
    for i, mp_idx in enumerate(MP_TO_COCO):
        if mp_idx == -1:
            if vis[11] >= min_vis and vis[12] >= min_vis:
                out[i] = (xy[11] + xy[12]) / 2
        elif vis[mp_idx] >= min_vis:
            out[i] = xy[mp_idx]
    return out


def draw_pose(
    skeletons: list[np.ndarray], width: int, height: int, stick: int = 4, radius: int = 4
) -> np.ndarray:
    """OpenPose-style map: limbs as filled ellipses (60% brightness), joints on top."""
    canvas = np.zeros((height, width, 3), np.uint8)
    for kp in skeletons:
        for li, (a, b) in enumerate(LIMBS):
            pa, pb = kp[a], kp[b]
            if np.isnan(pa).any() or np.isnan(pb).any():
                continue
            mid = (pa + pb) / 2
            length = float(np.hypot(*(pa - pb)))
            angle = float(np.degrees(np.arctan2(pb[1] - pa[1], pb[0] - pa[0])))
            poly = cv2.ellipse2Poly(
                (int(round(mid[0])), int(round(mid[1]))),
                (max(1, int(length / 2)), stick),
                int(round(angle)),
                0,
                360,
                1,
            )
            color = tuple(int(c * 0.6) for c in COLORS[li])
            cv2.fillConvexPoly(canvas, poly, color)
        for ji in range(18):
            p = kp[ji]
            if not np.isnan(p).any():
                center = (int(round(p[0])), int(round(p[1])))
                cv2.circle(canvas, center, radius, COLORS[ji], thickness=-1)
    return canvas


def canny_map(
    rgb: np.ndarray, mask: np.ndarray, low: int = 100, high: int = 200, thresh: float = 0.5
) -> np.ndarray:
    edges = cv2.Canny(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), low, high)
    edges[mask < thresh] = 0
    return cv2.cvtColor(edges, cv2.COLOR_GRAY2RGB)


class DepthEstimator(Protocol):
    def estimate(self, rgb: np.ndarray) -> np.ndarray:
        """(h, w) depth/disparity normalized to 0..255 uint8."""
        ...


class LandmarkSmoother:
    """Per-track EMA of landmarks (camera coordinates); forgets tracks that disappear."""

    def __init__(self, alpha: float = 0.5) -> None:
        self.alpha = alpha
        self._state: dict[int, np.ndarray] = {}

    def __call__(self, persons: list[Person]) -> dict[int, np.ndarray]:
        out = {}
        for p in persons:
            prev = self._state.get(p.track_id)
            cur = np.asarray(p.landmarks_xy, np.float32)
            sm = cur if prev is None else self.alpha * cur + (1 - self.alpha) * prev
            out[p.track_id] = self._state[p.track_id] = sm
        for tid in list(self._state):
            if tid not in out:
                del self._state[tid]
        return out


# --------------------------------------------------------------------- conditioner


# Pose landmarks that outline the head. Hair sits above them; the ellipse is shifted up.
_HEAD = (0, 2, 5, 7, 8, 9, 10)


def head_keep_mask(persons: list[Person], box: CropBox, gen_w: int, gen_h: int) -> np.ndarray:
    """(h, w) float32, 1 on the face and hair. Those pixels stay the camera: the body is
    what the generator is allowed to repaint."""
    keep = np.zeros((gen_h, gen_w), np.float32)
    yy, xx = np.ogrid[:gen_h, :gen_w]
    for p in persons:
        if p.missed_frames:
            continue
        xy = box.to_gen(p.landmarks_xy, gen_w)
        pts = [xy[i] for i in _HEAD if p.visibility[i] >= 0.5]
        if len(pts) < 2:
            continue
        stack = np.stack(pts)
        center = stack.mean(axis=0)
        span = np.ptp(stack, axis=0)
        rx = max(float(span[0]) * 0.9, 4.0)
        ry = max(float(span[1]) * 1.35, 4.0)
        cx, cy = float(center[0]), float(center[1]) - 0.45 * ry
        ell = ((xx - cx) / (rx * 1.15)) ** 2 + ((yy - cy) / (ry * 1.35)) ** 2 <= 1.0
        keep[ell] = 1.0
    if keep.max() > 0:
        keep = cv2.GaussianBlur(keep, (0, 0), 1.2)
    return keep


@dataclass
class Conditioned:
    image: np.ndarray  # (h, w, 3) uint8 RGB at generation resolution
    control: dict[str, np.ndarray]
    crop: CropBox
    mask: np.ndarray  # (h, w) float32 person mask at generation resolution
    keep: np.ndarray | None = None  # (h, w) float32, 1 = face and hair stay the camera


class Conditioner:
    def __init__(
        self,
        gen_width: int = 512,
        gen_height: int = 512,
        controls: tuple[str, ...] = ("pose",),
        margin: float = 0.15,
        crop_omega: float = 6.0,
        canny_low: int = 100,
        canny_high: int = 200,
        landmark_alpha: float = 0.5,
        depth: DepthEstimator | None = None,
        follow_people: bool = True,
    ) -> None:
        unknown = set(controls) - set(CONTROL_KINDS)
        if unknown:
            raise ValueError(f"unknown control kind(s): {sorted(unknown)}")
        if "depth" in controls and depth is None:
            raise ValueError("'depth' control requested but no DepthEstimator configured")
        self.gen_w, self.gen_h = gen_width, gen_height
        self.aspect = gen_width / gen_height
        self.controls = controls
        self.margin = margin
        self.canny_low, self.canny_high = canny_low, canny_high
        self.crop_smoother = CropSmoother(crop_omega)
        self.landmarks = LandmarkSmoother(landmark_alpha)
        self.depth = depth
        # False: fixed whole-frame view (video models see camera motion as scene motion)
        self.follow_people = follow_people

    def reset(self) -> None:
        self.crop_smoother.reset()
        self.landmarks = LandmarkSmoother(self.landmarks.alpha)

    def __call__(self, rgb: np.ndarray, vision: VisionResult) -> Conditioned:
        fh, fw = rgb.shape[:2]
        live = [p for p in vision.persons if p.missed_frames == 0]
        people = vision.persons if self.follow_people else []
        tgt = target_crop(people, fw, fh, self.aspect, self.margin)
        cx, cy, w = self.crop_smoother(tgt, vision.timestamp_ms)
        box = fit_crop(cx, cy, w, fw, fh, self.aspect)

        image = crop_resize(rgb, box, self.gen_w, self.gen_h)
        mask = crop_resize(vision.person_mask.astype(np.float32), box, self.gen_w, self.gen_h)
        keep = head_keep_mask(vision.persons, box, self.gen_w, self.gen_h)
        control: dict[str, np.ndarray] = {}
        if "pose" in self.controls:
            smoothed = self.landmarks(live)
            skeletons = [
                coco18(box.to_gen(smoothed[p.track_id], self.gen_w), p.visibility) for p in live
            ]
            control["pose"] = draw_pose(skeletons, self.gen_w, self.gen_h)
        if "canny" in self.controls:
            control["canny"] = canny_map(image, mask, self.canny_low, self.canny_high)
        if "depth" in self.controls:
            assert self.depth is not None
            d = self.depth.estimate(image)
            control["depth"] = cv2.cvtColor(d, cv2.COLOR_GRAY2RGB)
        return Conditioned(image, control, box, mask, keep)
