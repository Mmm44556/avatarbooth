"""Temporal stabilization of per-frame diffusion output (SPEC 4.8, T-42).

    out_t = a * gen_t + (1 - a) * warp(out_{t-1})

``warp`` aligns the previous output to the current frame with dense optical flow (OpenCV
DIS) computed on the *camera* images (the generation inputs, so the flow lives in the
same crop coordinates as the generated images). The per-pixel weight ``a``:

- ``alpha_static`` where the camera image is static and the warp is trustworthy, so
  per-frame generation noise (flicker) is averaged away;
- at least ``1 / (n + 1)`` for a pixel with ``n`` frames of consistent history (a running
  mean right after a reveal or reset, then the exponential blend);
- rises to 1 with motion (flow magnitude) and with photometric warp error (camera image
  vs. warped previous camera image, max over RGB channels): occlusions, newly revealed
  background and flow failures take the fresh generation, which avoids ghost trails
  behind moving people.

Flow is computed on a downscaled grayscale image (``flow_scale``) for speed and upsampled.
"""

from __future__ import annotations

import cv2
import numpy as np


class FlowEstimator:
    """Backward flow ``f`` such that ``cur(p) ~= prev(p + f(p))`` (DIS)."""

    def __init__(self, scale: float = 0.5, preset: int = cv2.DISOPTICAL_FLOW_PRESET_FAST) -> None:
        self.scale = scale
        self.dis = cv2.DISOpticalFlow_create(preset)

    def _gray(self, rgb: np.ndarray) -> np.ndarray:
        g = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY) if rgb.ndim == 3 else rgb
        if self.scale != 1.0:
            g = cv2.resize(g, None, fx=self.scale, fy=self.scale, interpolation=cv2.INTER_AREA)
        return g

    def backward(self, cur: np.ndarray, prev: np.ndarray) -> np.ndarray:
        """(H, W, 2) float32 in full-resolution pixels."""
        h, w = cur.shape[:2]
        flow = self.dis.calc(self._gray(cur), self._gray(prev), None)
        if self.scale != 1.0:
            flow = cv2.resize(flow, (w, h), interpolation=cv2.INTER_LINEAR) / self.scale
        return flow


def warp(img: np.ndarray, flow: np.ndarray) -> np.ndarray:
    """Sample ``img`` at ``p + flow(p)`` (backward warp)."""
    h, w = flow.shape[:2]
    gx, gy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    return cv2.remap(
        img,
        gx + flow[..., 0],
        gy + flow[..., 1],
        cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )


class _Grid:
    """Cached pixel grid for repeated remaps at one size."""

    def __init__(self) -> None:
        self.shape: tuple[int, int] | None = None
        self.gx = self.gy = np.empty(0, np.float32)

    def maps(self, flow: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        h, w = flow.shape[:2]
        if self.shape != (h, w):
            self.gx, self.gy = np.meshgrid(
                np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32)
            )
            self.shape = (h, w)
        return self.gx + flow[..., 0], self.gy + flow[..., 1]


class TemporalStabilizer:
    def __init__(
        self,
        alpha_static: float = 0.25,
        motion_px: float = 1.5,
        err_levels: float = 12.0,
        flow_scale: float = 0.5,
        enabled: bool = True,
    ) -> None:
        if not 0.0 < alpha_static <= 1.0:
            raise ValueError("alpha_static must be in (0, 1]")
        self.enabled = enabled
        self.alpha_static = alpha_static
        self.motion_px = motion_px  # flow magnitude at which a = 1
        self.err_levels = err_levels  # camera warp error (gray levels) at which a = 1
        self.flow = FlowEstimator(flow_scale)
        self._grid = _Grid()
        self.last_alpha: np.ndarray | None = None
        self.reset()

    def reset(self) -> None:
        """Forget history (theme switch, crop jump, people leaving)."""
        self._prev_out: np.ndarray | None = None
        self._prev_cam: np.ndarray | None = None
        self._age: np.ndarray | None = None  # frames of consistent history per pixel

    def __call__(self, gen: np.ndarray, cam: np.ndarray) -> np.ndarray:
        """``gen``: generated frame; ``cam``: the generation input it was made from
        (same size). Returns the stabilized frame."""
        if gen.shape != cam.shape:
            raise ValueError(f"gen {gen.shape} and cam {cam.shape} must match")
        if not self.enabled:
            return gen
        prev_out, prev_cam = self._prev_out, self._prev_cam
        if prev_out is None or prev_cam is None or prev_out.shape != gen.shape:
            out = gen.copy()
            self.last_alpha = np.ones(gen.shape[:2], np.float32)
            self._age = np.zeros(gen.shape[:2], np.float32)
        else:
            flow = self.flow.backward(cam, prev_cam)
            mx, my = self._grid.maps(flow)
            warped_out = cv2.remap(
                prev_out, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
            )
            # photometric check in color: gray levels can coincide for different hues
            # (e.g. a red shirt and green grass), which would hide a wrong flow
            warped_cam = cv2.remap(
                prev_cam, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
            )
            d = cv2.split(cv2.absdiff(cam, warped_cam))
            err = cv2.max(cv2.max(d[0], d[1]), d[2]).astype(np.float32)
            err = cv2.dilate(err, np.ones((5, 5), np.uint8))  # cover edge neighborhoods
            mag = cv2.magnitude(flow[..., 0], flow[..., 1])
            trust = np.maximum(mag / self.motion_px, err / self.err_levels)
            a = self.alpha_static + (1.0 - self.alpha_static) * np.clip(trust, 0.0, 1.0)
            # short history (just revealed / just reset): running mean 1/(n+1), so one
            # unrepresentative frame does not dominate the next ones
            assert self._age is not None
            age = cv2.remap(self._age, mx, my, cv2.INTER_NEAREST, borderMode=cv2.BORDER_REPLICATE)
            a = np.maximum(a, 1.0 / (age + 2.0)).astype(np.float32)
            self._age = np.where(a >= 0.999, 0.0, np.minimum(age + 1.0, 1e3)).astype(np.float32)
            out = cv2.blendLinear(gen, warped_out, a, 1.0 - a)
            self.last_alpha = a
        self._prev_out, self._prev_cam = out, cam.copy()
        return out
