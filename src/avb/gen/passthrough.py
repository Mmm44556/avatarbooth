"""PassthroughGenerator: a fake generator for Mac/CI (SPEC 4.5).

Cartoon look (edge-preserving smoothing + posterize + dark edges), blended with the input
by the theme's ``strength`` (like img2img), then graded toward the theme ``tint``.
Fully deterministic. ``delay_ms`` simulates generation latency: the call takes at least
that long (sleep, then a short spin for sub-millisecond accuracy).
"""

from __future__ import annotations

import time
from typing import Any

import cv2
import numpy as np

from avb.core.types import GenRequest, GenResult
from avb.gen.base import GenerationError, ThemeParams

_SPIN_MS = 2.0  # final stretch is busy-waited; sleep() can overshoot by ~1 ms
_SLEEP_CHUNK_S = 0.004


def cartoonize(rgb: np.ndarray, levels: int = 8) -> np.ndarray:
    smooth = cv2.bilateralFilter(rgb, d=7, sigmaColor=60, sigmaSpace=7)
    step = 256 // levels
    poster = (smooth // step) * step + step // 2
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    edges = cv2.adaptiveThreshold(
        cv2.medianBlur(gray, 5), 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY, 9, 4
    )
    return cv2.bitwise_and(poster.astype(np.uint8), poster.astype(np.uint8), mask=edges)


def grade(rgb: np.ndarray, tint: tuple[int, int, int] | None, amount: float) -> np.ndarray:
    """Luminance-preserving tint: blend toward ``tint`` scaled by each pixel's luminance.

    out = (1 - a) * rgb + a * (tint / 255) * Y(rgb), with Y the BT.601 luma. That is one
    linear map per pixel, applied as a single 3x3 color matrix (``cv2.transform``).
    """
    if tint is None or amount <= 0:
        return rgb
    luma = np.array([0.299, 0.587, 0.114], np.float32)
    m = (1.0 - amount) * np.eye(3, dtype=np.float32) + amount * np.outer(
        np.asarray(tint, np.float32) / 255.0, luma
    )
    return cv2.transform(rgb, m)


def _wait_until(deadline: float) -> None:
    while True:
        remaining = deadline - time.perf_counter()
        if remaining <= 0:
            return
        if remaining * 1000 > _SPIN_MS:
            # short chunks: macOS timer coalescing can stretch one long sleep by ~25%
            time.sleep(min(remaining - _SPIN_MS / 1000, _SLEEP_CHUNK_S))


class PassthroughGenerator:
    def __init__(self, delay_ms: float = 0.0, theme: ThemeParams | None = None) -> None:
        if delay_ms < 0:
            raise ValueError("delay_ms must be >= 0")
        self.delay_ms = delay_ms
        self.theme = theme or ThemeParams()
        self._frames = 0
        self._last_latency_ms = 0.0

    def load_theme(self, theme: ThemeParams) -> None:
        self.theme = theme  # atomic reference swap: next frame uses it, no interruption

    def generate(self, req: GenRequest) -> GenResult:
        t0 = time.perf_counter()
        img = req.image
        if img.ndim != 3 or img.shape[2] != 3 or img.dtype != np.uint8:
            raise GenerationError(f"expected (h, w, 3) uint8 image, got {img.shape} {img.dtype}")
        theme = self.theme
        out = cartoonize(img)
        if theme.strength < 1.0:
            out = cv2.addWeighted(img, 1.0 - theme.strength, out, theme.strength, 0.0)
        out = grade(out, theme.tint, theme.tint_strength)
        if self.delay_ms:
            _wait_until(t0 + self.delay_ms / 1000.0)
        latency = (time.perf_counter() - t0) * 1000.0
        self._frames += 1
        self._last_latency_ms = latency
        return GenResult(req.frame_id, out, latency, skipped=False)

    def warmup(self) -> None:
        dummy = np.zeros((64, 64, 3), np.uint8)
        saved, self.delay_ms = self.delay_ms, 0.0
        try:
            self.generate(GenRequest(-1, 0, dummy, {}, self.theme.theme_id, 0))
        finally:
            self.delay_ms = saved
            self._frames = 0

    def health(self) -> dict[str, Any]:
        return {
            "ok": True,
            "backend": "passthrough",
            "theme_id": self.theme.theme_id,
            "params_version": self.theme.params_version,
            "frames": self._frames,
            "last_latency_ms": round(self._last_latency_ms, 3),
            "delay_ms": self.delay_ms,
        }

    def close(self) -> None:
        pass
