"""Deterministic similarity filter for any Generator (SPEC 4.6, T-32).

When the generation input (and pose control map, if any) barely changed since the last
generated frame, skip generation and return the previous output (``skipped=True``). This
cuts GPU load and flicker for people standing still. ``max_skip`` forces a fresh frame
after that many consecutive skips so slow drifts and lighting changes still get through.

Replaces StreamDiffusion's built-in filter, which skips stochastically (unseeded
``random.uniform``) and does not report which frames were skipped.

Difference measure: 64x64 grayscale thumbnail, split into 8x8 blocks of 8x8 pixels; the
score is the largest per-block mean absolute difference, in 0..255 levels. Downscaling
and block averaging remove camera sensor noise (a static scene measures well below 1
level), while taking the max over blocks keeps a small or distant moving person from
being diluted by the static background the way a whole-frame mean would.
"""

from __future__ import annotations

import time
from typing import Any

import cv2
import numpy as np

from avb.core.types import GenRequest, GenResult
from avb.gen.base import Generator, ThemeParams

THUMB = 64
BLOCK = 8


def _thumb(img: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY) if img.ndim == 3 else img
    return cv2.resize(gray, (THUMB, THUMB), interpolation=cv2.INTER_AREA).astype(np.float32)


def _block_diff(a: np.ndarray, b: np.ndarray) -> float:
    d = np.abs(a - b).reshape(THUMB // BLOCK, BLOCK, THUMB // BLOCK, BLOCK)
    return float(d.mean(axis=(1, 3)).max())


class SimilarityFilteredGenerator:
    def __init__(self, inner: Generator, threshold: float = 1.0, max_skip: int = 10) -> None:
        if threshold < 0 or max_skip < 0:
            raise ValueError("threshold and max_skip must be >= 0")
        self.inner = inner
        self.threshold = threshold
        self.max_skip = max_skip
        self._ref: list[np.ndarray] | None = None  # thumbnails of the last generated input
        self._prev: np.ndarray | None = None
        self._skips = 0
        self.total = 0
        self.skipped = 0

    def _signature(self, req: GenRequest) -> list[np.ndarray]:
        sig = [_thumb(req.image)]
        if "pose" in req.control:
            sig.append(_thumb(req.control["pose"]))
        return sig

    def difference(self, req: GenRequest) -> float:
        if self._ref is None:
            return float("inf")
        sig = self._signature(req)
        if len(sig) != len(self._ref):
            return float("inf")
        return max(_block_diff(a, b) for a, b in zip(sig, self._ref, strict=True))

    def generate(self, req: GenRequest) -> GenResult:
        t0 = time.perf_counter()
        self.total += 1
        if (
            self._prev is not None
            and self._skips < self.max_skip
            and self.difference(req) < self.threshold
        ):
            self._skips += 1
            self.skipped += 1
            return GenResult(req.frame_id, self._prev, (time.perf_counter() - t0) * 1000, True)
        res = self.inner.generate(req)
        self._ref = self._signature(req)
        self._prev = res.image
        self._skips = 0
        return res

    def load_theme(self, theme: ThemeParams) -> None:
        self.inner.load_theme(theme)
        self.reset()  # new theme: the next frame must be generated

    def reset(self) -> None:
        self._ref, self._prev, self._skips = None, None, 0

    def warmup(self) -> None:
        self.inner.warmup()

    def health(self) -> dict[str, Any]:
        h = dict(self.inner.health())
        h["similarity_filter"] = {
            "threshold": self.threshold,
            "max_skip": self.max_skip,
            "skip_ratio": round(self.skipped / self.total, 4) if self.total else 0.0,
        }
        return h

    def close(self) -> None:
        self.inner.close()
