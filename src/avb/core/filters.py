"""Per-frame filters used on the hot path (vectorized OpenCV/numpy only)."""

from __future__ import annotations

import cv2
import numpy as np


class MaskSmoother:
    """Temporal + morphological cleanup of a soft person mask (SPEC 4.2).

    Each frame: grayscale opening (removes isolated false-positive specks), closing
    (fills small holes), then an exponential moving average over time:
    ``out_t = alpha * clean_t + (1 - alpha) * out_{t-1}`` (``alpha`` = weight of the newest
    frame; lower = steadier but laggier).
    """

    def __init__(self, alpha: float = 0.6, open_px: int = 5, close_px: int = 7) -> None:
        if not 0.0 < alpha <= 1.0:
            raise ValueError("alpha must be in (0, 1]")
        self.alpha = alpha
        self._k_open = (
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (open_px, open_px)) if open_px else None
        )
        self._k_close = (
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_px, close_px)) if close_px else None
        )
        self._state: np.ndarray | None = None

    def reset(self) -> None:
        self._state = None

    def __call__(self, mask: np.ndarray) -> np.ndarray:
        m = np.ascontiguousarray(mask, dtype=np.float32)
        if self._k_open is not None:
            m = cv2.morphologyEx(m, cv2.MORPH_OPEN, self._k_open)
        if self._k_close is not None:
            m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, self._k_close)
        if self._state is None or self._state.shape != m.shape:
            self._state = m
        else:
            self._state = cv2.addWeighted(m, self.alpha, self._state, 1.0 - self.alpha, 0.0)
        return np.clip(self._state, 0.0, 1.0)
