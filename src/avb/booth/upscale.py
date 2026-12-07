"""Generation resolution -> output resolution (SPEC 4.12, T-43).

Default: unsharp mask at the *source* resolution, then OpenCV cubic resize. Sharpening
before upscaling costs a quarter of the pixels and does not amplify the interpolation
ringing. No model, no license risk. An AI upscaler (optional, GPU host only) must have
its license confirmed in DECISIONS before it may be added here.
"""

from __future__ import annotations

import cv2
import numpy as np

METHODS = {
    "linear": cv2.INTER_LINEAR,
    "cubic": cv2.INTER_CUBIC,
    "lanczos": cv2.INTER_LANCZOS4,
}


class Upscaler:
    """Callable ``(img, w, h) -> (h, w, 3)``; plugs into ``Compositor(upscale=...)``."""

    def __init__(self, method: str = "cubic", sharpen: float = 0.4, sigma: float = 1.0) -> None:
        if method not in METHODS:
            raise ValueError(f"method must be one of {sorted(METHODS)}, got {method!r}")
        if sharpen < 0 or sigma <= 0:
            raise ValueError("sharpen must be >= 0 and sigma > 0")
        self.method, self.interp = method, METHODS[method]
        self.sharpen, self.sigma = sharpen, sigma

    def __call__(self, img: np.ndarray, w: int, h: int) -> np.ndarray:
        if self.sharpen > 0:
            blur = cv2.GaussianBlur(img, (0, 0), self.sigma)
            img = cv2.addWeighted(img, 1.0 + self.sharpen, blur, -self.sharpen, 0.0)
        if img.shape[1] == w and img.shape[0] == h:
            return img
        interp = cv2.INTER_AREA if w < img.shape[1] else self.interp
        return cv2.resize(img, (w, h), interpolation=interp)

    def roi(
        self, img: np.ndarray, w: int, h: int, box: tuple[int, int, int, int]
    ) -> np.ndarray | None:
        """Only the output pixels ``box = (x0, y0, x1, y1)`` of ``self(img, w, h)``
        (T-90: the person layer is only needed around the people). None when upscaling
        the whole image is the right call (downscale: area interpolation)."""
        if w < img.shape[1] or h < img.shape[0]:
            return None
        if self.sharpen > 0:  # on the small source, as in __call__
            blur = cv2.GaussianBlur(img, (0, 0), self.sigma)
            img = cv2.addWeighted(img, 1.0 + self.sharpen, blur, -self.sharpen, 0.0)
        return upscale_roi(img, w, h, box, self.interp)


def upscale_roi(
    img: np.ndarray, w: int, h: int, box: tuple[int, int, int, int], interp: int
) -> np.ndarray:
    """``cv2.resize(img, (w, h))[y0:y1, x0:x1]`` without computing the rest: the same
    pixel-center mapping as resize, as an affine warp of the box only."""
    x0, y0, x1, y1 = box
    sx, sy = img.shape[1] / w, img.shape[0] / h  # output -> source
    m = np.array([[sx, 0.0, (x0 + 0.5) * sx - 0.5], [0.0, sy, (y0 + 0.5) * sy - 0.5]], np.float64)
    return cv2.warpAffine(
        img,
        m,
        (x1 - x0, y1 - y0),
        flags=interp | cv2.WARP_INVERSE_MAP,
        borderMode=cv2.BORDER_REPLICATE,
    )
